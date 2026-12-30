"""SafeSite — Construction site PPE inspection console (Image & Video)."""

import base64
import csv
from datetime import datetime
import html
import json
import mimetypes
import os
from pathlib import Path
import re
import sys
import tempfile

import cv2
import numpy as np
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import (  # noqa: E402
    PersonTracker,
    SafetyDetector,
    draw_tracked_frame,
    log_alerts_csv,
)
from src import telegram_bot  # noqa: E402


def _sync_secrets_to_env() -> None:
    """Copy Streamlit secrets into os.environ for helpers like telegram_bot."""
    for key in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "MODEL_PATH"):
        if not os.getenv(key):
            try:
                val = st.secrets.get(key)
                if val:
                    os.environ[key] = str(val).strip()
            except Exception:
                pass


_sync_secrets_to_env()


def get_api_url() -> str:
    """Resolve optional external backend API URL; empty string means standalone Streamlit mode."""
    try:
        secret_url = st.secrets.get("API_URL")
        if secret_url:
            return str(secret_url).strip().rstrip("/")
    except Exception:
        pass
    return os.getenv("API_URL", "").strip().rstrip("/")


API_URL = get_api_url()
FRONTEND_LOG_PATH = PROJECT_ROOT / "outputs" / "frontend_safety_log.csv"
ASSETS_DIR = PROJECT_ROOT / "assets"
LOG_HEADERS = ["Date", "Time", "Source", "File", "Result", "Safe Workers", "Total Workers", "Missing Gear"]

st.set_page_config(
    page_title="SafeSite — Site PPE Inspection Console",
    page_icon="▲",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ---------------------------------------------------------------------------
# Asset helpers
# ---------------------------------------------------------------------------
def _find_asset(stem: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = ASSETS_DIR / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def _file_to_data_uri(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    mime = mime or "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


HERO_ASSET = _find_asset("site_hero")
PPE_GUIDE_ASSET = _find_asset("ppe_guide")

HERO_BG_CSS = (
    f"background-image: linear-gradient(90deg, rgba(18,22,28,0.94) 0%, rgba(18,22,28,0.82) 48%, rgba(18,22,28,0.34) 100%), "
    f"url('{_file_to_data_uri(HERO_ASSET)}'); "
    f"background-size: cover; background-position: center 62%;"
    if HERO_ASSET
    else (
        "background-color: #161B22; "
        "background-image: "
        "radial-gradient(circle at 85% 30%, rgba(244,180,0,0.20) 0%, rgba(244,180,0,0) 48%), "
        "linear-gradient(rgba(255,255,255,0.04) 1px, transparent 1px), "
        "linear-gradient(90deg, rgba(255,255,255,0.04) 1px, transparent 1px); "
        "background-size: auto, 28px 28px, 28px 28px;"
    )
)


# ---------------------------------------------------------------------------
# Inline SVG icons
# ---------------------------------------------------------------------------
ICON_HARDHAT = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M2 18a1 1 0 0 0 1 1h18a1 1 0 0 0 1-1v-2a1 1 0 0 0-1-1H3a1 1 0 0 0-1 1v2z"/>'
    '<path d="M10 10V5a1 1 0 0 1 1-1h2a1 1 0 0 1 1 1v5"/>'
    '<path d="M4 15v-3a6 6 0 0 1 6-6"/>'
    '<path d="M14 6a6 6 0 0 1 6 6v3"/></svg>'
)
ICON_VEST = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M7 3l2 4 3 1 3-1 2-4 3 2-1 6v10H5V11L4 5l3-2z"/>'
    '<line x1="5" y1="15" x2="19" y2="15"/>'
    '<line x1="5" y1="18" x2="19" y2="18"/></svg>'
)
ICON_CHECK = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>'
    '<polyline points="22 4 12 14.01 9 11.01"/></svg>'
)
ICON_ALERT = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
    '<line x1="12" y1="9" x2="12" y2="13"/>'
    '<line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
)
ICON_INFO = (
    '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/>'
    '<line x1="12" y1="16" x2="12" y2="12"/>'
    '<line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
)
ICON_BELL = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/>'
    '<path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg>'
)
ICON_CAMERA = (
    '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>'
    '<circle cx="12" cy="13" r="4"/></svg>'
)
ICON_VIDEO = (
    '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
    '<polygon points="23 7 16 12 23 17 23 7"/>'
    '<rect x="1" y="5" width="15" height="14" rx="2" ry="2"/></svg>'
)
ICON_CLIPBOARD = (
    '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/>'
    '<rect x="8" y="2" width="8" height="4" rx="1" ry="1"/></svg>'
)


# ---------------------------------------------------------------------------
# Industrial Construction CSS with Vibrant Safety/PPE Accents
# ---------------------------------------------------------------------------
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=IBM+Plex+Mono:wght@500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

:root {{
  --ss-asphalt: #161B22;
  --ss-steel: #242B35;
  --ss-concrete: #F2F4F7;
  --ss-surface: #FFFFFF;
  --ss-line: #D4DAE2;
  --ss-line-strong: #B0B9C6;
  --ss-ink: #161A1E;
  --ss-muted: #525D6B;
  --ss-yellow: #F4B400;
  --ss-yellow-hover: #DC9F00;
  --ss-yellow-soft: #FFF7DB;
  --ss-blue: #1565C0;
  --ss-blue-soft: #EAF2FC;
  --ss-green: #15803D;
  --ss-green-bg: #ECFDF3;
  --ss-green-border: #86EFAC;
  --ss-red: #DC2626;
  --ss-red-bg: #FEF2F2;
  --ss-red-border: #FCA5A5;
  --ss-orange: #EA580C;
  --ss-orange-bg: #FFF7ED;
  --ss-orange-border: #FDBA74;
}}

html, body, [class*="css"] {{
  font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--ss-ink);
}}

[data-testid="stAppViewContainer"] {{
  background-color: var(--ss-concrete);
  background-image:
    linear-gradient(rgba(22,27,34,0.024) 1px, transparent 1px),
    linear-gradient(90deg, rgba(22,27,34,0.024) 1px, transparent 1px);
  background-size: 40px 40px;
}}

[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDecoration"], #MainMenu, footer {{ display: none; visibility: hidden; }}

.block-container {{
  padding-top: 0.9rem !important;
  padding-bottom: 2.75rem !important;
  max-width: 1220px !important;
}}

/* Masthead + Hazard Stripe + Construction Hero */
.ss-shell {{
  border: 1px solid var(--ss-asphalt);
  border-radius: 5px;
  overflow: hidden;
  background: var(--ss-asphalt);
  margin-bottom: 1.15rem;
  box-shadow: 0 5px 18px rgba(22, 27, 34, 0.14);
}}

.ss-hazard-bar {{
  height: 7px;
  width: 100%;
  background: repeating-linear-gradient(
    -45deg,
    #F4B400,
    #F4B400 13px,
    #161B22 13px,
    #161B22 26px
  );
}}

.ss-topbar {{
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 0.75rem;
  padding: 0.68rem 1.4rem;
  background: #11161C;
  border-bottom: 1px solid rgba(255,255,255,0.10);
}}

.ss-brand {{
  display: flex;
  align-items: center;
  gap: 0.7rem;
}}

.ss-brand-mark {{
  width: 36px;
  height: 36px;
  border-radius: 4px;
  background: var(--ss-yellow);
  color: var(--ss-asphalt);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}}

.ss-brand-name {{
  font-family: 'Barlow Condensed', sans-serif;
  font-size: 1.42rem;
  font-weight: 800;
  letter-spacing: 0.06em;
  color: #FFFFFF;
  line-height: 1;
}}

.ss-brand-sub {{
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.66rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #F4B400;
  margin-top: 2px;
}}

.ss-status-group {{
  display: flex;
  align-items: center;
  gap: 0.5rem;
  flex-wrap: wrap;
}}

.ss-chip {{
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  padding: 0.28rem 0.62rem;
  border-radius: 3px;
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  border: 1px solid rgba(255,255,255,0.16);
  background: rgba(255,255,255,0.06);
  color: #E2E7EE;
}}

.ss-chip-online {{
  background: rgba(21, 128, 61, 0.28);
  border-color: rgba(134, 239, 172, 0.45);
  color: #BBF7D0;
}}

.ss-chip-offline {{
  background: rgba(220, 38, 38, 0.30);
  border-color: rgba(252, 165, 165, 0.45);
  color: #FECACA;
}}

.ss-dot {{ width: 7px; height: 7px; border-radius: 50%; display: inline-block; }}
.ss-dot-green {{ background: #4ADE80; }}
.ss-dot-red {{ background: #F87171; }}
.ss-dot-yellow {{ background: var(--ss-yellow); }}

.ss-hero {{
  {HERO_BG_CSS}
  padding: 1.85rem 1.7rem 1.65rem 1.7rem;
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
}}

.ss-eyebrow {{
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--ss-yellow);
}}

.ss-hero h1 {{
  font-family: 'Barlow Condensed', sans-serif;
  font-size: clamp(1.9rem, 3.1vw, 2.5rem);
  font-weight: 800;
  letter-spacing: 0.02em;
  text-transform: uppercase;
  line-height: 1.03;
  color: #FFFFFF;
  margin: 0;
  max-width: 680px;
}}

.ss-hero p {{
  font-size: 0.94rem;
  color: #DCE2E9;
  margin: 0.15rem 0 0.35rem 0;
  max-width: 560px;
  line-height: 1.48;
}}

.ss-key-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-top: 0.25rem;
}}

.ss-key-chip {{
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.69rem;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: #F4F6F8;
  background: rgba(17, 22, 28, 0.76);
  border: 1px solid rgba(255,255,255,0.20);
  padding: 0.24rem 0.58rem;
  border-radius: 3px;
  display: inline-flex;
  align-items: center;
  gap: 0.38rem;
}}

.ss-swatch {{ width: 9px; height: 9px; border-radius: 2px; display: inline-block; }}

/* Offline notice */
.ss-offline-box {{
  background: var(--ss-red-bg);
  border: 1px solid var(--ss-red-border);
  border-left: 5px solid var(--ss-red);
  border-radius: 4px;
  padding: 0.75rem 1rem;
  margin-bottom: 1rem;
  display: flex;
  align-items: center;
  gap: 0.7rem;
  font-size: 0.9rem;
  color: #7F1D1D;
}}

/* Tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
  background: var(--ss-surface);
  border: 1px solid var(--ss-line);
  border-bottom: 2px solid var(--ss-asphalt);
  border-radius: 4px 4px 0 0;
  padding: 0 0.5rem;
  gap: 0.25rem;
}}

[data-testid="stTabs"] [data-baseweb="tab"] {{
  font-family: 'Barlow Condensed', sans-serif !important;
  font-size: 1.08rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.04em !important;
  text-transform: uppercase !important;
  color: var(--ss-muted) !important;
  padding: 0.7rem 1.3rem !important;
  border-bottom: 3px solid transparent !important;
  background: transparent !important;
}}

[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {{
  color: var(--ss-ink) !important;
  border-bottom: 3px solid var(--ss-yellow) !important;
}}

[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
  background-color: var(--ss-yellow) !important;
  height: 3px !important;
}}

[data-testid="stTabs"] [data-baseweb="tab-panel"] {{ padding-top: 1.15rem; }}

/* Buttons */
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] {{
  background-color: var(--ss-yellow) !important;
  color: var(--ss-asphalt) !important;
  border: 1.5px solid #D39A00 !important;
  border-radius: 4px !important;
  font-family: 'Barlow Condensed', sans-serif !important;
  font-size: 1.06rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.05em !important;
  text-transform: uppercase !important;
  padding: 0.5rem 1.35rem !important;
}}

.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover {{
  background-color: var(--ss-yellow-hover) !important;
  color: var(--ss-asphalt) !important;
}}

.stButton > button[kind="primary"]:disabled {{
  background-color: #DDE2E8 !important;
  color: #7D8794 !important;
  border-color: #C8CFD8 !important;
}}

.stButton > button[kind="secondary"],
.stDownloadButton > button[kind="secondary"] {{
  background-color: #FFFFFF !important;
  color: var(--ss-blue) !important;
  border: 1.5px solid var(--ss-blue) !important;
  border-radius: 4px !important;
  font-weight: 600 !important;
  font-size: 0.88rem !important;
}}

.stButton > button[kind="secondary"]:hover,
.stDownloadButton > button[kind="secondary"]:hover {{
  background-color: var(--ss-blue-soft) !important;
}}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {{
  background: #FFFFFF !important;
  border: 2px dashed var(--ss-blue) !important;
  border-radius: 4px !important;
  padding: 1.3rem !important;
}}

[data-testid="stFileUploaderDropzone"]:hover {{
  border-color: var(--ss-yellow) !important;
  background: #FFFDF3 !important;
}}

/* Section title */
.ss-section-label {{
  font-family: 'Barlow Condensed', sans-serif;
  font-size: 1.12rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--ss-ink);
  margin: 0.85rem 0 0.35rem 0;
  display: flex;
  align-items: center;
  gap: 0.45rem;
}}

.ss-section-bar {{
  width: 5px;
  height: 16px;
  background: var(--ss-yellow);
  display: inline-block;
  border-radius: 1px;
}}

/* Right-side PPE Standard Image Card */
.ss-ppe-card {{
  background: var(--ss-surface);
  border: 1px solid var(--ss-line);
  border-top: 4px solid var(--ss-blue);
  border-radius: 4px;
  overflow: hidden;
}}

.ss-panel-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.58rem 0.9rem;
  background: #F6F8FA;
  border-bottom: 1px solid var(--ss-line);
}}

.ss-panel-title {{
  font-family: 'Barlow Condensed', sans-serif;
  font-size: 0.98rem;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--ss-ink);
}}

.ss-panel-meta {{
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.68rem;
  font-weight: 600;
  color: var(--ss-blue);
  text-transform: uppercase;
}}

.ss-ppe-img-wrap {{
  background: #FFFFFF;
  padding: 0.45rem 0.7rem 0.25rem 0.7rem;
  text-align: center;
}}

.ss-ppe-img-wrap img {{
  max-height: 215px;
  width: auto;
  max-width: 100%;
  object-fit: contain;
}}

.ss-ppe-legend {{
  border-top: 1px solid var(--ss-line);
  padding: 0.58rem 0.9rem 0.72rem 0.9rem;
  background: #FAFBFD;
}}

.ss-ppe-row {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.24rem 0;
  font-size: 0.81rem;
  border-bottom: 1px solid #ECEFF4;
}}

.ss-ppe-row:last-child {{ border-bottom: none; }}

.ss-ppe-fallback {{
  padding: 0.85rem;
  display: flex;
  flex-direction: column;
  gap: 0.55rem;
}}

.ss-gear-tile {{
  display: flex;
  align-items: center;
  gap: 0.65rem;
  padding: 0.55rem 0.7rem;
  border: 1px solid var(--ss-line);
  border-radius: 4px;
  background: #FFFFFF;
}}

.ss-gear-icon {{
  width: 34px;
  height: 34px;
  border-radius: 4px;
  background: var(--ss-yellow-soft);
  color: #9A6700;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}}

/* Badges */
.ss-badge {{
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.67rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  padding: 0.16rem 0.48rem;
  border-radius: 3px;
  display: inline-block;
}}

.ss-badge-yellow {{ background: var(--ss-yellow-soft); color: #8A5B00; border: 1px solid #F2D16B; }}
.ss-badge-blue {{ background: var(--ss-blue-soft); color: var(--ss-blue); border: 1px solid #B7D2F4; }}
.ss-badge-pass {{ background: var(--ss-green-bg); color: var(--ss-green); border: 1px solid var(--ss-green-border); }}
.ss-badge-fail {{ background: var(--ss-red-bg); color: var(--ss-red); border: 1px solid var(--ss-red-border); }}
.ss-badge-review {{ background: var(--ss-orange-bg); color: var(--ss-orange); border: 1px solid var(--ss-orange-border); }}

/* Verdict Banner */
.ss-verdict {{
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 1rem;
  padding: 0.95rem 1.2rem;
  border-radius: 4px;
  border: 1px solid;
  border-left: 6px solid;
  margin: 0.95rem 0 0.95rem 0;
}}

.ss-verdict-safe {{ background: var(--ss-green-bg); border-color: var(--ss-green-border); border-left-color: var(--ss-green); color: #14532D; }}
.ss-verdict-violation {{ background: var(--ss-red-bg); border-color: var(--ss-red-border); border-left-color: var(--ss-red); color: #7F1D1D; }}
.ss-verdict-unknown {{ background: var(--ss-orange-bg); border-color: var(--ss-orange-border); border-left-color: var(--ss-orange); color: #7C2D12; }}

.ss-verdict-left {{ display: flex; align-items: flex-start; gap: 0.8rem; flex: 1 1 300px; }}
.ss-verdict-title {{ font-family: 'Barlow Condensed', sans-serif; font-size: 1.32rem; font-weight: 800; letter-spacing: 0.03em; text-transform: uppercase; line-height: 1.1; }}
.ss-verdict-sub {{ font-size: 0.88rem; margin-top: 0.2rem; opacity: 0.92; }}

.ss-meter {{ min-width: 175px; text-align: right; }}
.ss-meter-label {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.67rem; text-transform: uppercase; letter-spacing: 0.06em; opacity: 0.85; }}
.ss-meter-val {{ font-family: 'IBM Plex Mono', monospace; font-size: 1.38rem; font-weight: 600; line-height: 1.15; margin: 0.08rem 0 0.28rem 0; }}
.ss-meter-track {{ height: 7px; width: 100%; background: rgba(22,27,34,0.14); border-radius: 2px; overflow: hidden; }}
.ss-meter-fill {{ height: 100%; border-radius: 2px; }}

/* KPI Grid */
.ss-kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
  gap: 0.7rem;
  margin: 0.2rem 0 1.1rem 0;
}}

.ss-kpi {{
  background: var(--ss-surface);
  border: 1px solid var(--ss-line);
  border-top: 4px solid var(--ss-steel);
  border-radius: 4px;
  padding: 0.78rem 0.92rem;
}}

.ss-kpi-blue {{ border-top-color: var(--ss-blue); }}
.ss-kpi-ok {{ border-top-color: var(--ss-green); }}
.ss-kpi-danger {{ border-top-color: var(--ss-red); }}
.ss-kpi-yellow {{ border-top-color: var(--ss-yellow); }}

.ss-kpi-label {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ss-muted); }}
.ss-kpi-num {{ font-family: 'IBM Plex Mono', monospace; font-size: 1.58rem; font-weight: 600; line-height: 1.2; margin-top: 0.24rem; color: var(--ss-ink); }}
.ss-num-ok {{ color: var(--ss-green); }}
.ss-num-danger {{ color: var(--ss-red); }}

/* Tables */
.ss-table-wrap {{
  background: var(--ss-surface);
  border: 1px solid var(--ss-line);
  border-radius: 4px;
  overflow-x: auto;
  margin-top: 0.35rem;
  margin-bottom: 1rem;
}}

.ss-table {{ width: 100%; border-collapse: collapse; font-size: 0.87rem; }}
.ss-table thead th {{
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.69rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #FFFFFF;
  background: var(--ss-asphalt);
  text-align: left;
  padding: 0.64rem 0.85rem;
  white-space: nowrap;
}}
.ss-table tbody td {{ padding: 0.64rem 0.85rem; border-bottom: 1px solid #E7EBF0; vertical-align: middle; }}
.ss-table tbody tr:last-child td {{ border-bottom: none; }}
.ss-table tbody tr:nth-child(even) {{ background: #F9FAFC; }}
.ss-mono {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem; }}

.ss-gear-tag {{
  display: inline-block;
  font-size: 0.76rem;
  font-weight: 600;
  padding: 0.14rem 0.45rem;
  margin-right: 0.25rem;
  border-radius: 3px;
  background: var(--ss-green-bg);
  color: var(--ss-green);
  border: 1px solid var(--ss-green-border);
}}

/* Plate headers */
.ss-plate-head {{
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #E8ECF2;
  background: var(--ss-steel);
  padding: 0.44rem 0.78rem;
  border-radius: 4px 4px 0 0;
  border-bottom: 2px solid var(--ss-yellow);
  display: flex;
  justify-content: space-between;
}}

/* Empty states & alert strip */
.ss-empty {{
  background: var(--ss-surface);
  border: 1.5px dashed var(--ss-line-strong);
  border-radius: 4px;
  padding: 2rem 1.4rem;
  text-align: center;
  color: var(--ss-muted);
  margin-top: 0.6rem;
}}
.ss-empty-icon {{
  width: 46px;
  height: 46px;
  margin: 0 auto 0.65rem auto;
  border-radius: 4px;
  background: var(--ss-blue-soft);
  color: var(--ss-blue);
  display: flex;
  align-items: center;
  justify-content: center;
}}
.ss-empty h4 {{ font-family: 'Barlow Condensed', sans-serif; font-size: 1.15rem; font-weight: 700; text-transform: uppercase; color: var(--ss-ink); margin: 0 0 0.2rem 0; }}
.ss-empty p {{ font-size: 0.86rem; margin: 0; }}

.ss-escalate {{
  background: var(--ss-yellow-soft);
  border: 1px solid #F2D16B;
  border-left: 5px solid var(--ss-yellow);
  border-radius: 4px;
  padding: 0.72rem 1rem;
  margin-top: 0.45rem;
  font-size: 0.87rem;
  color: #5C3D00;
  display: flex;
  align-items: center;
  gap: 0.6rem;
}}

.ss-footer {{
  margin-top: 2rem;
  padding-top: 0.85rem;
  border-top: 1px solid var(--ss-line);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.7rem;
  color: #6B7480;
  text-transform: uppercase;
}}

[data-testid="stImage"] img,
[data-testid="stVideo"] video {{
  border: 1px solid var(--ss-line);
  border-radius: 0 0 4px 4px;
  background: #161B22;
}}

/* Radio filter strip */
div[role="radiogroup"] {{ gap: 0.45rem; }}
div[role="radiogroup"] label {{
  background: #FFFFFF;
  border: 1px solid var(--ss-line);
  border-radius: 4px;
  padding: 0.3rem 0.75rem;
  font-size: 0.84rem;
  font-weight: 600;
}}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Backend & Simple Log helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def get_local_detector() -> SafetyDetector:
    """Load the YOLO11s model once per Streamlit process for standalone deployment."""
    return SafetyDetector(model_path=str(PROJECT_ROOT / "models" / "best.pt"))


def check_health() -> dict:
    if API_URL:
        try:
            resp = requests.get(f"{API_URL}/health", timeout=5)
            resp.raise_for_status()
            data = resp.json()
            if data.get("model_loaded"):
                return {
                    "online": True,
                    "ready": True,
                    "telegram_ready": bool(data.get("telegram_configured")),
                    "remote": True,
                }
        except Exception:
            pass

    det = get_local_detector()
    return {
        "online": True,
        "ready": det.is_loaded,
        "telegram_ready": telegram_bot.is_configured(),
        "remote": False,
    }


def run_image_check(
    img_bytes: bytes,
    img_name: str,
    img_mime: str,
    send_alert: bool,
    use_remote: bool = False,
) -> dict:
    """Run image PPE check via remote API if healthy, falling back to in-process."""
    if use_remote and API_URL:
        try:
            resp = requests.post(
                f"{API_URL}/detect",
                files={"file": (img_name, img_bytes, img_mime)},
                data={"send_alert": str(send_alert).lower()},
                timeout=45,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception:
            pass

    det = get_local_detector()
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("Invalid image file.")

    res = det.detect(image_bgr, conf=0.28, violation_conf=0.20, imgsz=800)
    log_alerts_csv(img_name or "upload.jpg", res["workers"], res["stray_violations"])

    alert_sent = False
    alert_message = ""
    if send_alert and res["status"] == "VIOLATION":
        alert_sent, alert_message = telegram_bot.send_safety_alert(
            res["annotated_bytes"],
            res["violations"],
            res["counts"],
        )

    return {
        "status": res["status"],
        "counts": res["counts"],
        "workers": res["workers"],
        "violations": res["violations"],
        "missing_gear": res["missing_gear"],
        "summary": res["summary"],
        "alert_sent": alert_sent,
        "alert_message": alert_message,
        "annotated_image_b64": base64.b64encode(res["annotated_bytes"]).decode("utf-8"),
    }


def iter_local_video_events(
    vid_bytes: bytes,
    vid_name: str,
    send_alert: bool,
    sample_fps: float = 2.0,
):
    """Yield live frame events and final summary directly in-process for Streamlit-only deployment."""
    det = get_local_detector()
    suffix = Path(vid_name or "video.mp4").suffix or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(vid_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            yield {"type": "error", "detail": "Could not open video file."}
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(round(fps / max(0.5, sample_fps))))

        tracker = PersonTracker()
        frame_idx = 0
        sampled_frames = 0
        violation_frames = 0
        best_score = -1
        best_result = None
        best_frame_bytes = b""
        best_raw_frame = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % step == 0:
                res = det.detect(frame, conf=0.28, violation_conf=0.20, imgsz=640)
                tracked_workers = tracker.update(res["workers"], frame)
                summary = tracker.summary()
                sampled_frames += 1

                current_violators = sum(1 for w in tracked_workers if w["status"] == "VIOLATION")
                if res["status"] == "VIOLATION":
                    violation_frames += 1

                frame_bytes = draw_tracked_frame(frame, res["detections"], tracked_workers, summary)

                score = res["counts"]["no_helmet"] * 5 + res["counts"]["no_vest"] * 4 + res["counts"]["Person"]
                if score > best_score:
                    best_score = score
                    best_result = res
                    best_frame_bytes = frame_bytes
                    best_raw_frame = frame.copy()

                progress = min(1.0, (frame_idx + 1) / total_frames) if total_frames > 0 else 0.0
                yield {
                    "type": "frame",
                    "sampled_frames": sampled_frames,
                    "progress": round(progress, 3),
                    "frame_status": res["status"],
                    "current_violators": current_violators,
                    **summary,
                    "frame_b64": base64.b64encode(frame_bytes).decode("utf-8"),
                }

            frame_idx += 1

        cap.release()

        if sampled_frames == 0 or best_result is None:
            yield {"type": "error", "detail": "No frames could be read from the video."}
            return

        final_summary = tracker.summary()
        status = (
            "VIOLATION"
            if (final_summary["unique_violators"] > 0 or violation_frames > 0)
            else best_result["status"]
        )
        violations = []
        if final_summary["no_helmet_violators"] > 0:
            violations.append(f"Missing Helmet ({final_summary['no_helmet_violators']} person(s))")
        if final_summary["no_vest_violators"] > 0:
            violations.append(f"Missing Safety Vest ({final_summary['no_vest_violators']} person(s))")

        log_alerts_csv(vid_name or "upload.mp4", best_result["workers"], best_result["stray_violations"])

        alert_sent = False
        alert_message = ""
        if send_alert and status == "VIOLATION":
            alert_sent, alert_message = telegram_bot.send_safety_alert(
                best_frame_bytes or best_result["annotated_bytes"],
                violations,
                best_result["counts"],
            )

        ok_raw, raw_jpg = cv2.imencode(".jpg", best_raw_frame)
        raw_keyframe_b64 = base64.b64encode(raw_jpg.tobytes()).decode("utf-8") if ok_raw else ""

        yield {
            "type": "summary",
            "status": status,
            "sampled_frames": sampled_frames,
            "violation_frames": violation_frames,
            **final_summary,
            "violations": violations,
            "alert_sent": alert_sent,
            "alert_message": alert_message,
            "keyframe_b64": base64.b64encode(best_frame_bytes or best_result["annotated_bytes"]).decode("utf-8"),
            "raw_keyframe_b64": raw_keyframe_b64,
        }
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def send_alert_image(raw_bytes: bytes, filename: str, mime: str, use_remote: bool = False) -> dict:
    """Send a Telegram safety alert via remote API if healthy, falling back to in-process."""
    if use_remote and API_URL:
        try:
            resp = requests.post(
                f"{API_URL}/alert",
                files={"file": (filename, raw_bytes, mime)},
                timeout=30,
            )
            resp.raise_for_status()
            return resp.json()
        except Exception:
            pass

    det = get_local_detector()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        return {"alert_sent": False, "alert_message": "Invalid image file."}

    res = det.detect(image_bgr, conf=0.28, violation_conf=0.20, imgsz=800)
    ok, msg = telegram_bot.send_safety_alert(res["annotated_bytes"], res["violations"], res["counts"])
    return {"alert_sent": ok, "alert_message": msg}


def guess_mime(filename: str, fallback: str) -> str:
    mime, _ = mimetypes.guess_type(filename)
    return mime or fallback


def format_duration(seconds: float) -> str:
    total = int(round(max(0.0, seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins}:{secs:02d}"


def _normalize_row(row: dict) -> dict:
    raw_result = (row.get("Result") or row.get("Safety Result") or "").strip()
    if raw_result.lower() in ("safe", "pass"):
        result = "SAFE"
    elif any(k in raw_result.lower() for k in ("issue", "not safe", "violation")):
        result = "NOT SAFE"
    else:
        result = "UNCLEAR"

    raw_missing = (row.get("Missing Gear") or row.get("Issues Found") or "None").strip()
    clean_items = []
    if re.search(r"helmet", raw_missing, re.IGNORECASE):
        clean_items.append("Helmet")
    if re.search(r"vest", raw_missing, re.IGNORECASE):
        clean_items.append("Vest")
    missing_text = ", ".join(clean_items) if clean_items else "None"

    total_w = row.get("Total Workers") or row.get("Workers Spotted") or "0"
    safe_w = row.get("Safe Workers") or ""
    try:
        total_int = int(total_w)
    except ValueError:
        total_int = 0
    try:
        safe_int = int(safe_w)
    except ValueError:
        safe_int = total_int if result == "SAFE" else 0

    return {
        "Date": row.get("Date", ""),
        "Time": row.get("Time", ""),
        "Source": row.get("Source") or row.get("Check Type") or "Image",
        "File": row.get("File") or row.get("File Checked") or "",
        "Result": result,
        "Missing Gear": missing_text,
        "Safe Workers": safe_int,
        "Total Workers": total_int,
    }


def _migrate_log_if_needed() -> None:
    if not FRONTEND_LOG_PATH.exists():
        return
    with FRONTEND_LOG_PATH.open("r", encoding="utf-8") as f:
        first = next(csv.reader(f), None)
    if first == LOG_HEADERS or not first:
        return
    rows = load_simple_logs()[::-1]
    with FRONTEND_LOG_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(LOG_HEADERS)
        for r in rows:
            writer.writerow([r[col] for col in LOG_HEADERS])


def save_simple_log(
    file_name: str,
    check_type: str,
    status: str,
    safe_workers: int,
    total_workers: int,
    missing_gear: list[str],
) -> None:
    FRONTEND_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _migrate_log_if_needed()
    write_header = not FRONTEND_LOG_PATH.exists()
    now = datetime.now()
    result_label = {"SAFE": "SAFE", "VIOLATION": "NOT SAFE", "UNKNOWN": "UNCLEAR"}.get(status, status)
    missing_text = ", ".join(missing_gear) if missing_gear else "None"

    with FRONTEND_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(LOG_HEADERS)
        writer.writerow([
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            check_type,
            file_name,
            result_label,
            safe_workers,
            total_workers,
            missing_text,
        ])


def load_simple_logs() -> list[dict]:
    if not FRONTEND_LOG_PATH.exists():
        return []
    with FRONTEND_LOG_PATH.open("r", encoding="utf-8") as f:
        rows = [_normalize_row(r) for r in csv.DictReader(f)]
    return rows[::-1]


# ---------------------------------------------------------------------------
# UI Components (zero leading spaces in HTML strings)
# ---------------------------------------------------------------------------
def render_ppe_reference_card() -> None:
    if PPE_GUIDE_ASSET:
        img_uri = _file_to_data_uri(PPE_GUIDE_ASSET)
        body_html = f'<div class="ss-ppe-img-wrap"><img src="{img_uri}" alt="Construction PPE Standard"></div>'
    else:
        body_html = (
            '<div class="ss-ppe-fallback">'
            f'<div class="ss-gear-tile"><div class="ss-gear-icon">{ICON_HARDHAT}</div>'
            '<div><div style="font-weight:600;font-size:0.86rem;">Hard Hat</div>'
            '<div style="font-size:0.76rem;color:#525D6B;">Required in all active zones</div></div></div>'
            f'<div class="ss-gear-tile"><div class="ss-gear-icon">{ICON_VEST}</div>'
            '<div><div style="font-weight:600;font-size:0.86rem;">High-Visibility Vest</div>'
            '<div style="font-size:0.76rem;color:#525D6B;">Reflective Class 2/3 outerwear</div></div></div>'
            '</div>'
        )
    st.markdown(
        "".join([
            '<div class="ss-ppe-card">',
            '<div class="ss-panel-head"><span class="ss-panel-title">Site PPE Standard</span><span class="ss-panel-meta">Mandatory</span></div>',
            body_html,
            '<div class="ss-ppe-legend">',
            '<div class="ss-ppe-row"><span>Hard Hat &amp; Safety Vest</span><span class="ss-badge ss-badge-yellow">Auto-Checked</span></div>',
            '<div class="ss-ppe-row"><span>Glasses, Gloves, Boots</span><span class="ss-badge ss-badge-blue">Site Rules</span></div>',
            '</div></div>',
        ]),
        unsafe_allow_html=True,
    )


def render_verdict_banner(
    status: str,
    missing_gear: list[str],
    rate: int | None,
    total_w: int,
    is_video: bool = False,
    safe_w: int | None = None,
    unsafe_w: int | None = None,
) -> None:
    if status == "SAFE":
        cls, icon, bar_color = "ss-verdict-safe", ICON_CHECK, "#15803D"
        title = f"Safe — {total_w} of {total_w} Workers Compliant" if total_w > 0 else "Safe — All Clear"
        sub = "0 workers violated safety rules."
    elif status == "UNKNOWN":
        cls, icon, bar_color = "ss-verdict-unknown", ICON_INFO, "#EA580C"
        title = "Unclear — Manual Check Needed"
        sub = "Could not clearly confirm both helmet and vest for every worker."
    else:
        cls, icon, bar_color = "ss-verdict-violation", ICON_ALERT, "#DC2626"
        if unsafe_w is not None and total_w > 0:
            safe_count = safe_w if safe_w is not None else max(0, total_w - unsafe_w)
            title = f"{unsafe_w} of {total_w} Workers Violated Rules ({safe_count} Safe, {unsafe_w} Unsafe)"
        else:
            title = "Safety Rule Violations Detected"
        sub = f"Violations found: {', '.join(missing_gear)}" if missing_gear else "One or more workers violated safety rules."

    meter_html = ""
    if rate is not None and total_w > 0:
        meter_html = "".join([
            '<div class="ss-meter">',
            '<div class="ss-meter-label">Worker Pass Rate</div>',
            f'<div class="ss-meter-val">{rate}%</div>',
            '<div class="ss-meter-track">',
            f'<div class="ss-meter-fill" style="width:{max(0, min(100, rate))}%;background:{bar_color};"></div>',
            '</div></div>',
        ])

    st.markdown(
        "".join([
            f'<div class="ss-verdict {cls}">',
            f'<div class="ss-verdict-left"><div style="flex-shrink:0;margin-top:2px;">{icon}</div>',
            f'<div><div class="ss-verdict-title">{html.escape(title)}</div>',
            f'<div class="ss-verdict-sub">{html.escape(sub)}</div></div></div>',
            meter_html,
            '</div>',
        ]),
        unsafe_allow_html=True,
    )


def render_kpi_strip(cards: list[tuple[str, str | int, str]]) -> None:
    tone_cls = {"ok": "ss-kpi-ok", "danger": "ss-kpi-danger", "yellow": "ss-kpi-yellow", "blue": "ss-kpi-blue", "neutral": ""}
    pieces = ['<div class="ss-kpi-grid">']
    for label, value, tone in cards:
        is_pos_int = isinstance(value, int) and value > 0
        is_pos_pct = isinstance(value, str) and value.endswith("%") and value != "0%"
        num_cls = "ss-kpi-num"
        if tone == "danger" and is_pos_int:
            num_cls += " ss-num-danger"
        elif tone == "ok" and (is_pos_int or is_pos_pct):
            num_cls += " ss-num-ok"
        border_cls = "" if (tone == "danger" and not is_pos_int) else tone_cls.get(tone, "")
        pieces.append(
            f'<div class="ss-kpi {border_cls}">'
            f'<div class="ss-kpi-label">{html.escape(str(label))}</div>'
            f'<div class="{num_cls}">{html.escape(str(value))}</div>'
            '</div>'
        )
    pieces.append('</div>')
    st.markdown("".join(pieces), unsafe_allow_html=True)


def render_worker_table(workers: list[dict]) -> None:
    gear_labels = {"helmet": "Hard Hat", "vest": "Safety Vest"}
    status_badges = {
        "SAFE": '<span class="ss-badge ss-badge-pass">Safe</span>',
        "VIOLATION": '<span class="ss-badge ss-badge-fail">Not Safe</span>',
        "UNKNOWN": '<span class="ss-badge ss-badge-review">Unclear</span>',
    }
    rows_html = []
    for w in workers:
        wid = f"W-{int(w['worker_id']):02d}"
        badge = status_badges.get(w["status"], html.escape(str(w["status"])))
        wearing = w.get("ppe_found", [])
        wearing_html = (
            "".join(f'<span class="ss-gear-tag">{html.escape(gear_labels.get(g, g))}</span>' for g in wearing)
            if wearing
            else '<span style="color:#6B7480;font-size:0.82rem;">Not clearly visible</span>'
        )
        issues = w.get("violations", [])
        issue_html = (
            f'<span style="color:#DC2626;font-weight:600;">{html.escape(", ".join(issues))}</span>'
            if issues
            else '<span style="color:#6B7480;">None</span>'
        )
        rows_html.append(
            f'<tr><td class="ss-mono" style="font-weight:600;">{wid}</td>'
            f'<td>{badge}</td><td>{wearing_html}</td><td>{issue_html}</td></tr>'
        )
    st.markdown(
        "".join([
            '<div class="ss-table-wrap"><table class="ss-table">',
            '<thead><tr><th>Worker ID</th><th>Status</th><th>Wearing</th><th>Missing Gear</th></tr></thead>',
            f'<tbody>{"".join(rows_html)}</tbody></table></div>',
        ]),
        unsafe_allow_html=True,
    )


def render_section_title(text: str) -> None:
    st.markdown(
        f'<div class="ss-section-label"><span class="ss-section-bar"></span>{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(icon: str, heading: str, copy: str) -> None:
    st.markdown(
        f'<div class="ss-empty"><div class="ss-empty-icon">{icon}</div>'
        f'<h4>{html.escape(heading)}</h4><p>{html.escape(copy)}</p></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Header / Masthead
# ---------------------------------------------------------------------------
health = check_health()
service_cls = "ss-chip-online" if health["ready"] else "ss-chip-offline"
service_dot = "ss-dot-green" if health["ready"] else "ss-dot-red"
service_label = "Service Online" if health["ready"] else "Service Offline"
alert_dot = "ss-dot-yellow" if health["telegram_ready"] else "ss-dot-red"
alert_label = "Telegram Ready" if health["telegram_ready"] else "Alerts Off"

st.markdown(
    "".join([
        '<div class="ss-shell">',
        '<div class="ss-hazard-bar"></div>',
        '<div class="ss-topbar">',
        '<div class="ss-brand">',
        f'<div class="ss-brand-mark">{ICON_HARDHAT}</div>',
        '<div><div class="ss-brand-name">SAFESITE</div>'
        '<div class="ss-brand-sub">Construction PPE Compliance</div></div>',
        '</div>',
        '<div class="ss-status-group">',
        f'<span class="ss-chip"><span class="ss-dot {alert_dot}"></span>{html.escape(alert_label)}</span>',
        f'<span class="ss-chip {service_cls}"><span class="ss-dot {service_dot}"></span>{html.escape(service_label)}</span>',
        '</div></div>',
        '<div class="ss-hero">',
        '<div class="ss-eyebrow">Jobsite Safety Inspection Console</div>',
        '<h1>Hard Hat &amp; High-Vis Verification</h1>',
        '<p>Upload a construction site photo or video to verify helmet and vest compliance for every worker, review the annotated output, and keep a simple safety log.</p>',
        '<div class="ss-key-row">',
        '<span class="ss-key-chip"><span class="ss-swatch" style="background:#15803D;"></span>Safe</span>',
        '<span class="ss-key-chip"><span class="ss-swatch" style="background:#DC2626;"></span>Not Safe</span>',
        '<span class="ss-key-chip"><span class="ss-swatch" style="background:#EA580C;"></span>Unclear</span>',
        '<span class="ss-key-chip"><span class="ss-swatch" style="background:#1565C0;"></span>Worker Frame</span>',
        '</div></div></div>',
    ]),
    unsafe_allow_html=True,
)

if not health["online"]:
    st.markdown(
        f'<div class="ss-offline-box">{ICON_ALERT}'
        '<div><strong>Inspection service offline.</strong> Start the SafeSite backend server and refresh this page.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

with st.sidebar:
    st.subheader("Team Alerts")
    auto_alert = st.checkbox(
        "Automatically send Telegram alert on violations",
        value=False,
        disabled=not health["telegram_ready"],
    )
    if not health["telegram_ready"]:
        st.caption("Add Telegram credentials to `.env` to enable alerts.")


# ---------------------------------------------------------------------------
# 3 Focused Tabs: Image Check | Video Check | Safety Log
# ---------------------------------------------------------------------------
tab_image, tab_video, tab_logs = st.tabs([
    "Image Check",
    "Video Check",
    "Safety Log (CSV)",
])


# ========================
# TAB 1: IMAGE CHECK
# ========================
with tab_image:
    left_col, right_col = st.columns([8, 4], gap="large")
    with left_col:
        render_section_title("Upload Site Photo")
        uploaded_img = st.file_uploader(
            "Select a construction site image (JPG or PNG)",
            type=["jpg", "jpeg", "png"],
            key="photo_uploader",
        )

        img_bytes = None
        img_name = ""
        img_mime = "image/jpeg"
        if uploaded_img:
            img_bytes = uploaded_img.read()
            img_name = uploaded_img.name
            img_mime = uploaded_img.type or guess_mime(img_name, "image/jpeg")
            if st.session_state.get("img_name") != img_name:
                st.session_state.pop("img_result", None)
                st.session_state["img_name"] = img_name

        if st.button("Check Image", type="primary", disabled=(not health["ready"] or img_bytes is None), key="check_img_btn"):
            with st.spinner("Scanning image for all workers, helmets, and safety vests..."):
                try:
                    data = run_image_check(
                        img_bytes,
                        img_name,
                        img_mime,
                        auto_alert,
                        use_remote=health.get("remote", False),
                    )
                    st.session_state["img_result"] = data
                    st.session_state["img_checked_at"] = datetime.now().strftime("%H:%M:%S")
                    s = data.get("summary", {})
                    save_simple_log(
                        img_name,
                        "Image",
                        data["status"],
                        s.get("safe_workers", 0),
                        s.get("total_workers", 0),
                        data.get("missing_gear", []),
                    )
                except Exception as exc:
                    st.error(f"Unable to finish the image check: {exc}")

    with right_col:
        render_ppe_reference_card()

    if img_bytes:
        result = st.session_state.get("img_result")
        has_result = bool(result and st.session_state.get("img_name") == img_name)

        if has_result:
            s = result.get("summary", {})
            workers_list = result.get("workers", [])
            total_w = s.get("total_workers", len(workers_list))
            safe_w = s.get("safe_workers", sum(1 for w in workers_list if w.get("status") == "SAFE"))
            unsafe_w = s.get("violation_workers", sum(1 for w in workers_list if w.get("status") == "VIOLATION"))
            render_verdict_banner(
                result["status"],
                result.get("missing_gear", []),
                rate=s.get("compliance_rate"),
                total_w=total_w,
                is_video=False,
                safe_w=safe_w,
                unsafe_w=unsafe_w,
            )
            if result.get("alert_message"):
                if result.get("alert_sent"):
                    st.success("Telegram notification sent to the safety team.")
                else:
                    st.warning(f"Notification not sent: {result['alert_message']}")

            c = result["counts"]
            render_kpi_strip([
                ("Total Workers", total_w, "blue"),
                ("Safe Workers", safe_w, "ok"),
                ("Unsafe (Violating)", unsafe_w, "danger"),
                ("Missing Helmet", c.get("no_helmet", 0), "danger"),
                ("Missing Vest", c.get("no_vest", 0), "danger"),
            ])

        render_section_title("Image Comparison")
        col_orig, col_out = st.columns(2, gap="medium")
        with col_orig:
            st.markdown(
                f'<div class="ss-plate-head"><span>Original Photo</span><span>{html.escape(img_name)}</span></div>',
                unsafe_allow_html=True,
            )
            st.image(img_bytes, width="stretch")

        with col_out:
            if has_result:
                out_bytes = base64.b64decode(result["annotated_image_b64"])
                st.markdown(
                    f'<div class="ss-plate-head"><span>Checked Output</span><span>{html.escape(st.session_state.get("img_checked_at", ""))}</span></div>',
                    unsafe_allow_html=True,
                )
                st.image(out_bytes, width="stretch")
                st.download_button(
                    "Download Checked Image",
                    data=out_bytes,
                    file_name=f"checked_{Path(img_name).stem}.jpg",
                    mime="image/jpeg",
                )
            else:
                render_empty_state(ICON_CAMERA, "Ready to Inspect", "Click Check Image above to detect workers and verify PPE.")

        if has_result and result.get("workers"):
            render_section_title("Worker-by-Worker Roster")
            render_worker_table(result["workers"])

        if has_result and result["status"] == "VIOLATION" and health["telegram_ready"]:
            st.markdown(
                f'<div class="ss-escalate">{ICON_BELL}'
                '<div><strong>Escalation Ready:</strong> Send this annotated photo to your Telegram safety group.</div></div>',
                unsafe_allow_html=True,
            )
            if st.button("Send Alert to Safety Team", key="photo_alert_btn"):
                with st.spinner("Sending photo alert..."):
                    try:
                        r = send_alert_image(
                            img_bytes,
                            img_name,
                            img_mime,
                            use_remote=health.get("remote", False),
                        )
                        if r.get("alert_sent"):
                            st.success("Alert sent.")
                        else:
                            st.warning(r.get("alert_message", "Could not send alert."))
                    except Exception:
                        st.error("Failed to send notification.")
    else:
        render_empty_state(ICON_CAMERA, "No Photo Uploaded", "Upload a construction site JPG or PNG above to begin inspection.")

# ========================
# TAB 2: VIDEO CHECK
# ========================
with tab_video:
    left_v, right_v = st.columns([8, 4], gap="large")
    with left_v:
        render_section_title("Upload Site Video")
        uploaded_vid = st.file_uploader(
            "Select a construction site video (MP4, MOV, AVI, or MKV)",
            type=["mp4", "mov", "avi", "mkv"],
            key="video_uploader",
        )
        st.caption("High-resolution detection (1280px) is enabled so background and distant workers are captured accurately.")

        vid_bytes = None
        vid_name = ""
        vid_mime = "video/mp4"
        if uploaded_vid:
            vid_bytes = uploaded_vid.read()
            vid_name = uploaded_vid.name
            vid_mime = uploaded_vid.type or guess_mime(vid_name, "video/mp4")
            if st.session_state.get("vid_name") != vid_name:
                st.session_state.pop("vid_result", None)
                st.session_state.pop("vid_out_bytes", None)
                st.session_state["vid_name"] = vid_name

        start_stream_check = st.button(
            "Check Video",
            type="primary",
            disabled=(not health["ready"] or vid_bytes is None),
            key="check_vid_btn",
        )

    with right_v:
        render_ppe_reference_card()

    if vid_bytes:
        metrics_placeholder = st.empty()
        render_section_title("Live Video Detection & Source Clip")
        col_vid_live, col_kf_live = st.columns(2, gap="medium")
        with col_vid_live:
            st.markdown(
                f'<div class="ss-plate-head"><span>Source Video</span><span>{html.escape(vid_name)}</span></div>',
                unsafe_allow_html=True,
            )
            st.video(vid_bytes)

        with col_kf_live:
            st.markdown(
                '<div class="ss-plate-head"><span>Live Detection Playback</span><span>Dynamic Tracking</span></div>',
                unsafe_allow_html=True,
            )
            frame_placeholder = st.empty()
            progress_placeholder = st.empty()

        if start_stream_check:
            try:
                final_summary = None

                def _event_stream():
                    if health.get("remote") and API_URL:
                        try:
                            with requests.post(
                                f"{API_URL}/detect-video-stream",
                                files={"file": (vid_name, vid_bytes, vid_mime)},
                                data={"send_alert": str(auto_alert).lower(), "sample_fps": "2.0"},
                                stream=True,
                                timeout=60,
                            ) as resp:
                                resp.raise_for_status()
                                for raw_line in resp.iter_lines(decode_unicode=True):
                                    if raw_line:
                                        yield json.loads(raw_line)
                            return
                        except Exception:
                            pass
                    yield from iter_local_video_events(vid_bytes, vid_name, auto_alert, sample_fps=2.0)

                for event in _event_stream():
                    if event.get("type") == "error":
                        st.error(event.get("detail", "Could not process video."))
                        break
                    if event.get("type") == "frame":
                        frame_placeholder.image(
                            base64.b64decode(event["frame_b64"]),
                            width="stretch",
                        )
                        progress_placeholder.progress(
                            min(1.0, max(0.0, float(event.get("progress", 0.0)))),
                            text=f"Detecting live... (frame {event.get('sampled_frames', 0)})",
                        )
                        with metrics_placeholder.container():
                            render_kpi_strip([
                                ("Workers Spotted", event.get("total_workers", 0), "blue"),
                                ("People Violating", event.get("unique_violators", 0), "danger"),
                                ("Violating Now", event.get("current_violators", 0), "danger"),
                                ("Missing Helmet (People)", event.get("no_helmet_violators", 0), "danger"),
                                ("Missing Vest (People)", event.get("no_vest_violators", 0), "danger"),
                            ])
                    elif event.get("type") == "summary":
                        final_summary = event

                progress_placeholder.empty()
                if final_summary:
                    st.session_state["vid_result"] = final_summary
                    total_w = int(final_summary.get("total_workers", 0))
                    violators = int(final_summary.get("unique_violators", 0))
                    safe_w = max(0, total_w - violators)
                    save_simple_log(
                        vid_name,
                        "Video",
                        final_summary["status"],
                        safe_w,
                        total_w,
                        final_summary.get("violations", []),
                    )
            except Exception as exc:
                st.error(f"Unable to finish checking this video: {exc}")

        vres = st.session_state.get("vid_result")
        has_vres = bool(vres and st.session_state.get("vid_name") == vid_name)

        if has_vres:
            if vres.get("keyframe_b64"):
                frame_placeholder.image(base64.b64decode(vres["keyframe_b64"]), width="stretch")

            total_w = int(vres.get("total_workers", 0))
            violators = int(vres.get("unique_violators", 0))
            safe_w = max(0, total_w - violators)
            rate = round((safe_w / total_w) * 100) if total_w > 0 else None
            render_verdict_banner(
                vres["status"],
                vres.get("violations", []),
                rate=rate,
                total_w=total_w,
                is_video=True,
                safe_w=safe_w,
                unsafe_w=violators,
            )
            if vres.get("alert_message"):
                if vres.get("alert_sent"):
                    st.success("Telegram notification sent to the safety team.")
                else:
                    st.warning(f"Notification not sent: {vres['alert_message']}")

            with metrics_placeholder.container():
                render_kpi_strip([
                    ("Frames Checked", vres.get("sampled_frames", 0), "blue"),
                    ("Total Workers", total_w, "blue"),
                    ("Safe Workers", safe_w, "ok"),
                    ("Unsafe (Violating)", violators, "danger"),
                    ("Missing Helmet (People)", vres.get("no_helmet_violators", 0), "danger"),
                    ("Missing Vest (People)", vres.get("no_vest_violators", 0), "danger"),
                ])

            if vres["status"] == "VIOLATION" and vres.get("raw_keyframe_b64") and health["telegram_ready"]:
                st.markdown(
                    f'<div class="ss-escalate">{ICON_BELL}'
                    '<div><strong>Escalation Ready:</strong> Send the flagged key frame to your Telegram safety group.</div></div>',
                    unsafe_allow_html=True,
                )
                if st.button("Send Key-Frame Alert to Team", key="video_alert_btn"):
                    with st.spinner("Sending key-frame alert..."):
                        try:
                            raw_bytes = base64.b64decode(vres["raw_keyframe_b64"])
                            r = send_alert_image(
                                raw_bytes,
                                "keyframe.jpg",
                                "image/jpeg",
                                use_remote=health.get("remote", False),
                            )
                            if r.get("alert_sent"):
                                st.success("Alert sent.")
                            else:
                                st.warning(r.get("alert_message", "Could not send alert."))
                        except Exception:
                            st.error("Failed to send notification.")
        else:
            with col_kf_live:
                render_empty_state(ICON_VIDEO, "Ready for Live Scan", "Click Check Video above to stream live PPE detection.")
    else:
        render_empty_state(ICON_VIDEO, "No Video Uploaded", "Upload a construction site MP4, MOV, AVI, or MKV clip above to begin.")


# ========================
# TAB 3: SIMPLE SAFETY LOG
# ========================
with tab_logs:
    rows = load_simple_logs()
    if rows:
        total_checks = len(rows)
        total_workers = sum(r["Total Workers"] for r in rows)
        safe_workers = sum(r["Safe Workers"] for r in rows)
        not_safe_checks = sum(1 for r in rows if r["Result"] == "NOT SAFE")
        worker_rate = f"{round((safe_workers / total_workers) * 100)}%" if total_workers > 0 else "—"

        render_kpi_strip([
            ("Total Checks", total_checks, "yellow"),
            ("Workers Safe", f"{safe_workers}/{total_workers}" if total_workers > 0 else "0", "blue"),
            ("Worker Pass Rate", worker_rate, "ok"),
            ("Not Safe Checks", not_safe_checks, "danger"),
        ])

        render_section_title("Safety Register")
        f_col, d_col = st.columns([8, 4], vertical_alignment="center")
        with f_col:
            result_filter = st.radio(
                "Filter entries",
                ["All", "SAFE", "NOT SAFE", "UNCLEAR"],
                horizontal=True,
                label_visibility="collapsed",
            )
        with d_col:
            st.download_button(
                "Download Log (CSV)",
                data=FRONTEND_LOG_PATH.read_bytes(),
                file_name="safesite_log.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )

        shown = rows if result_filter == "All" else [r for r in rows if r["Result"] == result_filter]
        if shown:
            body_html = []
            for r in shown:
                if r["Result"] == "SAFE":
                    b_cls = "ss-badge-pass"
                elif r["Result"] == "NOT SAFE":
                    b_cls = "ss-badge-fail"
                else:
                    b_cls = "ss-badge-review"
                missing = r["Missing Gear"]
                missing_cell = (
                    f'<span style="color:#DC2626;font-weight:600;">{html.escape(missing)}</span>'
                    if missing != "None"
                    else '<span style="color:#6B7480;">None</span>'
                )
                body_html.append(
                    f'<tr>'
                    f'<td class="ss-mono">{html.escape(r["Date"])}</td>'
                    f'<td class="ss-mono">{html.escape(r["Time"])}</td>'
                    f'<td><span class="ss-badge ss-badge-blue">{html.escape(r["Source"])}</span></td>'
                    f'<td style="font-weight:500;">{html.escape(r["File"])}</td>'
                    f'<td><span class="ss-badge {b_cls}">{html.escape(r["Result"])}</span></td>'
                    f'<td>{missing_cell}</td>'
                    f'</tr>'
                )
            st.markdown(
                "".join([
                    '<div class="ss-table-wrap"><table class="ss-table">',
                    '<thead><tr><th>Date</th><th>Time</th><th>Type</th><th>File</th><th>Result</th><th>Missing Gear</th></tr></thead>',
                    f'<tbody>{"".join(body_html)}</tbody></table></div>',
                ]),
                unsafe_allow_html=True,
            )
        else:
            render_empty_state(ICON_CLIPBOARD, "No Matching Entries", f"No log records match '{result_filter}'.")

        with st.expander("Clear log history"):
            confirm_clear = st.checkbox("Yes, delete all saved safety log entries")
            if st.button("Clear Log", disabled=not confirm_clear):
                FRONTEND_LOG_PATH.unlink(missing_ok=True)
                st.rerun()
    else:
        render_empty_state(ICON_CLIPBOARD, "No Inspections Yet", "Check an image or video to record your first safety log entry.")

st.markdown(
    f'<div class="ss-footer"><span>SafeSite — Construction Site PPE Monitoring</span>'
    f'<span>Log: {html.escape(str(FRONTEND_LOG_PATH))}</span></div>',
    unsafe_allow_html=True,
)
