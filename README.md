# SafeSite – AI-Based Construction Safety Monitoring System

SafeSite checks construction site **photos and videos** to verify whether workers are wearing **helmets** and **safety vests**, tracks unique workers and violators dynamically across video streams, logs every check to **CSV**, and sends instant **Telegram** alerts when safety gear is missing.

---

## System Architecture & Data Flow

```text
[Site Photo / Video]
        │
        ▼
[src/app.py — Streamlit Console]
  ├── Image Check (tab_image) ──(POST /detect)──────────────────┐
  ├── Video Check (tab_video) ──(POST /detect-video-stream)─────┼──▶ [src/api.py — FastAPI Backend]
  └── Safety Log  (tab_logs)  ──▶ outputs/frontend_safety_log.csv        │
                                                                         ▼
                                                               [src/detector.py]
                                                                 ├── SafetyDetector (YOLO11s: models/best.pt)
                                                                 ├── Per-worker PPE overlap matching
                                                                 ├── PersonTracker (IoU + HSV torso appearance + edge-exit pruning)
                                                                 └── Backend CSV: outputs/safety_alerts.csv
                                                                         │
                                                                         ▼ (optional / on violation)
                                                               [src/telegram_bot.py — Telegram Bot API]
```

### Key Components
1. **Frontend (`src/app.py`):** Streamlit inspection console with three tabs (**Image Check**, **Video Check**, **Safety Log (CSV)**). Resolves `API_URL` from `st.secrets["API_URL"]` or `.env`, streams live annotated frames from `/detect-video-stream`, and logs plain-English results to `outputs/frontend_safety_log.csv`.
2. **Backend API (`src/api.py`):** FastAPI server exposing:
   - `GET /health` — model and Telegram readiness check.
   - `POST /detect` — single-image PPE detection and per-worker breakdown.
   - `POST /detect-video-stream` — streams NDJSON annotated frames (`frame_b64`) and live unique-person violator counts, ending with a summary event.
   - `POST /detect-video` & `GET /video-output/{filename}` — batch video annotation and file download.
   - `POST /alert` & `GET /alerts` — manual Telegram alert trigger and backend CSV log retrieval.
3. **Detection & Tracking Engine (`src/detector.py`):**
   - `SafetyDetector`: Runs `yolo11s` (`models/best.pt`) with dual thresholds (`conf=0.30` for `Person`/`helmet`/`vest`, `violation_conf=0.20` for `no_helmet`/`no_vest`) and associates PPE boxes to each `Person` (`min_overlap=0.50`).
   - `PersonTracker`: Distinguishes individual workers across video frames using bounding-box IoU, normalized center distance, HSV torso color histograms, and frame-edge exit pruning so unique violators are counted accurately without extra model overhead.
4. **Telegram Alerting (`src/telegram_bot.py`):** Posts annotated violation snapshots and summary captions to a configured Telegram group via `sendPhoto`.

For deeper component details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Project Structure

```text
safesite/
├── src/
│   ├── api.py              # FastAPI backend (/health, /detect, /detect-video, /detect-video-stream, /alert, /alerts)
│   ├── app.py              # Streamlit inspection console (Image Check, Live Video Check, Safety Log)
│   ├── detector.py         # SafetyDetector (YOLO11s), PersonTracker (IoU + HSV), & backend CSV logging
│   └── telegram_bot.py     # Telegram Bot API alert sender
├── scripts/
│   ├── data.yaml           # 5-class YOLO dataset configuration
│   └── train.py            # Train YOLO11s and save models/best.pt
├── tests/
│   ├── test_cases.py       # End-to-end image test cases (compliant vs violation)
│   └── test_videos.py      # End-to-end video test runner
├── docs/
│   ├── ARCHITECTURE.md     # Technical component guide
│   └── WINDOWS_SETUP.md    # Windows setup & run guide
├── assets/                 # UI banner and PPE reference assets
├── .streamlit/config.toml  # Streamlit theme configuration
├── models/best.pt          # Trained 5-class YOLO11s weights
├── samples/                # Sample images and videos for testing
├── run_windows.bat         # Windows launcher script
└── requirements.txt        # Python dependencies
```

---

## 1. Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root (optional for local defaults; required for Telegram alerts):

```env
API_URL=http://localhost:8000
TELEGRAM_BOT_TOKEN=your_bot_token_here
TELEGRAM_CHAT_ID=-1001234567890
```

---

## 2. Running Locally (Backend + Frontend)

Open **two terminals** (both with `.venv` activated):

**Terminal 1 – Backend (FastAPI):**
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 2 – Frontend (Streamlit):**
```bash
streamlit run src/app.py
```

Open `http://localhost:8501` in your browser.
- On **Windows**, you can also use `run_windows.bat`.
- Check `http://localhost:8000/health` to confirm `model_loaded: true`.

---

## 3. CSV Safety Logs

- **Frontend Log (`outputs/frontend_safety_log.csv`):** Records every image and video check (`Date`, `Time`, `Source`, `File`, `Result`, `Safe Workers`, `Total Workers`, `Missing Gear`) and can be filtered or downloaded from the **Safety Log (CSV)** tab.
- **Backend Alert Log (`outputs/safety_alerts.csv`):** Records granular per-worker status rows from the API and test scripts.

---

## 4. Training & Testing (Developer Commands)

- **Train the YOLO11s model** (saves weights to `models/best.pt`):
  ```bash
  python scripts/train.py
  ```
- **Run image test cases** (`samples/case1_compliant.jpg` → `SAFE`, `samples/case2_violation.jpg` → `VIOLATION`):
  ```bash
  python tests/test_cases.py
  ```
- **Run video test suite** (processes videos in `samples/videos/` and saves annotated outputs to `outputs/videos/`):
  ```bash
  python tests/test_videos.py
  ```

---

## 5. Telegram Group Alerts

1. Open Telegram, search for **@BotFather**, send `/newbot`, and copy the **Bot Token**.
2. Create a Telegram group and add your bot to the group.
3. Send a message in the group, then visit `https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates` to copy the negative group `"id"`.
4. Add `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` to `.env` (or your host's environment variables) and restart FastAPI.

---

## 6. Deployment

- **Backend (FastAPI):** Host `uvicorn src.api:app --host 0.0.0.0 --port $PORT` with `models/best.pt` on a platform with sufficient RAM for PyTorch + YOLO11s (e.g., **Hugging Face Spaces Docker (16 GB RAM)**, **Railway**, or **Render**). Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in the host's environment variables.
- **Frontend (Streamlit Community Cloud):** Deploy `src/app.py` and set `API_URL` in **App Settings → Secrets**:
  ```toml
  API_URL = "https://your-backend-url"
  ```
