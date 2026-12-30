"""Core YOLO inference, per-worker PPE matching, and CSV alert logging."""

import csv
from datetime import datetime
import os
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# 5-class SafeSite model IDs (matches data.yaml)
TARGET_CLASSES = {
    0: "helmet",
    1: "vest",
    2: "Person",
    3: "no_helmet",
    4: "no_vest",
}
VIOLATION_CLASSES = {
    "no_helmet": "Missing Helmet",
    "no_vest": "Missing Safety Vest",
}
ALERT_LOG_PATH = Path("outputs/safety_alerts.csv")

# BGR colors for bounding boxes
COLORS = {
    "helmet": (40, 180, 70),      # Green
    "vest": (40, 180, 70),        # Green
    "Person": (220, 130, 30),     # Blue
    "no_helmet": (40, 40, 230),   # Red
    "no_vest": (40, 40, 230),     # Red
    "SAFE": (40, 180, 70),        # Green
    "VIOLATION": (40, 40, 230),   # Red
    "UNKNOWN": (0, 165, 255),     # Orange
}


def is_inside_person(person_box: list[int], obj_box: list[int], min_overlap: float = 0.50) -> bool:
    """Return True if at least `min_overlap` of obj_box lies inside person_box."""
    px1, py1, px2, py2 = person_box
    ox1, oy1, ox2, oy2 = obj_box
    inter_w = max(0, min(px2, ox2) - max(px1, ox1))
    inter_h = max(0, min(py2, oy2) - max(py1, oy1))
    obj_area = max(0, ox2 - ox1) * max(0, oy2 - oy1)
    return obj_area > 0 and (inter_w * inter_h) / obj_area >= min_overlap


def _box_iou(box_a: list[int], box_b: list[int]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _extract_appearance_hist(frame_bgr: np.ndarray | None, bbox: list[int]) -> np.ndarray | None:
    """Extract a normalized HSV Hue-Saturation histogram from the worker's torso region."""
    if frame_bgr is None:
        return None
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 12 or bh < 16:
        return None

    # Focus on the center torso crop to reduce background clutter
    cx1 = x1 + int(bw * 0.15)
    cx2 = x2 - int(bw * 0.15)
    cy1 = y1 + int(bh * 0.15)
    cy2 = y1 + int(bh * 0.75)
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def _hist_similarity(hist_a: np.ndarray | None, hist_b: np.ndarray | None) -> float:
    """Return appearance similarity in [0.0, 1.0] using Bhattacharyya distance."""
    if hist_a is None or hist_b is None:
        return 1.0
    dist = cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_BHATTACHARYYA)
    return max(0.0, min(1.0, 1.0 - float(dist)))


def _is_at_frame_edge(bbox: list[int], frame_shape: tuple[int, ...] | None, margin: int = 12) -> bool:
    """Return True if the bounding box touches the outer border of the frame."""
    if not frame_shape:
        return False
    h_img, w_img = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    return x1 <= margin or y1 <= margin or x2 >= (w_img - margin) or y2 >= (h_img - margin)


def _norm_center_dist(box_a: list[int], box_b: list[int]) -> float:
    """Center distance normalized by the average bounding box diagonal."""
    ax = (box_a[0] + box_a[2]) * 0.5
    ay = (box_a[1] + box_a[3]) * 0.5
    bx = (box_b[0] + box_b[2]) * 0.5
    by = (box_b[1] + box_b[3]) * 0.5
    diag_a = max(1.0, float(np.hypot(box_a[2] - box_a[0], box_a[3] - box_a[1])))
    diag_b = max(1.0, float(np.hypot(box_b[2] - box_b[0], box_b[3] - box_b[1])))
    avg_diag = (diag_a + diag_b) * 0.5
    return float(np.hypot(ax - bx, ay - by)) / avg_diag


class PersonTracker:
    """IoU + HSV appearance tracker to distinguish workers and count unique violators."""

    def __init__(
        self,
        iou_threshold: float = 0.20,
        min_appearance_sim: float = 0.45,
        max_missed: int = 6,
    ):
        self.iou_threshold = iou_threshold
        self.min_appearance_sim = min_appearance_sim
        self.max_missed = max_missed
        self.next_id = 1
        self.tracks: dict[int, dict] = {}
        self.seen_ids: set[int] = set()
        self.violator_ids: set[int] = set()
        self.no_helmet_ids: set[int] = set()
        self.no_vest_ids: set[int] = set()

    def update(self, workers: list[dict], frame_bgr: np.ndarray | None = None) -> list[dict]:
        """Match current frame workers using spatial + appearance similarity."""
        for track in self.tracks.values():
            track["missed"] += 1

        frame_shape = frame_bgr.shape if frame_bgr is not None else None
        used_tracks: set[int] = set()
        tracked_workers: list[dict] = []

        for w in workers:
            bbox = w["bbox"]
            hist = _extract_appearance_hist(frame_bgr, bbox)
            best_tid = None
            best_score = -1.0

            for tid, track in self.tracks.items():
                if tid in used_tracks:
                    continue

                app_sim = _hist_similarity(hist, track["hist"])
                if app_sim < self.min_appearance_sim:
                    continue

                iou = _box_iou(bbox, track["bbox"])
                dist_norm = _norm_center_dist(bbox, track["bbox"])
                if iou < self.iou_threshold and not (dist_norm <= 1.25 and app_sim >= 0.58):
                    continue

                score = 0.55 * iou + 0.45 * app_sim - 0.15 * dist_norm
                if score > best_score:
                    best_score = score
                    best_tid = tid

            if best_tid is None:
                best_tid = self.next_id
                self.next_id += 1
                merged_hist = hist
            else:
                prev_hist = self.tracks[best_tid]["hist"]
                if prev_hist is not None and hist is not None:
                    merged_hist = 0.8 * prev_hist + 0.2 * hist
                    cv2.normalize(merged_hist, merged_hist, alpha=1.0, norm_type=cv2.NORM_L1)
                else:
                    merged_hist = hist if hist is not None else prev_hist

            used_tracks.add(best_tid)
            self.tracks[best_tid] = {
                "bbox": bbox,
                "hist": merged_hist,
                "missed": 0,
                "at_edge": _is_at_frame_edge(bbox, frame_shape),
            }
            self.seen_ids.add(best_tid)

            if w["status"] == "VIOLATION":
                self.violator_ids.add(best_tid)
            if "Missing Helmet" in w.get("violations", []):
                self.no_helmet_ids.add(best_tid)
            if "Missing Safety Vest" in w.get("violations", []):
                self.no_vest_ids.add(best_tid)

            tracked_workers.append({**w, "track_id": best_tid})

        # Expire tracks that left via frame edge quickly so new entrants get fresh IDs
        stale = [
            tid
            for tid, t in self.tracks.items()
            if t["missed"] > (1 if t.get("at_edge") else self.max_missed)
        ]
        for tid in stale:
            del self.tracks[tid]

        return tracked_workers

    def summary(self) -> dict:
        return {
            "total_workers": len(self.seen_ids),
            "unique_violators": len(self.violator_ids),
            "no_helmet_violators": len(self.no_helmet_ids),
            "no_vest_violators": len(self.no_vest_ids),
        }


def draw_tracked_frame(
    image_bgr: np.ndarray,
    detections: list[dict],
    tracked_workers: list[dict],
    summary: dict,
) -> bytes:
    """Render bounding boxes with persistent Worker IDs and a live violator counter HUD."""
    annotated = image_bgr.copy()

    for det in detections:
        if det["label"] == "Person":
            continue
        x1, y1, x2, y2 = det["bbox"]
        color = COLORS[det["label"]]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        _draw_label(annotated, f"{det['label']} {det['confidence']:.2f}", x1, y1, color)

    for w in tracked_workers:
        x1, y1, x2, y2 = w["bbox"]
        color = COLORS[w["status"]]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        _draw_label(annotated, f"Worker #{w['track_id']}: {w['status']}", x1, y1, color)

    hud_text = (
        f"Workers: {summary['total_workers']}  |  "
        f"Violators: {summary['unique_violators']}"
    )
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (15, 23, 42), -1)
    cv2.putText(annotated, hud_text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    ok, jpeg = cv2.imencode(".jpg", annotated)
    return jpeg.tobytes() if ok else b""


def _draw_label(img: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(img, (x, max(0, y - th - 8)), (x + tw + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, max(th, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def log_alerts_csv(image_name: str, workers: list[dict], stray_violations: list[str]) -> None:
    """Append detection status rows to outputs/safety_alerts.csv."""
    ALERT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not ALERT_LOG_PATH.exists()
    timestamp = datetime.now().isoformat(timespec="seconds")

    with ALERT_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["Timestamp", "Image", "Worker ID", "Status", "Violations"])
        for w in workers:
            writer.writerow([timestamp, image_name, w["worker_id"], w["status"], "; ".join(w["violations"])])
        if stray_violations:
            writer.writerow([timestamp, image_name, "unassigned", "VIOLATION", "; ".join(stray_violations)])


def read_recent_alerts(limit: int = 20) -> list[dict]:
    """Return the most recent CSV alert log entries."""
    if not ALERT_LOG_PATH.exists():
        return []
    with ALERT_LOG_PATH.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[-limit:][::-1]


class SafetyDetector:
    """Wraps a trained 5-class YOLO model with per-worker PPE compliance checks."""

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path or os.getenv("MODEL_PATH", "models/best.pt")
        self.model = YOLO(self.model_path) if Path(self.model_path).exists() else None
        # Use model's own class names when available (works with both 5-class and 12-class weights)
        self.class_map = {
            cid: name for cid, name in (self.model.names.items() if self.model else TARGET_CLASSES.items())
            if name in TARGET_CLASSES.values()
        }

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def detect(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.30,
        violation_conf: float = 0.20,
        imgsz: int = 800,
    ) -> dict:
        """Run PPE detection with lower violation_conf for higher no_helmet/no_vest recall."""
        if not self.is_loaded:
            raise FileNotFoundError(f"Model not found at '{self.model_path}'. Run 'python train.py' first.")

        run_thresh = min(conf, violation_conf)
        results = self.model.predict(source=image_bgr, conf=run_thresh, imgsz=imgsz, verbose=False)[0]
        annotated = image_bgr.copy()

        counts = {"Person": 0, "helmet": 0, "vest": 0, "no_helmet": 0, "no_vest": 0}
        detections, persons, items = [], [], []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in self.class_map:
                continue

            label = self.class_map[cls_id]
            score = round(float(box.conf[0]), 3)
            needed = violation_conf if label in VIOLATION_CLASSES else conf
            if score < needed:
                continue

            bbox = [int(v) for v in box.xyxy[0]]
            det = {"label": label, "confidence": score, "bbox": bbox}
            counts[label] += 1
            detections.append(det)
            (persons if label == "Person" else items).append(det)

        matched_indices = set()
        workers = []
        for idx, person in enumerate(persons, start=1):
            pbox = person["bbox"]
            has_ppe = set()
            w_violations = []

            for i, item in enumerate(items):
                if is_inside_person(pbox, item["bbox"]):
                    matched_indices.add(i)
                    if item["label"] in ("helmet", "vest"):
                        has_ppe.add(item["label"])
                    elif item["label"] in VIOLATION_CLASSES:
                        w_violations.append(VIOLATION_CLASSES[item["label"]])

            if w_violations:
                w_status = "VIOLATION"
            elif {"helmet", "vest"}.issubset(has_ppe):
                w_status = "SAFE"
            else:
                w_status = "UNKNOWN"

            workers.append({
                "worker_id": idx,
                "status": w_status,
                "ppe_found": sorted(has_ppe),
                "violations": sorted(set(w_violations)),
                "bbox": pbox,
            })

        stray_violations = sorted({
            VIOLATION_CLASSES[item["label"]]
            for i, item in enumerate(items)
            if i not in matched_indices and item["label"] in VIOLATION_CLASSES
        })

        for item in items:
            x1, y1, x2, y2 = item["bbox"]
            color = COLORS[item["label"]]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            _draw_label(annotated, f"{item['label']} {item['confidence']:.2f}", x1, y1, color)

        for w in workers:
            x1, y1, x2, y2 = w["bbox"]
            color = COLORS[w["status"]]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            _draw_label(annotated, f"Worker {w['worker_id']}: {w['status']}", x1, y1, color)

        violations = []
        if counts["no_helmet"] > 0:
            violations.append(f"Missing Helmet ({counts['no_helmet']})")
        if counts["no_vest"] > 0:
            violations.append(f"Missing Safety Vest ({counts['no_vest']})")

        if any(w["status"] == "VIOLATION" for w in workers) or stray_violations:
            overall_status = "VIOLATION"
        elif any(w["status"] == "SAFE" for w in workers):
            overall_status = "SAFE"
        else:
            overall_status = "UNKNOWN" if workers else "SAFE"

        ok, jpeg = cv2.imencode(".jpg", annotated)
        return {
            "status": overall_status,
            "counts": counts,
            "workers": workers,
            "violations": violations,
            "stray_violations": stray_violations,
            "detections": detections,
            "annotated_bytes": jpeg.tobytes() if ok else b"",
        }
