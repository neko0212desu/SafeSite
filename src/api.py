"""FastAPI backend for SafeSite PPE detection, CSV logging, and Telegram alerts."""

import base64
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from src.detector import (
    PersonTracker,
    SafetyDetector,
    draw_tracked_frame,
    log_alerts_csv,
    read_recent_alerts,
)
from src import telegram_bot

app = FastAPI(title="SafeSite API", version="1.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = SafetyDetector()


def decode_image(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")
    return image


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": detector.is_loaded,
        "model_path": detector.model_path,
        "telegram_configured": telegram_bot.is_configured(),
    }


@app.get("/alerts")
def get_alerts(limit: int = 20):
    """Return recent CSV alert log rows."""
    return {"alerts": read_recent_alerts(limit=limit)}


@app.post("/detect")
async def detect_ppe(
    file: UploadFile = File(...),
    conf: float = Form(0.30),
    violation_conf: float = Form(0.20),
    send_alert: bool = Form(False),
):
    if not detector.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=f"Model not found at '{detector.model_path}'. Run 'python scripts/train.py' first.",
        )

    image = decode_image(await file.read())
    result = detector.detect(image, conf=conf, violation_conf=violation_conf)
    log_alerts_csv(file.filename or "upload.jpg", result["workers"], result["stray_violations"])

    alert_sent = False
    alert_message = ""
    if send_alert and result["status"] == "VIOLATION":
        alert_sent, alert_message = telegram_bot.send_safety_alert(
            result["annotated_bytes"],
            result["violations"],
            result["counts"],
        )

    image_b64 = base64.b64encode(result["annotated_bytes"]).decode("utf-8")

    return {
        "status": result["status"],
        "counts": result["counts"],
        "workers": result["workers"],
        "violations": result["violations"],
        "detections": result["detections"],
        "alert_sent": alert_sent,
        "alert_message": alert_message,
        "annotated_image_b64": image_b64,
    }


@app.post("/detect-video")
async def detect_video(
    file: UploadFile = File(...),
    conf: float = Form(0.30),
    violation_conf: float = Form(0.20),
    sample_fps: float = Form(2.0),
    send_alert: bool = Form(False),
):
    """Sample frames from an uploaded video, detect PPE violations, and return summary + keyframe."""
    if not detector.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=f"Model not found at '{detector.model_path}'. Run 'python scripts/train.py' first.",
        )

    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(fps / max(0.5, sample_fps))))

        frame_idx = 0
        sampled_frames = 0
        violation_frames = 0
        no_helmet_frames = 0
        no_vest_frames = 0
        best_score = -1
        best_result = None
        best_raw_frame = None

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                res = detector.detect(frame, conf=conf, violation_conf=violation_conf)
                sampled_frames += 1

                if res["status"] == "VIOLATION":
                    violation_frames += 1
                if res["counts"]["no_helmet"] > 0:
                    no_helmet_frames += 1
                if res["counts"]["no_vest"] > 0:
                    no_vest_frames += 1

                score = res["counts"]["no_helmet"] * 5 + res["counts"]["no_vest"] * 4 + res["counts"]["Person"]
                if score > best_score:
                    best_score = score
                    best_result = res
                    best_raw_frame = frame.copy()

            frame_idx += 1

        cap.release()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    if sampled_frames == 0 or best_result is None:
        raise HTTPException(status_code=400, detail="No frames could be read from the video.")

    status = "VIOLATION" if violation_frames > 0 else best_result["status"]
    violations = []
    if no_helmet_frames > 0:
        violations.append(f"Missing Helmet ({no_helmet_frames} frames)")
    if no_vest_frames > 0:
        violations.append(f"Missing Safety Vest ({no_vest_frames} frames)")

    log_alerts_csv(
        file.filename or "upload.mp4",
        best_result["workers"],
        best_result["stray_violations"],
    )

    alert_sent = False
    alert_message = ""
    if send_alert and status == "VIOLATION":
        alert_sent, alert_message = telegram_bot.send_safety_alert(
            best_result["annotated_bytes"],
            violations,
            best_result["counts"],
        )

    ok_raw, raw_jpg = cv2.imencode(".jpg", best_raw_frame)
    raw_keyframe_b64 = base64.b64encode(raw_jpg.tobytes()).decode("utf-8") if ok_raw else ""

    return {
        "status": status,
        "sampled_frames": sampled_frames,
        "violation_frames": violation_frames,
        "no_helmet_frames": no_helmet_frames,
        "no_vest_frames": no_vest_frames,
        "violations": violations,
        "keyframe_counts": best_result["counts"],
        "keyframe_workers": best_result["workers"],
        "alert_sent": alert_sent,
        "alert_message": alert_message,
        "keyframe_b64": base64.b64encode(best_result["annotated_bytes"]).decode("utf-8"),
        "raw_keyframe_b64": raw_keyframe_b64,
    }


@app.post("/detect-video-stream")
async def detect_video_stream(
    file: UploadFile = File(...),
    conf: float = Form(0.30),
    violation_conf: float = Form(0.20),
    sample_fps: float = Form(4.0),
    send_alert: bool = Form(False),
):
    """Stream annotated video frames and dynamic per-person violator counts as NDJSON."""
    if not detector.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=f"Model not found at '{detector.model_path}'. Run 'python scripts/train.py' first.",
        )

    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    video_bytes = await file.read()
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    def _stream():
        try:
            cap = cv2.VideoCapture(tmp_path)
            if not cap.isOpened():
                yield json.dumps({"type": "error", "detail": "Could not open video file."}) + "\n"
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
                    res = detector.detect(frame, conf=conf, violation_conf=violation_conf)
                    tracked_workers = tracker.update(res["workers"], frame)
                    summary = tracker.summary()
                    sampled_frames += 1

                    current_violators = sum(1 for w in tracked_workers if w["status"] == "VIOLATION")
                    if res["status"] == "VIOLATION":
                        violation_frames += 1

                    frame_bytes = draw_tracked_frame(
                        frame,
                        res["detections"],
                        tracked_workers,
                        summary,
                    )

                    score = res["counts"]["no_helmet"] * 5 + res["counts"]["no_vest"] * 4 + res["counts"]["Person"]
                    if score > best_score:
                        best_score = score
                        best_result = res
                        best_frame_bytes = frame_bytes
                        best_raw_frame = frame.copy()

                    progress = min(1.0, (frame_idx + 1) / total_frames) if total_frames > 0 else 0.0
                    yield json.dumps({
                        "type": "frame",
                        "sampled_frames": sampled_frames,
                        "progress": round(progress, 3),
                        "frame_status": res["status"],
                        "current_violators": current_violators,
                        **summary,
                        "frame_b64": base64.b64encode(frame_bytes).decode("utf-8"),
                    }) + "\n"

                frame_idx += 1

            cap.release()

            if sampled_frames == 0 or best_result is None:
                yield json.dumps({"type": "error", "detail": "No frames could be read from the video."}) + "\n"
                return

            final_summary = tracker.summary()
            status = (
                "VIOLATION"
                if (final_summary["unique_violators"] > 0 or violation_frames > 0)
                else best_result["status"]
            )

            violations = []
            if final_summary["no_helmet_violators"] > 0:
                violations.append(
                    f"Missing Helmet ({final_summary['no_helmet_violators']} person(s))"
                )
            if final_summary["no_vest_violators"] > 0:
                violations.append(
                    f"Missing Safety Vest ({final_summary['no_vest_violators']} person(s))"
                )

            log_alerts_csv(
                file.filename or "upload.mp4",
                best_result["workers"],
                best_result["stray_violations"],
            )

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

            yield json.dumps({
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
            }) + "\n"
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    return StreamingResponse(_stream(), media_type="application/x-ndjson")


@app.post("/alert")
async def trigger_alert(
    file: UploadFile = File(...),
    conf: float = Form(0.30),
    violation_conf: float = Form(0.20),
):
    """Run detection and send a Telegram group alert for the image."""
    if not detector.is_loaded:
        raise HTTPException(
            status_code=503,
            detail=f"Model not found at '{detector.model_path}'. Run 'python scripts/train.py' first.",
        )

    image = decode_image(await file.read())
    result = detector.detect(image, conf=conf, violation_conf=violation_conf)
    sent, msg = telegram_bot.send_safety_alert(
        result["annotated_bytes"],
        result["violations"],
        result["counts"],
    )
    return {"alert_sent": sent, "alert_message": msg, "status": result["status"]}
