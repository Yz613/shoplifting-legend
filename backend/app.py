"""
FastAPI server — MJPEG video stream, WebSocket alerts, REST API.

Endpoints:
  GET  /                 → serves dashboard HTML
  GET  /video_feed       → MJPEG stream with bounding-box overlays
  GET  /api/alerts       → JSON list of recent alerts
  GET  /api/stats        → JSON stats (fps, persons, total_alerts)
  POST /api/source/webcam → switch to webcam
  POST /api/source/demo   → switch to demo mode
  POST /api/upload        → upload video file for analysis
  WS   /ws               → WebSocket push for real-time alerts
"""

import asyncio
import threading
import time
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from alert_manager import AlertManager
from detector import Detector

# ─── App setup ───────────────────────────────────────────────────────────────
app = FastAPI(title="Shoplifting Detector API")

alert_manager = AlertManager()
detector: Optional[Detector] = None
detector_thread: Optional[threading.Thread] = None
current_source_label: str = "WAITING"

# WebSocket connections pool
ws_clients: list[WebSocket] = []

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
UPLOADS_DIR  = Path(__file__).parent / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

# ─── WebSocket broadcast ──────────────────────────────────────────────────────
async def broadcast_alert(alert_dict: dict):
    dead = []
    for ws in ws_clients:
        try:
            await ws.send_json({"type": "alert", "data": alert_dict})
        except Exception:
            dead.append(ws)
    for d in dead:
        if d in ws_clients:
            ws_clients.remove(d)

alert_manager.register_callback(broadcast_alert)

# ─── Detector lifecycle ───────────────────────────────────────────────────────
def _run_detector(source, use_demo: bool):
    global detector
    try:
        for _ in detector.process_source(source):
            if not detector._running:
                break
    except Exception as e:
        print(f"[Detector thread] Error: {e}")

def start_detector(source=None, use_demo: bool = False):
    """
    Start the detector.
    - use_demo=True: synthetic scene, no real video needed
    - use_demo=False + source=path: run YOLOv8 on a real video/webcam
    """
    global detector, detector_thread, current_source_label

    # Stop existing detector
    if detector:
        detector.stop()
    if detector_thread and detector_thread.is_alive():
        detector_thread.join(timeout=4)

    detector = Detector(
        alert_manager=alert_manager,
        camera_id=f"CAM-{int(time.time()) % 1000:03d}",
        use_demo_mode=use_demo,
    )

    # In demo mode we still pass source=0 but process_source will route to demo loop
    src = source if source is not None else 0

    detector_thread = threading.Thread(
        target=_run_detector, args=(src, use_demo), daemon=True
    )
    detector_thread.start()
    print(f"[Server] Detector started — demo={use_demo}  source={src}")


# ─── Static-like MJPEG placeholder ───────────────────────────────────────────
def _make_waiting_frame(message: str = "Upload a video to begin", sub: str = "") -> bytes:
    frame = np.zeros((480, 854, 3), dtype=np.uint8)
    frame[:] = (18, 20, 28)

    # Grid lines for visual interest
    for x in range(0, 854, 60):
        cv2.line(frame, (x, 0), (x, 480), (28, 32, 44), 1)
    for y in range(0, 480, 60):
        cv2.line(frame, (0, y), (854, y), (28, 32, 44), 1)

    # Center icon area
    cx, cy = 427, 200
    cv2.circle(frame, (cx, cy), 55, (40, 50, 80), -1)
    cv2.circle(frame, (cx, cy), 55, (70, 90, 140), 2)
    # Camera icon lines
    cv2.rectangle(frame, (cx - 22, cy - 14), (cx + 22, cy + 14), (100, 130, 200), 2)
    cv2.circle(frame, (cx, cy), 8, (100, 130, 200), 2)
    cv2.circle(frame, (cx + 18, cy - 14), 5, (100, 130, 200), -1)

    # Main message
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(message, font, 0.75, 2)[0]
    tx = cx - text_size[0] // 2
    cv2.putText(frame, message, (tx, cy + 80), font, 0.75, (180, 190, 220), 2)

    if sub:
        sub_size = cv2.getTextSize(sub, font, 0.45, 1)[0]
        sx = cx - sub_size[0] // 2
        cv2.putText(frame, sub, (sx, cy + 110), font, 0.45, (90, 100, 130), 1)

    # Bottom label
    cv2.putText(frame, "RetailGuard AI  |  Shoplifting Detection",
                (20, 465), font, 0.38, (55, 65, 90), 1)

    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return bytes(buf)


# ─── Startup — just show the waiting screen, no auto-start ───────────────────
@app.on_event("startup")
async def startup():
    print("[Server] Ready — waiting for video source.")
    print("[Server] Upload a video file or click 'Demo Mode' in the dashboard.")


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = FRONTEND_DIR / "index.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text())
    return HTMLResponse("<h1>Frontend not found</h1>", status_code=404)


def _mjpeg_generator():
    """Yields MJPEG frames from the detector."""
    boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    while True:
        if detector is None or not detector._running:
            jpeg = _make_waiting_frame(
                "Upload a video to begin",
                "Use the '📂 Upload Video' button above"
            )
        else:
            jpeg = detector.get_annotated_frame_jpeg()
            if jpeg is None:
                jpeg = _make_waiting_frame("Initializing detector...")

        yield boundary + jpeg + b"\r\n"
        time.sleep(1 / 25)  # ~25 fps


@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/alerts")
async def get_alerts(limit: int = 50):
    return JSONResponse({
        "alerts": alert_manager.get_recent(limit),
        "total": alert_manager.total_count
    })


@app.get("/api/stats")
async def get_stats():
    d = detector
    running = d is not None and d._running
    return JSONResponse({
        "fps": d.fps_display if d else 0,
        "active_persons": d.active_persons if d else 0,
        "total_alerts": alert_manager.total_count,
        "frame_count": d.frame_count if d else 0,
        "source": current_source_label,
        "running": running,
    })


@app.post("/api/source/webcam")
async def use_webcam():
    global current_source_label
    current_source_label = "WEBCAM"
    start_detector(source=0, use_demo=False)
    return {"status": "ok", "source": "webcam"}


@app.post("/api/source/demo")
async def use_demo():
    global current_source_label
    current_source_label = "DEMO"
    start_detector(use_demo=True)
    return {"status": "ok", "source": "demo"}


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    global current_source_label
    save_path = UPLOADS_DIR / file.filename
    content = await file.read()
    save_path.write_bytes(content)
    current_source_label = file.filename
    # IMPORTANT: use_demo=False so real YOLOv8 runs on the actual video
    start_detector(source=str(save_path), use_demo=False)
    return {"status": "ok", "source": str(save_path), "filename": file.filename}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    ws_clients.append(ws)
    d = detector
    await ws.send_json({
        "type": "connected",
        "stats": {
            "fps": d.fps_display if d else 0,
            "active_persons": d.active_persons if d else 0,
            "total_alerts": alert_manager.total_count,
        }
    })

    try:
        while True:
            await asyncio.sleep(2)
            d = detector
            await ws.send_json({
                "type": "stats",
                "fps": d.fps_display if d else 0,
                "active_persons": d.active_persons if d else 0,
                "total_alerts": alert_manager.total_count,
                "source": current_source_label,
            })
    except WebSocketDisconnect:
        pass
    finally:
        if ws in ws_clients:
            ws_clients.remove(ws)


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
