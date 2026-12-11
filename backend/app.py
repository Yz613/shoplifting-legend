"""
FastAPI server — MJPEG stream, WebSocket alerts, REST API, video recording, and Google Auth.
"""

import asyncio
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Request, Depends, HTTPException, status
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware
from authlib.integrations.starlette_client import OAuth
from dotenv import load_dotenv

try:
    from .alert_manager import AlertManager
    from .camera_config_store import CameraConfigStore, clamp_kinematic_threshold
    from .detector import Detector
    from .runtime_config import load_runtime_config
except ImportError:
    from alert_manager import AlertManager
    from camera_config_store import CameraConfigStore, clamp_kinematic_threshold
    from detector import Detector
    from runtime_config import load_runtime_config

load_dotenv()

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="ShopliftGuard API")

# Add ProxyHeadersMiddleware to trust the X-Forwarded-Proto from Render
app.add_middleware(ProxyHeadersMiddleware, trusted_hosts="*")

# Explicitly configure session. Use lax for OAuth top-level redirects.
app.add_middleware(
    SessionMiddleware, 
    secret_key=os.environ.get("SECRET_KEY", "fallback_secret_12345"),
    same_site="lax",
    https_only=False # Render terminates HTTPS, but ProxyHeaders fixes the scheme
)

oauth = OAuth()
oauth.register(
    name='google',
    server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',
    client_id=os.environ.get("GOOGLE_CLIENT_ID"),
    client_secret=os.environ.get("GOOGLE_CLIENT_SECRET"),
    client_kwargs={
        'scope': 'openid email profile'
    }
)

alert_manager = AlertManager()
camera_config_store = CameraConfigStore()
detector:        Optional[Detector]       = None
detector_thread: Optional[threading.Thread] = None
current_source_label: str = "WAITING"
current_camera_id: str = "CAM-01"
current_custom_zone: Optional[list] = None


class DispositionRequest(BaseModel):
    disposition: Literal["pending", "true_positive", "false_positive", "uncertain"]
    review_note: Optional[str] = Field(default=None, max_length=500)


class MissedEventRequest(BaseModel):
    recording_filename: str = Field(..., min_length=1, max_length=255)
    camera_id: Optional[str] = Field(default=None, max_length=100)
    timestamp_start: float = Field(..., ge=0.0)
    timestamp_end: Optional[float] = Field(default=None, ge=0.0)
    note: Optional[str] = Field(default=None, max_length=500)


class DetectorConfigPatch(BaseModel):
    kinematic_threshold: Optional[float] = None
    scoring_mode: Optional[Literal["kinematic", "heuristic"]] = None
    camera_id: Optional[str] = Field(default=None, max_length=100)

ws_clients: list[WebSocket] = []

FRONTEND_DIR   = Path(__file__).parent.parent / "frontend"
UPLOADS_DIR    = Path(__file__).parent / "uploads"
RECORDINGS_DIR = Path(__file__).parent / "recordings"
ALERTS_DIR     = Path(__file__).parent / "alerts"
UPLOADS_DIR.mkdir(exist_ok=True)
RECORDINGS_DIR.mkdir(exist_ok=True)
ALERTS_DIR.mkdir(exist_ok=True)

# ── Auth Dependency ───────────────────────────────────────────────────────────
def get_user(request: Request):
    user = request.session.get('user')
    return user

def require_auth(request: Request):
    user = get_user(request)
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    return user

# ── Auth Endpoints ────────────────────────────────────────────────────────────
@app.get("/login")
async def login(request: Request):
    scheme = request.headers.get("x-forwarded-proto", "http")
    host = request.headers.get("host", "localhost:8000")
    redirect_uri = f"{scheme}://{host}/auth"
    return await oauth.google.authorize_redirect(request, redirect_uri)

@app.get("/auth")
async def auth(request: Request):
    try:
        token = await oauth.google.authorize_access_token(request)
        user = token.get('userinfo')
        if user:
            request.session['user'] = dict(user)
        return RedirectResponse(url='/')
    except Exception as e:
        print("Auth error:", e)
        # Instead of silently failing, show the error to the user
        return HTMLResponse(f"<h3>Authentication Failed</h3><p>{str(e)}</p><br><a href='/login'>Try Again</a>")

@app.get("/logout")
async def logout(request: Request):
    request.session.pop('user', None)
    return RedirectResponse(url='/')


# ── WebSocket broadcast ───────────────────────────────────────────────────────
async def broadcast(msg: dict):
    dead = []
    for ws in ws_clients:
        try:
            await ws.send_json(msg)
        except Exception:
            dead.append(ws)
    for d in dead:
        if d in ws_clients:
            ws_clients.remove(d)

MAIN_LOOP = None

@app.on_event("startup")
async def startup():
    global MAIN_LOOP
    MAIN_LOOP = asyncio.get_running_loop()
    print("[Server] Ready — waiting for video source.")

alert_manager.register_callback(
    lambda a: _schedule_broadcast({"type": "alert", "data": a})
)

def _schedule_broadcast(msg: dict):
    if MAIN_LOOP and not MAIN_LOOP.is_closed():
        try:
            asyncio.run_coroutine_threadsafe(broadcast(msg), MAIN_LOOP)
        except Exception:
            pass

# ── Waiting frame ─────────────────────────────────────────────────────────────
def _waiting_jpeg(text="Upload a video to begin", sub="") -> bytes:
    frame = np.zeros((480, 854, 3), dtype=np.uint8)
    frame[:] = (18, 20, 28)
    for x in range(0, 854, 60):
        cv2.line(frame, (x, 0), (x, 480), (27, 30, 42), 1)
    for y in range(0, 480, 60):
        cv2.line(frame, (0, y), (854, y), (27, 30, 42), 1)
    cx, cy = 427, 200
    cv2.circle(frame, (cx, cy), 54, (38, 48, 78), -1)
    cv2.circle(frame, (cx, cy), 54, (68, 88, 138), 2)
    ts = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)[0]
    cv2.putText(frame, text, (cx - ts[0]//2, cy+80), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (175,185,215), 2)
    if sub:
        ss = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
        cv2.putText(frame, sub, (cx - ss[0]//2, cy+108), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (85,95,125), 1)
    cv2.putText(frame, "ShopliftGuard AI", (20, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (52,60,85), 1)
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return bytes(buf)

# ── Detector lifecycle ────────────────────────────────────────────────────────
def _run_detector(source, use_demo: bool):
    try:
        for _ in detector.process_source(source):
            if not detector._running:
                break
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[Detector thread] {e}")


def _resolve_camera_id(*, use_demo: bool, source=None, filename: str = "", camera_id: Optional[str] = None) -> str:
    if camera_id and camera_id.strip():
        return camera_id.strip()
    if use_demo:
        return "DEMO-CAM"
    if filename == "webcam" or source == 0:
        return "WEBCAM-01"
    if filename:
        stem = "".join(c for c in Path(filename).stem if c.isalnum() or c in "_-")[:24]
        if stem:
            return f"UPLOAD-{stem}"
    return "CAM-01"


def _build_detector(*, use_demo: bool, recording_path: Optional[str], camera_id: str) -> Detector:
    runtime = load_runtime_config()
    override = camera_config_store.get_camera_config(camera_id)
    if override:
        overrides = {}
        if override.get("kinematic_threshold") is not None:
            overrides["kinematic_threshold"] = clamp_kinematic_threshold(override["kinematic_threshold"])
        if override.get("scoring_mode") in {"kinematic", "heuristic"}:
            overrides["scoring_mode"] = override["scoring_mode"]
        if overrides:
            runtime = runtime.with_overrides(**overrides)
    print(f"[Server] Detector config ({camera_id}): {runtime.summary_line()}")
    return Detector(
        alert_manager=alert_manager,
        camera_id=camera_id,
        model_size=runtime.requested_model,
        confidence=runtime.confidence,
        use_demo_mode=use_demo,
        recording_path=recording_path,
        custom_zone=current_custom_zone,
        detector_weights=runtime.detector_weights,
        pose_weights=runtime.pose_weights,
        tracker_config=runtime.tracker_config,
        detector_imgsz=runtime.detector_imgsz,
        pose_imgsz=runtime.pose_imgsz,
        benchmark_mode=runtime.benchmark_mode,
        scoring_mode=runtime.scoring_mode,
        kinematic_threshold=runtime.kinematic_threshold,
        kinematic_score_every_frames=runtime.kinematic_score_every_frames,
    )

def start_detector(source=None, use_demo: bool = False, filename: str = "", camera_id: Optional[str] = None):
    global detector, detector_thread, current_source_label, current_camera_id

    if detector:
        detector.stop()
    if detector_thread and detector_thread.is_alive():
        detector_thread.join(timeout=4)

    # Build recording path for real video sources
    rec_path = None
    if not use_demo and source is not None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = Path(filename).stem if filename else "recording"
        rec_path = str(RECORDINGS_DIR / f"{base}_{ts}.mp4")

    resolved_cam_id = _resolve_camera_id(
        use_demo=use_demo,
        source=source,
        filename=filename,
        camera_id=camera_id,
    )
    current_camera_id = resolved_cam_id

    detector = _build_detector(
        use_demo=use_demo,
        recording_path=rec_path,
        camera_id=resolved_cam_id,
    )

    src = source if source is not None else 0
    detector_thread = threading.Thread(target=_run_detector, args=(src, use_demo), daemon=True)
    detector_thread.start()
    print(f"[Server] Detector started — cam={resolved_cam_id}  demo={use_demo}  source={src}  rec={rec_path}")

# ── Dashboard ─────────────────────────────────────────────────────────────────
@app.get("/health")
async def health_check():
    return JSONResponse({"status": "ok"})

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    user = get_user(request)
    if not user:
        return RedirectResponse(url='/login')
    
    p = FRONTEND_DIR / "index.html"
    if p.exists():
        html_content = p.read_text().replace("</head>", f"<script>window.USER_EMAIL = '{user.get('email')}';</script></head>")
        return HTMLResponse(html_content)
    return HTMLResponse("<h1>Not found</h1>", 404)

# ── MJPEG stream ──────────────────────────────────────────────────────────────
def _mjpeg_gen():
    boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    while True:
        if detector is None or not detector._running:
            jpeg = _waiting_jpeg("Upload a video to begin", "Use '📂 Upload Video' above")
        else:
            jpeg = detector.get_annotated_frame_jpeg() or _waiting_jpeg("Initializing…")
        yield boundary + jpeg + b"\r\n"
        time.sleep(1 / 25)

@app.get("/video_feed")
async def video_feed(request: Request):
    user = get_user(request)
    if not user:
        return RedirectResponse(url='/login')
    return StreamingResponse(
        _mjpeg_gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache"},
    )

# ── Alerts + Stats ────────────────────────────────────────────────────────────
@app.get("/api/alerts")
async def get_alerts(limit: int = 100, user: dict = Depends(require_auth)):
    return JSONResponse({"alerts": alert_manager.get_recent(limit), "total": alert_manager.total_count})

@app.get("/api/alerts/history")
async def get_history(limit: int = 500, user: dict = Depends(require_auth)):
    # Canonical history endpoint: includes both active + archived alerts.
    return JSONResponse({"alerts": alert_manager.get_history(limit), "total": alert_manager.total_count})

@app.post("/api/alerts/clear")
async def clear_alerts(user: dict = Depends(require_auth)):
    count = alert_manager.archive_all()
    # Also broadcast an event so all connected clients clear their screen instantly
    _schedule_broadcast({"type": "alerts_cleared"})
    return JSONResponse({"archived": count})

@app.post("/api/alerts/{alert_id}/archive")
async def archive_alert(alert_id: str, user: dict = Depends(require_auth)):
    success = alert_manager.archive_alert(alert_id)
    if success:
        # Broadcast sync refresh to all watchers
        _schedule_broadcast({"type": "alerts_cleared"})
    return JSONResponse({"archived": success})


@app.post("/api/alerts/{alert_id}/disposition")
async def set_alert_disposition(
    alert_id: str,
    payload: DispositionRequest,
    user: dict = Depends(require_auth),
):
    operator_email = user.get("email") or "unknown"
    try:
        updated = alert_manager.set_disposition(
            alert_id=alert_id,
            disposition=payload.disposition,
            reviewed_by=operator_email,
            review_note=payload.review_note,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    if updated is None:
        raise HTTPException(status_code=404, detail="Alert not found")

    cam_id = updated.get("camera_id") or (detector.camera_id if detector else current_camera_id)
    metrics = alert_manager.get_camera_metrics(camera_id=cam_id)
    _schedule_broadcast({
        "type": "alert_disposition_updated",
        "data": updated,
        "metrics": metrics,
    })
    return JSONResponse({"status": "ok", "alert": updated, "metrics": metrics})


@app.get("/api/alerts/metrics")
async def get_alert_metrics(camera_id: Optional[str] = None, user: dict = Depends(require_auth)):
    target_cam = camera_id or (detector.camera_id if detector else None)
    return JSONResponse(alert_manager.get_camera_metrics(camera_id=target_cam))


@app.post("/api/incidents/missed")
async def report_missed_event(
    payload: MissedEventRequest,
    user: dict = Depends(require_auth),
):
    operator_email = user.get("email") or "unknown"
    target_cam = payload.camera_id or (detector.camera_id if detector else current_camera_id)
    end_ts = payload.timestamp_end if payload.timestamp_end is not None else payload.timestamp_start
    if end_ts < payload.timestamp_start:
        raise HTTPException(status_code=422, detail="timestamp_end must be >= timestamp_start")
    try:
        record = alert_manager.add_missed_event(
            recording_filename=payload.recording_filename,
            camera_id=target_cam,
            timestamp_start=payload.timestamp_start,
            timestamp_end=end_ts,
            reported_by=operator_email,
            note=payload.note,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    _schedule_broadcast({"type": "missed_event_reported", "data": record})
    return JSONResponse({"status": "ok", "missed_event": record}, status_code=201)


@app.get("/api/incidents/missed")
async def list_missed_events(
    camera_id: Optional[str] = None,
    limit: int = 200,
    user: dict = Depends(require_auth),
):
    return JSONResponse({"missed_events": alert_manager.get_missed_events(camera_id=camera_id, limit=limit)})


@app.get("/api/stats")
async def get_stats(user: dict = Depends(require_auth)):
    d = detector
    return JSONResponse({
        "fps":            d.fps_display if d else 0,
        "active_persons": d.active_persons if d else 0,
        "total_alerts":   alert_manager.total_count,
        "frame_count":    d.frame_count if d else 0,
        "source":         current_source_label,
        "camera_id":      d.camera_id if d else current_camera_id,
        "running":        bool(d and d._running),
    })


@app.get("/api/detector/config")
async def get_detector_config(camera_id: Optional[str] = None, user: dict = Depends(require_auth)):
    d = detector
    if d is not None and (camera_id is None or camera_id == d.camera_id):
        config = d.get_runtime_config()
    else:
        target_cam = camera_id or current_camera_id
        config = load_runtime_config().as_dict()
        config["camera_id"] = target_cam
        override = camera_config_store.get_camera_config(target_cam)
        if override:
            if override.get("kinematic_threshold") is not None:
                config["kinematic_threshold"] = clamp_kinematic_threshold(override["kinematic_threshold"])
            if override.get("scoring_mode") in {"kinematic", "heuristic"}:
                config["scoring_mode"] = override["scoring_mode"]
    return JSONResponse(config)


@app.patch("/api/detector/config")
async def patch_detector_config(
    payload: DetectorConfigPatch,
    user: dict = Depends(require_auth),
):
    if payload.kinematic_threshold is None and payload.scoring_mode is None:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one of kinematic_threshold or scoring_mode",
        )

    operator_email = user.get("email") or "unknown"
    d = detector
    target_cam = (
        payload.camera_id.strip()
        if payload.camera_id and payload.camera_id.strip()
        else (d.camera_id if d is not None else current_camera_id)
    )

    clamped_threshold = None
    if payload.kinematic_threshold is not None:
        try:
            clamped_threshold = clamp_kinematic_threshold(payload.kinematic_threshold)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    saved = camera_config_store.set_camera_config(
        target_cam,
        kinematic_threshold=clamped_threshold,
        scoring_mode=payload.scoring_mode,
        updated_by=operator_email,
    )

    if d is not None and d.camera_id == target_cam:
        config = d.update_runtime_config(
            kinematic_threshold=clamped_threshold,
            scoring_mode=payload.scoring_mode,
        )
    else:
        config = load_runtime_config().as_dict()
        config["camera_id"] = target_cam
        if saved.get("kinematic_threshold") is not None:
            config["kinematic_threshold"] = saved["kinematic_threshold"]
        if saved.get("scoring_mode") is not None:
            config["scoring_mode"] = saved["scoring_mode"]

    config["updated_by"] = saved.get("updated_by")
    config["updated_at"] = saved.get("updated_at")
    _schedule_broadcast({"type": "detector_config_updated", "data": config})
    return JSONResponse(config)

# ── Source switching ───────────────────────────────────────────────────────────
@app.post("/api/source/webcam")
async def use_webcam(user: dict = Depends(require_auth)):
    global current_source_label
    current_source_label = "WEBCAM"
    start_detector(source=0, use_demo=False, filename="webcam")
    return {"status": "ok"}

@app.post("/api/source/demo")
async def use_demo(user: dict = Depends(require_auth)):
    global current_source_label
    current_source_label = "DEMO"
    start_detector(use_demo=True)
    return {"status": "ok"}

@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...), user: dict = Depends(require_auth)):
    global current_source_label
    import shutil
    try:
        # Sanitize filename
        safe_name = "".join(c for c in file.filename if c.isalnum() or c in "._- ")
        if not safe_name: safe_name = "upload.mp4"
        
        save_path = UPLOADS_DIR / safe_name
        
        # Stream the upload instead of `await file.read()` which causes OOM on small instances
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        current_source_label = safe_name
        start_detector(source=str(save_path), use_demo=False, filename=safe_name)
        return {"status": "ok", "filename": safe_name}
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

# ── Custom Zones ──────────────────────────────────────────────────────────────
@app.post("/api/zones")
async def save_custom_zone(request: Request, user: dict = Depends(require_auth)):
    global current_custom_zone, detector
    data = await request.json()
    new_zone = data.get("zone")
    if new_zone and isinstance(new_zone, list):
        current_custom_zone = new_zone
        if detector:
            detector.set_custom_zone(new_zone)
    return {"status": "ok", "zone": current_custom_zone}

@app.delete("/api/zones")
async def clear_custom_zone(user: dict = Depends(require_auth)):
    global current_custom_zone, detector
    current_custom_zone = None
    if detector:
        detector.set_custom_zone(None)
    return {"status": "ok"}

# ── Recordings ────────────────────────────────────────────────────────────────
@app.get("/api/recordings")
async def list_recordings(user: dict = Depends(require_auth)):
    recs = []
    for f in sorted(RECORDINGS_DIR.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
        stat = f.stat()
        # Try to get duration via OpenCV
        duration = 0
        try:
            cap = cv2.VideoCapture(str(f))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            duration = int(frames / fps)
            cap.release()
        except Exception:
            pass

        recs.append({
            "filename":   f.name,
            "size_mb":    round(stat.st_size / 1_048_576, 1),
            "created":    datetime.fromtimestamp(stat.st_mtime).strftime("%b %d, %H:%M"),
            "duration_s": duration,
        })
    return JSONResponse({"recordings": recs})

@app.get("/recordings/{filename}")
async def serve_recording(filename: str, user: dict = Depends(require_auth)):
    path = RECORDINGS_DIR / filename
    if not path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(str(path), media_type="video/mp4", headers={
        "Accept-Ranges": "bytes",
        "Cache-Control": "no-cache",
    })

# ── Alert Video Clips ─────────────────────────────────────────────────────────
@app.get("/alerts/{filename}")
async def serve_alert_clip(filename: str, user: dict = Depends(require_auth)):
    path = ALERTS_DIR / filename
    if not path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(str(path), media_type="video/mp4", headers={
        "Accept-Ranges": "bytes",
        "Cache-Control": "public, max-age=31536000",
    })

# ── WebSocket ──────────────────────────────────────────────────────────────────
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    # Depending on the client, WebSocket headers might not pass cookies easily,
    # but browser JS does pass cookies! So we can check session here too.
    user = ws.session.get('user')
    if not user:
        await ws.close(code=status.WS_1008_POLICY_VIOLATION)
        return
        
    await ws.accept()
    ws_clients.append(ws)
    d = detector
    await ws.send_json({"type": "connected", "stats": {
        "fps": d.fps_display if d else 0,
        "active_persons": d.active_persons if d else 0,
        "total_alerts":   alert_manager.total_count,
        "camera_id":      d.camera_id if d else current_camera_id,
    }})
    try:
        while True:
            await asyncio.sleep(1.5)
            d = detector
            await ws.send_json({
                "type":           "stats",
                "fps":            d.fps_display if d else 0,
                "active_persons": d.active_persons if d else 0,
                "total_alerts":   alert_manager.total_count,
                "frame_count":    d.frame_count if d else 0,
                "source":         current_source_label,
                "camera_id":      d.camera_id if d else current_camera_id,
                "running":        bool(d and d._running),
            })
    except WebSocketDisconnect:
        pass
    finally:
        if ws in ws_clients:
            ws_clients.remove(ws)

# ── Browser webcam stream endpoint ────────────────────────────────────────────
@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket):
    """
    Browser sends raw JPEG frames as binary messages.
    Server processes each frame through the detector and sends back
    an annotated JPEG as a binary message.
    """
    user = ws.session.get("user")
    if not user:
        await ws.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await ws.accept()
    global current_source_label, current_camera_id, detector
    current_source_label = "BROWSER_CAM"
    current_camera_id = "BROWSER-CAM"

    # Spin up detector in demo/browser mode (no video source loop needed)
    if detector is None or not detector._running:
        detector = _build_detector(
            use_demo=False,
            recording_path=None,
            camera_id="BROWSER-CAM",
        )
        detector._running = True

    try:
        while True:
            raw = await ws.receive_bytes()
            # Decode incoming JPEG
            arr = np.frombuffer(raw, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            # Process through detector
            annotated = detector._process_frame(frame)

            # Encode annotated frame back as JPEG
            _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
            await ws.send_bytes(buf.tobytes())

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[ws/stream] error: {e}")
    finally:
        if detector:
            detector.flush_pending_clips()
            detector._running = False

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False, log_level="info")
