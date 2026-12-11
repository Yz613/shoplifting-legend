"""
FastAPI server — MJPEG stream, WebSocket alerts, REST API, video recording, and Google Auth.
"""

import asyncio
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Request, Depends, HTTPException, status
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware
from authlib.integrations.starlette_client import OAuth
from dotenv import load_dotenv

from alert_manager import AlertManager
from detector import Detector
from retention import RetentionManager, resolve_safe_child
from runtime_config import format_expiry_label, load_retention_config, load_runtime_config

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
detector:        Optional[Detector]       = None
detector_thread: Optional[threading.Thread] = None
current_source_label: str = "WAITING"
current_custom_zone: Optional[list] = None

ws_clients: list[WebSocket] = []

FRONTEND_DIR   = Path(__file__).parent.parent / "frontend"
UPLOADS_DIR    = Path(__file__).parent / "uploads"
RECORDINGS_DIR = Path(__file__).parent / "recordings"
ALERTS_DIR     = Path(__file__).parent / "alerts"
UPLOADS_DIR.mkdir(exist_ok=True)
RECORDINGS_DIR.mkdir(exist_ok=True)
ALERTS_DIR.mkdir(exist_ok=True)

_active_uploads: set[Path] = set()
_active_uploads_lock = threading.Lock()


def _get_active_media_files() -> set[Path]:
    active: set[Path] = set()
    d = detector
    if d is not None:
        active.update(d.get_active_files())
    with _active_uploads_lock:
        active.update(_active_uploads)
    return active


retention_manager = RetentionManager(
    recordings_dir=RECORDINGS_DIR,
    uploads_dir=UPLOADS_DIR,
    alerts_dir=ALERTS_DIR,
    alert_manager=alert_manager,
    config_provider=load_retention_config,
    active_files_provider=_get_active_media_files,
)
_retention_task: Optional[asyncio.Task] = None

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


async def _retention_sweeper_loop():
    """Periodically enforce TTL expiration and local storage cap in the background."""
    while True:
        try:
            summary = await asyncio.to_thread(retention_manager.sweep)
            total_deleted = (
                summary["deleted_recordings"]
                + summary["deleted_uploads"]
                + summary["deleted_local_alerts"]
                + summary["deleted_cloud_alerts"]
                + summary["evicted_for_cap"]
            )
            if total_deleted > 0:
                print(
                    f"[Retention] Sweep removed {total_deleted} item(s) "
                    f"(freed {summary['freed_bytes'] / (1024 * 1024):.2f} MB)"
                )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"[Retention] Background sweep error: {e}")

        interval = load_retention_config().sweep_interval_seconds
        await asyncio.sleep(interval)


@app.on_event("startup")
async def startup():
    global MAIN_LOOP, _retention_task
    MAIN_LOOP = asyncio.get_running_loop()
    if _retention_task is None or _retention_task.done():
        _retention_task = asyncio.create_task(_retention_sweeper_loop())
    print("[Server] Ready — waiting for video source.")


@app.on_event("shutdown")
async def shutdown():
    global _retention_task
    if _retention_task is not None and not _retention_task.done():
        _retention_task.cancel()
        try:
            await _retention_task
        except asyncio.CancelledError:
            pass
    _retention_task = None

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


def _build_detector(*, use_demo: bool, recording_path: Optional[str], camera_id: str) -> Detector:
    runtime = load_runtime_config()
    print(f"[Server] Detector config: {runtime.summary_line()}")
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

def start_detector(source=None, use_demo: bool = False, filename: str = ""):
    global detector, detector_thread, current_source_label

    if detector:
        detector.stop()
    if detector_thread and detector_thread.is_alive():
        detector_thread.join(timeout=4)

    # Build recording path only when full-session recording is explicitly enabled
    retention_cfg = load_retention_config()
    rec_path = None
    if not use_demo and source is not None and retention_cfg.record_full_session:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = Path(filename).stem if filename else "recording"
        rec_path = str(RECORDINGS_DIR / f"{base}_{ts}.mp4")

    detector = _build_detector(
        use_demo=use_demo,
        recording_path=rec_path,
        camera_id=f"CAM-{int(time.time()) % 1000:03d}",
    )

    src = source if source is not None else 0
    detector_thread = threading.Thread(target=_run_detector, args=(src, use_demo), daemon=True)
    detector_thread.start()
    print(f"[Server] Detector started — demo={use_demo}  source={src}  rec={rec_path}")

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


@app.delete("/api/alerts/{alert_id}")
async def delete_alert(alert_id: str, user: dict = Depends(require_auth)):
    result = alert_manager.delete_alert(alert_id, alerts_dir=ALERTS_DIR)
    if not result["found"]:
        raise HTTPException(status_code=404, detail="Alert not found")
    if not result["deleted"]:
        raise HTTPException(
            status_code=502,
            detail="; ".join(result["errors"]) or "Failed to delete alert",
        )
    _schedule_broadcast({"type": "alert_deleted", "alert_id": alert_id})
    return JSONResponse({
        "deleted": True,
        "alert_id": alert_id,
        "deleted_local_file": result["deleted_local_file"],
        "deleted_cloud_video": result["deleted_cloud_video"],
        "deleted_cloud_row": result["deleted_cloud_row"],
    })


@app.get("/api/retention/status")
async def get_retention_status(user: dict = Depends(require_auth)):
    return JSONResponse(retention_manager.get_status())


@app.post("/api/retention/purge")
async def purge_expired_retention(user: dict = Depends(require_auth)):
    summary = await asyncio.to_thread(retention_manager.sweep)
    total_deleted = (
        summary["deleted_recordings"]
        + summary["deleted_uploads"]
        + summary["deleted_local_alerts"]
        + summary["deleted_cloud_alerts"]
        + summary["evicted_for_cap"]
    )
    if total_deleted > 0:
        _schedule_broadcast({"type": "retention_purged"})
    return JSONResponse(summary)

@app.get("/api/stats")
async def get_stats(user: dict = Depends(require_auth)):
    d = detector
    return JSONResponse({
        "fps":            d.fps_display if d else 0,
        "active_persons": d.active_persons if d else 0,
        "total_alerts":   alert_manager.total_count,
        "frame_count":    d.frame_count if d else 0,
        "source":         current_source_label,
        "running":        bool(d and d._running),
    })


@app.get("/api/detector/config")
async def get_detector_config(user: dict = Depends(require_auth)):
    d = detector
    config = d.runtime_config if d else load_runtime_config().as_dict()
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
    save_path: Optional[Path] = None
    try:
        # Sanitize filename
        raw_name = Path(file.filename or "upload.mp4").name
        safe_name = "".join(c for c in raw_name if c.isalnum() or c in "._- ")
        if not safe_name:
            safe_name = "upload.mp4"

        unique_name = f"{int(time.time())}_{uuid.uuid4().hex[:6]}_{safe_name}"
        save_path = (UPLOADS_DIR / unique_name).resolve()

        with _active_uploads_lock:
            _active_uploads.add(save_path)

        # Stream the upload instead of `await file.read()` which causes OOM on small instances
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        current_source_label = safe_name
        start_detector(source=str(save_path), use_demo=False, filename=safe_name)
        return {"status": "ok", "filename": safe_name}

    except Exception as e:
        if save_path is not None:
            try:
                save_path.unlink(missing_ok=True)
            except OSError:
                pass
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")
    finally:
        if save_path is not None:
            with _active_uploads_lock:
                _active_uploads.discard(save_path)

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
    now = time.time()
    ttl_seconds = load_retention_config().recordings_ttl_hours * 3600.0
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

        expires_at = stat.st_mtime + ttl_seconds
        remaining = expires_at - now
        recs.append({
            "filename":           f.name,
            "size_mb":            round(stat.st_size / 1_048_576, 1),
            "created":            datetime.fromtimestamp(stat.st_mtime).strftime("%b %d, %H:%M"),
            "duration_s":         duration,
            "expires_at":         expires_at,
            "expires_in_seconds": max(0, int(remaining)),
            "expires_in_label":   format_expiry_label(remaining),
        })
    return JSONResponse({"recordings": recs})


@app.delete("/api/recordings/{filename}")
async def delete_recording(filename: str, user: dict = Depends(require_auth)):
    path = resolve_safe_child(RECORDINGS_DIR, filename)
    if path is None:
        raise HTTPException(status_code=400, detail="Invalid filename")
    if path in _get_active_media_files():
        raise HTTPException(status_code=409, detail="Cannot delete an active recording")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Recording not found")
    try:
        path.unlink()
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete recording: {e}")
    return JSONResponse({"deleted": True, "filename": filename})


@app.get("/recordings/{filename}")
async def serve_recording(filename: str, user: dict = Depends(require_auth)):
    path = resolve_safe_child(RECORDINGS_DIR, filename)
    if path is None:
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not path.is_file():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(str(path), media_type="video/mp4", headers={
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, no-store",
    })

# ── Alert Video Clips ─────────────────────────────────────────────────────────
@app.get("/alerts/{filename}")
async def serve_alert_clip(filename: str, user: dict = Depends(require_auth)):
    path = resolve_safe_child(ALERTS_DIR, filename)
    if path is None:
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not path.is_file():
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(str(path), media_type="video/mp4", headers={
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, no-store",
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
    global current_source_label, detector
    current_source_label = "BROWSER_CAM"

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
