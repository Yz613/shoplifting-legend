"""
FastAPI server — MJPEG stream, WebSocket alerts, REST API, video recording, and Google Auth.
"""

import asyncio
import json
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Request, Depends, HTTPException, status
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse, FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware
from authlib.integrations.starlette_client import OAuth
from dotenv import load_dotenv

try:
    from .alert_manager import AlertManager
    from .audit_logger import MediaAuditLogger, ALLOWED_EXPORT_REASONS
    from .detector import Detector
    from .egress_policy import load_egress_policy, build_csp_header
    from .runtime_config import load_runtime_config
except ImportError:
    from alert_manager import AlertManager
    from audit_logger import MediaAuditLogger, ALLOWED_EXPORT_REASONS
    from detector import Detector
    from egress_policy import load_egress_policy, build_csp_header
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
audit_logger = MediaAuditLogger()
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

# ── Auth Dependency ───────────────────────────────────────────────────────────
def get_user(request: Request):
    user = request.session.get('user')
    return user

def require_auth(request: Request):
    user = get_user(request)
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Not authenticated")
    return user


def _get_client_ip(conn) -> str:
    forwarded = conn.headers.get("x-forwarded-for") if hasattr(conn, "headers") else None
    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip
    client = getattr(conn, "client", None)
    return client.host if client and getattr(client, "host", None) else "unknown"


def _get_operator_email(user: dict) -> str:
    return str(user.get("email") or user.get("sub") or "unknown")


def _safe_media_path(base_dir: Path, filename: str) -> Path:
    if not filename or Path(filename).name != filename or filename.startswith("."):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid media filename")
    resolved_base = base_dir.resolve()
    candidate = (base_dir / filename).resolve()
    try:
        candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid media path") from exc
    return candidate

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

    # Build recording path for real video sources
    rec_path = None
    if not use_demo and source is not None:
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
        policy = load_egress_policy()
        csp_value = build_csp_header(policy)
        html_content = p.read_text()
        html_content = re.sub(
            r'(<meta\s+http-equiv="Content-Security-Policy"\s+content=")[^"]*(")',
            lambda m: f"{m.group(1)}{csp_value}{m.group(2)}",
            html_content,
            count=1,
            flags=re.IGNORECASE | re.DOTALL,
        )
        bootstrap_script = (
            "<script>"
            f"window.USER_EMAIL = {json.dumps(_get_operator_email(user))};"
            f"window.EGRESS_POLICY = {json.dumps(policy.as_dict())};"
            "</script>"
        )
        html_content = html_content.replace("</head>", f"{bootstrap_script}</head>")
        return HTMLResponse(html_content, headers={"Content-Security-Policy": csp_value})
    return HTMLResponse("<h1>Not found</h1>", 404)

# ── Egress Allowlist API ──────────────────────────────────────────────────────
@app.get("/api/egress/config")
async def get_egress_config(user: dict = Depends(require_auth)):
    return JSONResponse(load_egress_policy().as_dict(), headers={"Cache-Control": "private, no-store"})

@app.post("/api/egress/validate")
async def validate_egress_url(request: Request, user: dict = Depends(require_auth)):
    payload = await request.json()
    raw_url = str(payload.get("url") or "")
    policy = load_egress_policy()
    result = policy.validate_url(raw_url, same_origin_host=request.headers.get("host"))
    status_code = status.HTTP_200_OK if result.get("allowed") else status.HTTP_403_FORBIDDEN
    return JSONResponse(result, status_code=status_code, headers={"Cache-Control": "private, no-store"})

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
    audit_logger.log_event(
        operator_email=_get_operator_email(user),
        action="live_stream_view",
        resource_path="/video_feed",
        client_ip=_get_client_ip(request),
    )
    return StreamingResponse(
        _mjpeg_gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "private, no-store"},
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
async def serve_recording(filename: str, request: Request, user: dict = Depends(require_auth)):
    if request.query_params.get("download"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Direct downloads are disabled. Use the Audited Clip Export workflow.",
        )
    path = _safe_media_path(RECORDINGS_DIR, filename)
    if not path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    audit_logger.log_event(
        operator_email=_get_operator_email(user),
        action="recording_view",
        resource_path=f"/recordings/{filename}",
        client_ip=_get_client_ip(request),
    )
    return FileResponse(str(path), media_type="video/mp4", headers={
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, no-store",
    })

# ── Alert Video Clips ─────────────────────────────────────────────────────────
@app.get("/alerts/{filename}")
async def serve_alert_clip(filename: str, request: Request, user: dict = Depends(require_auth)):
    if request.query_params.get("download"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Direct downloads are disabled. Use the Audited Clip Export workflow.",
        )
    path = _safe_media_path(ALERTS_DIR, filename)
    if not path.exists():
        return JSONResponse({"error": "not found"}, status_code=404)
    audit_logger.log_event(
        operator_email=_get_operator_email(user),
        action="alert_clip_view",
        resource_path=f"/alerts/{filename}",
        client_ip=_get_client_ip(request),
    )
    return FileResponse(str(path), media_type="video/mp4", headers={
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, no-store",
    })


# ── Audited Clip Export (Fail-Closed) ─────────────────────────────────────────
@app.post("/api/media/export")
async def export_media_clip(request: Request, user: dict = Depends(require_auth)):
    """Require structured export justification and write an audit record before returning the clip.

    Fails closed: if audit logging raises an error, the file is NOT returned.
    """
    payload = await request.json()
    resource_path = str(payload.get("resource_path") or "").strip()
    reason = str(payload.get("reason") or "").strip()
    case_reference = str(payload.get("case_reference") or "").strip() or None
    policy_confirmed = bool(payload.get("policy_confirmed"))

    if not reason:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Export reason is required.")
    if not policy_confirmed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Policy compliance confirmation is required before exporting shopper video.",
        )

    if resource_path.startswith("/recordings/"):
        filename = resource_path[len("/recordings/"):]
        path = _safe_media_path(RECORDINGS_DIR, filename)
        action = "recording_download"
    elif resource_path.startswith("/alerts/"):
        filename = resource_path[len("/alerts/"):]
        path = _safe_media_path(ALERTS_DIR, filename)
        action = "alert_clip_download"
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported media resource path. Expected /recordings/<file> or /alerts/<file>.",
        )

    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Clip not found.")

    # Fail closed on audit write failure so unlogged exports cannot proceed.
    try:
        audit_logger.log_event(
            operator_email=_get_operator_email(user),
            action=action,
            resource_path=resource_path,
            client_ip=_get_client_ip(request),
            reason=reason,
            case_reference=case_reference,
            policy_confirmed=True,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Audit logging failed; clip export blocked to preserve compliance trail.",
        ) from exc

    return FileResponse(
        str(path),
        media_type="video/mp4",
        filename=filename,
        headers={
            "Cache-Control": "private, no-store",
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


# ── Audit Log Read-Only API ───────────────────────────────────────────────────
@app.get("/api/audit-logs")
async def list_audit_logs(
    operator: Optional[str] = None,
    action: Optional[str] = None,
    limit: int = 200,
    user: dict = Depends(require_auth),
):
    logs = audit_logger.query_logs(operator=operator, action=action, limit=limit)
    return JSONResponse(
        {
            "logs": logs,
            "total": len(logs),
            "export_reasons": list(ALLOWED_EXPORT_REASONS),
        },
        headers={"Cache-Control": "private, no-store"},
    )


@app.get("/api/audit-logs/export.csv")
async def export_audit_logs_csv(
    operator: Optional[str] = None,
    action: Optional[str] = None,
    limit: int = 1000,
    user: dict = Depends(require_auth),
):
    csv_body = audit_logger.export_csv(operator=operator, action=action, limit=limit)
    return Response(
        content=csv_body,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="media_audit_log.csv"',
            "Cache-Control": "private, no-store",
        },
    )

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
    audit_logger.log_event(
        operator_email=_get_operator_email(user),
        action="webcam_stream",
        resource_path="/ws/stream",
        client_ip=_get_client_ip(ws),
    )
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
