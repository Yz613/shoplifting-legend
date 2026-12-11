"""
FastAPI server — Multi-camera RTSP management, multiplexed WebSocket frame streaming,
WebSocket alerts/telemetry, REST API, video recording, and Google Auth.
"""

import asyncio
import json
import os
import shutil
import struct
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from authlib.integrations.starlette_client import OAuth
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from starlette.middleware.sessions import SessionMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

try:
    from .alert_manager import AlertManager
    from .camera_manager import (
        CameraLimitError,
        CameraManager,
        CameraNotFoundError,
        CameraValidationError,
    )
    from .runtime_config import load_runtime_config
except ImportError:
    from alert_manager import AlertManager
    from camera_manager import (
        CameraLimitError,
        CameraManager,
        CameraNotFoundError,
        CameraValidationError,
    )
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
    https_only=False,  # Render terminates HTTPS, but ProxyHeaders fixes the scheme
)

oauth = OAuth()
oauth.register(
    name="google",
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_id=os.environ.get("GOOGLE_CLIENT_ID"),
    client_secret=os.environ.get("GOOGLE_CLIENT_SECRET"),
    client_kwargs={"scope": "openid email profile"},
)

FRONTEND_DIR   = Path(__file__).parent.parent / "frontend"
UPLOADS_DIR    = Path(__file__).parent / "uploads"
RECORDINGS_DIR = Path(__file__).parent / "recordings"
ALERTS_DIR     = Path(__file__).parent / "alerts"
UPLOADS_DIR.mkdir(exist_ok=True)
RECORDINGS_DIR.mkdir(exist_ok=True)
ALERTS_DIR.mkdir(exist_ok=True)

alert_manager = AlertManager()
camera_manager = CameraManager(
    alert_manager=alert_manager,
    recordings_dir=RECORDINGS_DIR,
)

ws_clients: list[WebSocket] = []

# ── Auth Dependency ───────────────────────────────────────────────────────────
def get_user(request: Request):
    return request.session.get("user")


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
        user = token.get("userinfo")
        if user:
            request.session["user"] = dict(user)
        return RedirectResponse(url="/")
    except Exception as e:
        print("Auth error:", e)
        return HTMLResponse(f"<h3>Authentication Failed</h3><p>{str(e)}</p><br><a href='/login'>Try Again</a>")


@app.get("/logout")
async def logout(request: Request):
    request.session.pop("user", None)
    return RedirectResponse(url="/")


# ── WebSocket broadcast ───────────────────────────────────────────────────────
async def broadcast(msg: dict):
    dead = []
    for ws in list(ws_clients):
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
    auto_start = os.environ.get("AUTO_START_CAMERAS", "true").strip().lower() not in {"0", "false", "no"}
    if auto_start:
        await asyncio.to_thread(camera_manager.start_enabled_cameras)
    print(f"[Server] Ready — {len(camera_manager.list_cameras())} camera profile(s) loaded.")


@app.on_event("shutdown")
async def shutdown():
    await asyncio.to_thread(camera_manager.stop_all)


alert_manager.register_callback(
    lambda a: _schedule_broadcast(
        a if isinstance(a, dict) and a.get("type") == "alert_video_ready" else {"type": "alert", "data": a}
    )
)


def _schedule_broadcast(msg: dict):
    if MAIN_LOOP and not MAIN_LOOP.is_closed():
        try:
            asyncio.run_coroutine_threadsafe(broadcast(msg), MAIN_LOOP)
        except Exception:
            pass


def _broadcast_cameras_update():
    _schedule_broadcast({
        "type": "cameras_updated",
        "cameras": camera_manager.list_cameras(),
        "max_active_cameras": camera_manager.max_active_cameras,
    })


def _map_camera_error(exc: Exception) -> HTTPException:
    if isinstance(exc, CameraNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, CameraLimitError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, CameraValidationError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


# ── Waiting frame ─────────────────────────────────────────────────────────────
def _waiting_jpeg(text="No active camera feed", sub="Add an RTSP camera or start Demo") -> bytes:
    frame = np.zeros((480, 854, 3), dtype=np.uint8)
    frame[:] = (17, 19, 24)
    for x in range(0, 854, 60):
        cv2.line(frame, (x, 0), (x, 480), (27, 30, 42), 1)
    for y in range(0, 480, 60):
        cv2.line(frame, (0, y), (854, y), (27, 30, 42), 1)
    cx, cy = 427, 200
    cv2.circle(frame, (cx, cy), 54, (30, 40, 65), -1)
    cv2.circle(frame, (cx, cy), 54, (68, 88, 138), 2)
    ts = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.72, 2)[0]
    cv2.putText(frame, text, (cx - ts[0] // 2, cy + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (195, 205, 225), 2)
    if sub:
        ss = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)[0]
        cv2.putText(frame, sub, (cx - ss[0] // 2, cy + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (115, 125, 155), 1)
    cv2.putText(frame, "ShopliftGuard AI", (20, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (72, 80, 105), 1)
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return bytes(buf)


# ── Dashboard ─────────────────────────────────────────────────────────────────
@app.get("/health")
async def health_check():
    return JSONResponse({"status": "ok"})


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    user = get_user(request)
    if not user:
        return RedirectResponse(url="/login")

    p = FRONTEND_DIR / "index.html"
    if p.exists():
        email = str(user.get("email") or "").replace("'", "")
        html_content = p.read_text(encoding="utf-8").replace(
            "</head>",
            f"<script>window.USER_EMAIL = '{email}';</script></head>",
        )
        return HTMLResponse(html_content)
    return HTMLResponse("<h1>Not found</h1>", 404)


# ── MJPEG streams (per-camera + legacy primary) ───────────────────────────────
def _mjpeg_gen(camera_id: Optional[str] = None):
    boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    while True:
        target_id = camera_id or camera_manager.get_primary_camera_id()
        jpeg = camera_manager.get_frame_jpeg(target_id) if target_id else None
        if jpeg is None:
            label = f"Waiting for {target_id}..." if target_id else "Add a camera to begin"
            jpeg = _waiting_jpeg(label)
        yield boundary + jpeg + b"\r\n"
        time.sleep(1 / 20)


@app.get("/video_feed")
async def video_feed(request: Request):
    user = get_user(request)
    if not user:
        return RedirectResponse(url="/login")
    return StreamingResponse(
        _mjpeg_gen(None),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/video_feed/{camera_id}")
async def camera_video_feed(camera_id: str, request: Request):
    user = get_user(request)
    if not user:
        return RedirectResponse(url="/login")
    try:
        camera_manager.get_camera(camera_id)
    except CameraNotFoundError as exc:
        raise _map_camera_error(exc)
    return StreamingResponse(
        _mjpeg_gen(camera_id),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-cache"},
    )


# ── Camera Management REST API ────────────────────────────────────────────────
@app.get("/api/cameras")
async def list_cameras(user: dict = Depends(require_auth)):
    return JSONResponse({
        "cameras": camera_manager.list_cameras(),
        "max_active_cameras": camera_manager.max_active_cameras,
    })


@app.post("/api/cameras/test")
async def test_rtsp_url_endpoint(request: Request, user: dict = Depends(require_auth)):
    data = await request.json()
    url = str(data.get("url") or "")
    timeout_s = float(data.get("timeout_s") or 5.0)
    try:
        res = await asyncio.to_thread(camera_manager.test_url, url, timeout_s)
        return JSONResponse(res)
    except Exception as exc:
        raise _map_camera_error(exc)


@app.post("/api/cameras")
async def create_camera(request: Request, user: dict = Depends(require_auth)):
    data = await request.json()
    try:
        cam = await asyncio.to_thread(
            camera_manager.create_camera,
            name=str(data.get("name") or ""),
            source_type=str(data.get("source_type") or "rtsp"),
            url=str(data.get("url") or ""),
            camera_id=data.get("camera_id"),
            enabled=bool(data.get("enabled", True)),
            custom_zone=data.get("custom_zone"),
            auto_start=bool(data.get("auto_start", True)),
        )
        _broadcast_cameras_update()
        return JSONResponse({"status": "ok", "camera": cam}, status_code=201)
    except Exception as exc:
        raise _map_camera_error(exc)


@app.get("/api/cameras/{camera_id}")
async def get_camera(camera_id: str, user: dict = Depends(require_auth)):
    try:
        return JSONResponse({"camera": camera_manager.get_camera(camera_id)})
    except Exception as exc:
        raise _map_camera_error(exc)


@app.put("/api/cameras/{camera_id}")
@app.patch("/api/cameras/{camera_id}")
async def update_camera(camera_id: str, request: Request, user: dict = Depends(require_auth)):
    data = await request.json()
    kwargs = {}
    if "name" in data:
        kwargs["name"] = data["name"]
    if "url" in data:
        kwargs["url"] = data["url"]
    if "enabled" in data:
        kwargs["enabled"] = bool(data["enabled"])
    if "custom_zone" in data:
        kwargs["custom_zone"] = data["custom_zone"]
    try:
        cam = await asyncio.to_thread(camera_manager.update_camera, camera_id, **kwargs)
        _broadcast_cameras_update()
        return JSONResponse({"status": "ok", "camera": cam})
    except Exception as exc:
        raise _map_camera_error(exc)


@app.post("/api/cameras/{camera_id}/test")
async def test_saved_camera(camera_id: str, user: dict = Depends(require_auth)):
    try:
        res = await asyncio.to_thread(camera_manager.test_camera, camera_id, 5.0)
        return JSONResponse(res)
    except Exception as exc:
        raise _map_camera_error(exc)


@app.post("/api/cameras/{camera_id}/start")
async def start_camera(camera_id: str, user: dict = Depends(require_auth)):
    try:
        cam = await asyncio.to_thread(camera_manager.start_camera, camera_id)
        _broadcast_cameras_update()
        return JSONResponse({"status": "ok", "camera": cam})
    except Exception as exc:
        raise _map_camera_error(exc)


@app.post("/api/cameras/{camera_id}/stop")
async def stop_camera(camera_id: str, user: dict = Depends(require_auth)):
    try:
        cam = await asyncio.to_thread(camera_manager.stop_camera, camera_id)
        _broadcast_cameras_update()
        return JSONResponse({"status": "ok", "camera": cam})
    except Exception as exc:
        raise _map_camera_error(exc)


@app.delete("/api/cameras/{camera_id}")
async def delete_camera(camera_id: str, user: dict = Depends(require_auth)):
    try:
        await asyncio.to_thread(camera_manager.delete_camera, camera_id)
        _broadcast_cameras_update()
        return JSONResponse({"status": "ok", "deleted": camera_id})
    except Exception as exc:
        raise _map_camera_error(exc)


@app.post("/api/cameras/{camera_id}/zone")
async def save_camera_zone(camera_id: str, request: Request, user: dict = Depends(require_auth)):
    data = await request.json()
    zone = data.get("zone")
    try:
        cam = await asyncio.to_thread(camera_manager.set_camera_zone, camera_id, zone)
        _broadcast_cameras_update()
        return JSONResponse({"status": "ok", "camera_id": camera_id, "zone": cam["custom_zone"], "camera": cam})
    except Exception as exc:
        raise _map_camera_error(exc)


@app.delete("/api/cameras/{camera_id}/zone")
async def clear_camera_zone(camera_id: str, user: dict = Depends(require_auth)):
    try:
        cam = await asyncio.to_thread(camera_manager.clear_camera_zone, camera_id)
        _broadcast_cameras_update()
        return JSONResponse({"status": "ok", "camera_id": camera_id, "zone": None, "camera": cam})
    except Exception as exc:
        raise _map_camera_error(exc)


# ── Alerts + Stats ────────────────────────────────────────────────────────────
@app.get("/api/alerts")
async def get_alerts(limit: int = 100, user: dict = Depends(require_auth)):
    return JSONResponse({"alerts": alert_manager.get_recent(limit), "total": alert_manager.total_count})


@app.get("/api/alerts/history")
async def get_history(limit: int = 500, user: dict = Depends(require_auth)):
    return JSONResponse({"alerts": alert_manager.get_history(limit), "total": alert_manager.total_count})


@app.post("/api/alerts/clear")
async def clear_alerts(user: dict = Depends(require_auth)):
    count = alert_manager.archive_all()
    _schedule_broadcast({"type": "alerts_cleared"})
    return JSONResponse({"archived": count})


@app.post("/api/alerts/{alert_id}/archive")
async def archive_alert(alert_id: str, user: dict = Depends(require_auth)):
    success = alert_manager.archive_alert(alert_id)
    if success:
        _schedule_broadcast({"type": "alert_archived", "alert_id": alert_id})
    return JSONResponse({"archived": success})


@app.get("/api/stats")
async def get_stats(user: dict = Depends(require_auth)):
    return JSONResponse(camera_manager.get_stats())


@app.get("/api/detector/config")
async def get_detector_config(user: dict = Depends(require_auth)):
    return JSONResponse(load_runtime_config().as_dict())


# ── Legacy Source Switching (Managed Slots, non-destructive to RTSP) ──────────
@app.post("/api/source/webcam")
async def use_webcam(user: dict = Depends(require_auth)):
    try:
        cam = await asyncio.to_thread(camera_manager.start_webcam_camera)
        _broadcast_cameras_update()
        return JSONResponse({"status": "ok", "camera": cam})
    except Exception as exc:
        raise _map_camera_error(exc)


@app.post("/api/source/demo")
async def use_demo(user: dict = Depends(require_auth)):
    try:
        cam = await asyncio.to_thread(camera_manager.start_demo_camera)
        _broadcast_cameras_update()
        return JSONResponse({"status": "ok", "camera": cam})
    except Exception as exc:
        raise _map_camera_error(exc)


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...), user: dict = Depends(require_auth)):
    try:
        safe_name = "".join(c for c in (file.filename or "upload.mp4") if c.isalnum() or c in "._- ")
        if not safe_name:
            safe_name = "upload.mp4"
        save_path = UPLOADS_DIR / safe_name
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        cam = await asyncio.to_thread(camera_manager.start_upload_camera, str(save_path), safe_name)
        _broadcast_cameras_update()
        return JSONResponse({"status": "ok", "filename": safe_name, "camera": cam})
    except CameraLimitError as exc:
        raise _map_camera_error(exc)
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


# ── Legacy Custom Zones (delegates to camera_id or primary camera) ────────────
@app.post("/api/zones")
async def save_custom_zone(request: Request, user: dict = Depends(require_auth)):
    data = await request.json()
    new_zone = data.get("zone")
    camera_id = data.get("camera_id") or camera_manager.get_primary_camera_id()
    if not camera_id:
        raise HTTPException(status_code=400, detail="No active camera selected for custom zone.")
    try:
        cam = await asyncio.to_thread(camera_manager.set_camera_zone, camera_id, new_zone)
        _broadcast_cameras_update()
        return JSONResponse({"status": "ok", "camera_id": camera_id, "zone": cam["custom_zone"]})
    except Exception as exc:
        raise _map_camera_error(exc)


@app.delete("/api/zones")
async def clear_custom_zone(camera_id: Optional[str] = None, user: dict = Depends(require_auth)):
    target = camera_id or camera_manager.get_primary_camera_id()
    if not target:
        return JSONResponse({"status": "ok"})
    try:
        await asyncio.to_thread(camera_manager.clear_camera_zone, target)
        _broadcast_cameras_update()
        return JSONResponse({"status": "ok", "camera_id": target})
    except Exception as exc:
        raise _map_camera_error(exc)


# ── Recordings ────────────────────────────────────────────────────────────────
@app.get("/api/recordings")
async def list_recordings(user: dict = Depends(require_auth)):
    recs = []
    for f in sorted(RECORDINGS_DIR.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True):
        stat = f.stat()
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


# ── Telemetry & Alerts WebSocket ──────────────────────────────────────────────
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    user = ws.session.get("user")
    if not user:
        await ws.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await ws.accept()
    ws_clients.append(ws)
    await ws.send_json({"type": "connected", "stats": camera_manager.get_stats()})
    try:
        while True:
            await asyncio.sleep(1.5)
            payload = camera_manager.get_stats()
            payload["type"] = "stats"
            await ws.send_json(payload)
    except WebSocketDisconnect:
        pass
    finally:
        if ws in ws_clients:
            ws_clients.remove(ws)


# ── Multiplexed Multi-Camera Frame Stream WebSocket ───────────────────────────
@app.websocket("/ws/frames")
async def ws_frames(ws: WebSocket):
    """
    Single WebSocket delivering annotated JPEG frames for all subscribed cameras.
    Avoids HTTP/1.1 6-connection-per-origin exhaustion for 2x2 and 3x3 grids.

    Binary packet format:
      [2-byte unsigned big-endian header_len][UTF-8 JSON header][JPEG bytes]
    """
    user = ws.session.get("user")
    if not user:
        await ws.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await ws.accept()
    subscribed: Optional[set[str]] = None
    target_fps = 12.0
    last_sent_seq: dict[str, int] = {}

    async def _recv_controls():
        nonlocal subscribed, target_fps
        try:
            while True:
                msg = await ws.receive_json()
                if isinstance(msg, dict):
                    if "subscribe" in msg:
                        sub = msg["subscribe"]
                        subscribed = set(sub) if isinstance(sub, list) and len(sub) > 0 else None
                    if "fps" in msg:
                        try:
                            target_fps = max(1.0, min(25.0, float(msg["fps"])))
                        except (TypeError, ValueError):
                            pass
        except Exception:
            pass

    recv_task = asyncio.create_task(_recv_controls())
    try:
        while True:
            t0 = time.monotonic()
            cameras = camera_manager.list_cameras()
            for cam in cameras:
                cid = cam["camera_id"]
                if subscribed is not None and cid not in subscribed:
                    continue
                if not cam["running"]:
                    continue
                seq = int(cam["frame_count"])
                if seq > 0 and last_sent_seq.get(cid) == seq:
                    continue
                jpeg = camera_manager.get_frame_jpeg(cid)
                if not jpeg:
                    continue
                last_sent_seq[cid] = seq
                header = json.dumps({
                    "camera_id": cid,
                    "status": cam["status"],
                    "fps": cam["fps"],
                    "seq": seq,
                }).encode("utf-8")
                packet = struct.pack("!H", len(header)) + header + jpeg
                await ws.send_bytes(packet)

            elapsed = time.monotonic() - t0
            sleep_for = max(0.02, (1.0 / target_fps) - elapsed)
            await asyncio.sleep(sleep_for)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        print(f"[ws/frames] closed: {exc}")
    finally:
        recv_task.cancel()


# ── Browser webcam stream endpoint (managed slot) ─────────────────────────────
@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket):
    """
    Browser sends raw JPEG frames as binary messages.
    Server attaches a managed BROWSER-CAM slot (without stopping RTSP cameras),
    processes each frame through its Detector, and sends back an annotated JPEG.
    """
    user = ws.session.get("user")
    if not user:
        await ws.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await ws.accept()
    camera_id = ws.query_params.get("camera_id") or "BROWSER-CAM"
    try:
        slot = await asyncio.to_thread(camera_manager.attach_browser_camera, camera_id)
        _broadcast_cameras_update()
    except CameraLimitError as exc:
        await ws.close(code=status.WS_1013_TRY_AGAIN_LATER, reason=str(exc))
        return

    try:
        while True:
            raw = await ws.receive_bytes()
            arr = np.frombuffer(raw, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None or slot.detector is None:
                continue

            annotated = slot.detector.process_single_frame(frame)
            _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
            await ws.send_bytes(buf.tobytes())
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[ws/stream] error: {e}")
    finally:
        await asyncio.to_thread(camera_manager.detach_browser_camera, camera_id)
        _broadcast_cameras_update()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False, log_level="info")
