"""
FastAPI server — MJPEG stream, WebSocket alerts, REST API, video recording,
store-scoped RBAC, OAuth allowlists, and guarded Demo Auth Mode.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Mapping, Optional

import cv2
import numpy as np
from authlib.integrations.starlette_client import OAuth
from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from starlette.middleware.sessions import SessionMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

try:
    from .alert_manager import AlertManager
    from .detector import Detector
    from .runtime_config import load_runtime_config
    from .security import (
        SecurityConfig,
        authorize_oauth_user,
        build_demo_user,
        has_role,
        load_security_config,
        resolve_store_media_path,
        sanitize_upload_filename,
        validate_role,
        validate_store_id,
    )
except ImportError:
    from alert_manager import AlertManager
    from detector import Detector
    from runtime_config import load_runtime_config
    from security import (
        SecurityConfig,
        authorize_oauth_user,
        build_demo_user,
        has_role,
        load_security_config,
        resolve_store_media_path,
        sanitize_upload_filename,
        validate_role,
        validate_store_id,
    )

load_dotenv()

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
DEFAULT_UPLOADS_DIR = Path(__file__).parent / "uploads"
DEFAULT_RECORDINGS_DIR = Path(__file__).parent / "recordings"
DEFAULT_ALERTS_DIR = Path(__file__).parent / "alerts"


# ── Waiting frame ─────────────────────────────────────────────────────────────
def _waiting_jpeg(text: str = "Upload a video to begin", sub: str = "") -> bytes:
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
    cv2.putText(frame, text, (cx - ts[0] // 2, cy + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (175, 185, 215), 2)
    if sub:
        ss = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
        cv2.putText(frame, sub, (cx - ss[0] // 2, cy + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (85, 95, 125), 1)
    cv2.putText(frame, "ShopliftGuard AI", (20, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (52, 60, 85), 1)
    _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return bytes(buf)


# ── Store-scoped runtime registry ─────────────────────────────────────────────
@dataclass
class StoreRuntime:
    store_id: str
    alert_manager: AlertManager
    uploads_dir: Path
    recordings_dir: Path
    alerts_dir: Path
    detector: Optional[Detector] = None
    detector_thread: Optional[threading.Thread] = None
    current_source_label: str = "WAITING"
    current_custom_zone: Optional[list] = None
    ws_clients: list[WebSocket] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


class StoreRuntimeRegistry:
    def __init__(
        self,
        *,
        uploads_root: Path,
        recordings_root: Path,
        alerts_root: Path,
        schedule_broadcast_fn,
    ):
        self._uploads_root = Path(uploads_root)
        self._recordings_root = Path(recordings_root)
        self._alerts_root = Path(alerts_root)
        self._uploads_root.mkdir(parents=True, exist_ok=True)
        self._recordings_root.mkdir(parents=True, exist_ok=True)
        self._alerts_root.mkdir(parents=True, exist_ok=True)
        self._schedule_broadcast_fn = schedule_broadcast_fn
        self._stores: dict[str, StoreRuntime] = {}
        self._lock = threading.Lock()

    def get_or_create(self, store_id: str) -> StoreRuntime:
        clean_id = validate_store_id(store_id)
        with self._lock:
            existing = self._stores.get(clean_id)
            if existing is not None:
                return existing

            uploads_dir = self._uploads_root / clean_id
            recordings_dir = self._recordings_root / clean_id
            alerts_dir = self._alerts_root / clean_id
            uploads_dir.mkdir(parents=True, exist_ok=True)
            recordings_dir.mkdir(parents=True, exist_ok=True)
            alerts_dir.mkdir(parents=True, exist_ok=True)

            alert_manager = AlertManager(store_id=clean_id, alerts_dir=alerts_dir)

            def _on_alert_event(payload: dict, _sid: str = clean_id):
                if isinstance(payload, dict) and payload.get("type") == "alert_video_ready":
                    self._schedule_broadcast_fn(_sid, payload)
                else:
                    self._schedule_broadcast_fn(_sid, {"type": "alert", "data": payload})

            alert_manager.register_callback(_on_alert_event)

            runtime = StoreRuntime(
                store_id=clean_id,
                alert_manager=alert_manager,
                uploads_dir=uploads_dir,
                recordings_dir=recordings_dir,
                alerts_dir=alerts_dir,
            )
            self._stores[clean_id] = runtime
            return runtime

    def get(self, store_id: str) -> Optional[StoreRuntime]:
        with self._lock:
            return self._stores.get(store_id)

    def stop_all(self):
        with self._lock:
            runtimes = list(self._stores.values())
        for runtime in runtimes:
            if runtime.detector:
                runtime.detector.stop()
            if runtime.detector_thread and runtime.detector_thread.is_alive():
                runtime.detector_thread.join(timeout=2)


def _validate_session_user(raw_user: object) -> Optional[dict[str, str]]:
    if not isinstance(raw_user, dict):
        return None
    try:
        store_id = validate_store_id(str(raw_user.get("store_id", "")))
        role = validate_role(str(raw_user.get("role", "")))
    except ValueError:
        return None
    email = str(raw_user.get("email") or "").strip().lower()
    if not email:
        return None
    return {
        "email": email,
        "name": str(raw_user.get("name") or ""),
        "picture": str(raw_user.get("picture") or ""),
        "store_id": store_id,
        "role": role,
        "auth_mode": str(raw_user.get("auth_mode") or "oauth"),
    }


def create_app(
    env: Optional[Mapping[str, str]] = None,
    *,
    uploads_dir: Optional[Path] = None,
    recordings_dir: Optional[Path] = None,
    alerts_dir: Optional[Path] = None,
) -> FastAPI:
    security_config: SecurityConfig = load_security_config(env)

    application = FastAPI(title="ShopliftGuard API")
    application.state.security_config = security_config
    application.state.main_loop = None

    # Trust X-Forwarded-Proto from Render / reverse proxies
    application.add_middleware(ProxyHeadersMiddleware, trusted_hosts="*")

    # Hardened session middleware (lax preserves OAuth redirects and mobile WebView cookies)
    application.add_middleware(
        SessionMiddleware,
        secret_key=security_config.secret_key,
        same_site="lax",
        https_only=security_config.session_https_only,
    )

    oauth = OAuth()
    if not security_config.demo_mode:
        oauth.register(
            name="google",
            server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
            client_id=security_config.google_client_id,
            client_secret=security_config.google_client_secret,
            client_kwargs={"scope": "openid email profile"},
        )
    application.state.oauth = oauth

    async def broadcast_to_store(store_id: str, msg: dict):
        runtime = registry.get(store_id)
        if runtime is None:
            return
        dead = []
        for ws in list(runtime.ws_clients):
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for d in dead:
            if d in runtime.ws_clients:
                runtime.ws_clients.remove(d)

    def _schedule_broadcast(store_id: str, msg: dict):
        loop = application.state.main_loop
        if loop and not loop.is_closed():
            try:
                asyncio.run_coroutine_threadsafe(broadcast_to_store(store_id, msg), loop)
            except Exception:
                pass

    registry = StoreRuntimeRegistry(
        uploads_root=uploads_dir or DEFAULT_UPLOADS_DIR,
        recordings_root=recordings_dir or DEFAULT_RECORDINGS_DIR,
        alerts_root=alerts_dir or DEFAULT_ALERTS_DIR,
        schedule_broadcast_fn=_schedule_broadcast,
    )
    application.state.store_registry = registry

    # ── Detector lifecycle (store-scoped) ─────────────────────────────────────
    def _run_detector(runtime: StoreRuntime, detector_inst: Detector, source):
        try:
            for _ in detector_inst.process_source(source):
                if not detector_inst._running:
                    break
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[Detector thread:{runtime.store_id}] {e}")

    def _build_detector(
        runtime: StoreRuntime,
        *,
        use_demo: bool,
        recording_path: Optional[str],
        camera_id: str,
    ) -> Detector:
        rt_cfg = load_runtime_config()
        print(f"[Server:{runtime.store_id}] Detector config: {rt_cfg.summary_line()}")
        return Detector(
            alert_manager=runtime.alert_manager,
            camera_id=camera_id,
            model_size=rt_cfg.requested_model,
            confidence=rt_cfg.confidence,
            use_demo_mode=use_demo,
            recording_path=recording_path,
            custom_zone=runtime.current_custom_zone,
            detector_weights=rt_cfg.detector_weights,
            pose_weights=rt_cfg.pose_weights,
            tracker_config=rt_cfg.tracker_config,
            detector_imgsz=rt_cfg.detector_imgsz,
            pose_imgsz=rt_cfg.pose_imgsz,
            benchmark_mode=rt_cfg.benchmark_mode,
            scoring_mode=rt_cfg.scoring_mode,
            kinematic_threshold=rt_cfg.kinematic_threshold,
            kinematic_score_every_frames=rt_cfg.kinematic_score_every_frames,
        )

    def start_detector(
        runtime: StoreRuntime,
        source=None,
        use_demo: bool = False,
        filename: str = "",
    ):
        with runtime.lock:
            if runtime.detector:
                runtime.detector.stop()
            if runtime.detector_thread and runtime.detector_thread.is_alive():
                runtime.detector_thread.join(timeout=4)

            rec_path = None
            if not use_demo and source is not None:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                base = Path(filename).stem if filename else "recording"
                rec_path = str(runtime.recordings_dir / f"{base}_{ts}.mp4")

            detector_inst = _build_detector(
                runtime,
                use_demo=use_demo,
                recording_path=rec_path,
                camera_id=f"CAM-{int(time.time()) % 1000:03d}",
            )
            runtime.detector = detector_inst

            src = source if source is not None else 0
            thread = threading.Thread(
                target=_run_detector,
                args=(runtime, detector_inst, src),
                daemon=True,
            )
            runtime.detector_thread = thread
            thread.start()
            print(
                f"[Server:{runtime.store_id}] Detector started — "
                f"demo={use_demo}  source={src}  rec={rec_path}"
            )

    # ── Auth & RBAC Dependencies ──────────────────────────────────────────────
    def get_user(request: Request) -> Optional[dict[str, str]]:
        session_user = _validate_session_user(request.session.get("user"))
        if session_user is not None:
            return session_user
        if security_config.demo_mode:
            demo_user = build_demo_user()
            request.session["user"] = demo_user
            return demo_user
        return None

    def require_role(min_role: str):
        def _dependency(request: Request) -> dict[str, str]:
            raw = request.session.get("user")
            if raw is None:
                if security_config.demo_mode:
                    user = build_demo_user()
                    request.session["user"] = user
                else:
                    raise HTTPException(
                        status_code=status.HTTP_401_UNAUTHORIZED,
                        detail="Not authenticated",
                    )
            else:
                user = _validate_session_user(raw)
                if user is None:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail="Invalid session store or role",
                    )

            if not has_role(user["role"], min_role):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Requires '{min_role}' role or higher",
                )
            return user

        return _dependency

    def _authenticate_ws(ws: WebSocket, min_role: str) -> Optional[dict[str, str]]:
        raw = ws.session.get("user")
        if raw is None:
            if security_config.demo_mode:
                user = build_demo_user()
            else:
                return None
        else:
            user = _validate_session_user(raw)
            if user is None:
                return None

        if not has_role(user["role"], min_role):
            return None
        return user

    # ── Lifecycle events ──────────────────────────────────────────────────────
    @application.on_event("startup")
    async def startup():
        application.state.main_loop = asyncio.get_running_loop()
        mode_label = "DEMO MODE (demo-store)" if security_config.demo_mode else f"OAUTH ({security_config.env})"
        print(f"[Server] Ready ({mode_label}) — waiting for video source.")

    @application.on_event("shutdown")
    async def shutdown():
        registry.stop_all()

    # ── Auth Endpoints ────────────────────────────────────────────────────────
    @application.get("/login")
    async def login(request: Request):
        if security_config.demo_mode:
            request.session["user"] = build_demo_user()
            return RedirectResponse(url="/")
        scheme = request.headers.get("x-forwarded-proto", "http")
        host = request.headers.get("host", "localhost:8000")
        redirect_uri = f"{scheme}://{host}/auth"
        return await oauth.google.authorize_redirect(request, redirect_uri)

    @application.get("/auth")
    async def auth(request: Request):
        if security_config.demo_mode:
            request.session["user"] = build_demo_user()
            return RedirectResponse(url="/")

        try:
            token = await oauth.google.authorize_access_token(request)
            userinfo = token.get("userinfo")
        except Exception as e:
            print("Auth error:", e)
            if request.session:
                request.session.clear()
            return HTMLResponse(
                f"<h3>Authentication Failed</h3><p>{str(e)}</p><br><a href='/login'>Try Again</a>",
                status_code=status.HTTP_401_UNAUTHORIZED,
            )

        authorized_user = authorize_oauth_user(userinfo, security_config)
        if authorized_user is None:
            if request.session:
                request.session.clear()
            return HTMLResponse(
                "<h3>Access Denied</h3>"
                "<p>Your Google account is not authorized for any store.</p>"
                "<br><a href='/login'>Try Another Account</a>",
                status_code=status.HTTP_403_FORBIDDEN,
            )

        request.session["user"] = authorized_user
        return RedirectResponse(url="/")

    @application.get("/logout")
    async def logout(request: Request):
        request.session.clear()
        return RedirectResponse(url="/")

    # ── Dashboard & Health ────────────────────────────────────────────────────
    @application.get("/health")
    async def health_check():
        return JSONResponse({"status": "ok"})

    @application.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        user = get_user(request)
        if not user:
            return RedirectResponse(url="/login")

        p = FRONTEND_DIR / "index.html"
        if p.exists():
            injected = (
                "<script>"
                f"window.USER_EMAIL = {json.dumps(user['email'])};"
                f"window.USER_STORE_ID = {json.dumps(user['store_id'])};"
                f"window.USER_ROLE = {json.dumps(user['role'])};"
                "</script></head>"
            )
            html_content = p.read_text().replace("</head>", injected)
            return HTMLResponse(html_content)
        return HTMLResponse("<h1>Not found</h1>", 404)

    # ── MJPEG stream ──────────────────────────────────────────────────────────
    def _mjpeg_gen(runtime: StoreRuntime):
        boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
        while True:
            d = runtime.detector
            if d is None or not d._running:
                jpeg = _waiting_jpeg("Upload a video to begin", "Use 'Upload' or 'Demo' above")
            else:
                jpeg = d.get_annotated_frame_jpeg() or _waiting_jpeg("Initializing…")
            yield boundary + jpeg + b"\r\n"
            time.sleep(1 / 25)

    @application.get("/video_feed")
    async def video_feed(user: dict = Depends(require_role("viewer"))):
        runtime = registry.get_or_create(user["store_id"])
        return StreamingResponse(
            _mjpeg_gen(runtime),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache"},
        )

    # ── Alerts + Stats ────────────────────────────────────────────────────────
    @application.get("/api/alerts")
    async def get_alerts(limit: int = 100, user: dict = Depends(require_role("viewer"))):
        runtime = registry.get_or_create(user["store_id"])
        return JSONResponse({
            "alerts": runtime.alert_manager.get_recent(limit),
            "total": runtime.alert_manager.total_count,
        })

    @application.get("/api/alerts/history")
    async def get_history(limit: int = 500, user: dict = Depends(require_role("viewer"))):
        runtime = registry.get_or_create(user["store_id"])
        return JSONResponse({
            "alerts": runtime.alert_manager.get_history(limit),
            "total": runtime.alert_manager.total_count,
        })

    @application.post("/api/alerts/clear")
    async def clear_alerts(user: dict = Depends(require_role("admin"))):
        runtime = registry.get_or_create(user["store_id"])
        count = runtime.alert_manager.archive_all()
        await broadcast_to_store(runtime.store_id, {"type": "alerts_cleared"})
        return JSONResponse({"archived": count})

    @application.post("/api/alerts/{alert_id}/archive")
    async def archive_alert(alert_id: str, user: dict = Depends(require_role("operator"))):
        runtime = registry.get_or_create(user["store_id"])
        success = runtime.alert_manager.archive_alert(alert_id)
        if success:
            await broadcast_to_store(runtime.store_id, {"type": "alerts_cleared"})
        return JSONResponse({"archived": success})

    @application.get("/api/stats")
    async def get_stats(user: dict = Depends(require_role("viewer"))):
        runtime = registry.get_or_create(user["store_id"])
        d = runtime.detector
        return JSONResponse({
            "fps": d.fps_display if d else 0,
            "active_persons": d.active_persons if d else 0,
            "total_alerts": runtime.alert_manager.total_count,
            "frame_count": d.frame_count if d else 0,
            "source": runtime.current_source_label,
            "running": bool(d and d._running),
            "store_id": runtime.store_id,
        })

    @application.get("/api/detector/config")
    async def get_detector_config(user: dict = Depends(require_role("viewer"))):
        runtime = registry.get_or_create(user["store_id"])
        d = runtime.detector
        config = d.runtime_config if d else load_runtime_config().as_dict()
        return JSONResponse(config)

    # ── Source switching ──────────────────────────────────────────────────────
    @application.post("/api/source/webcam")
    async def use_webcam(user: dict = Depends(require_role("operator"))):
        runtime = registry.get_or_create(user["store_id"])
        runtime.current_source_label = "WEBCAM"
        start_detector(runtime, source=0, use_demo=False, filename="webcam")
        return {"status": "ok"}

    @application.post("/api/source/demo")
    async def use_demo(user: dict = Depends(require_role("operator"))):
        runtime = registry.get_or_create(user["store_id"])
        runtime.current_source_label = "DEMO"
        start_detector(runtime, use_demo=True)
        return {"status": "ok"}

    @application.post("/api/upload")
    async def upload_video(
        file: UploadFile = File(...),
        user: dict = Depends(require_role("operator")),
    ):
        runtime = registry.get_or_create(user["store_id"])
        try:
            safe_name = sanitize_upload_filename(file.filename)
            save_path = resolve_store_media_path(runtime.uploads_dir, safe_name)

            # Stream the upload instead of `await file.read()` which causes OOM on small instances
            with open(save_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            runtime.current_source_label = safe_name
            start_detector(runtime, source=str(save_path), use_demo=False, filename=safe_name)
            return {"status": "ok", "filename": safe_name}

        except ValueError as e:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

    # ── Custom Zones ──────────────────────────────────────────────────────────
    @application.post("/api/zones")
    async def save_custom_zone(request: Request, user: dict = Depends(require_role("operator"))):
        runtime = registry.get_or_create(user["store_id"])
        data = await request.json()
        new_zone = data.get("zone")
        if new_zone and isinstance(new_zone, list):
            runtime.current_custom_zone = new_zone
            if runtime.detector:
                runtime.detector.set_custom_zone(new_zone)
        return {"status": "ok", "zone": runtime.current_custom_zone}

    @application.delete("/api/zones")
    async def clear_custom_zone(user: dict = Depends(require_role("operator"))):
        runtime = registry.get_or_create(user["store_id"])
        runtime.current_custom_zone = None
        if runtime.detector:
            runtime.detector.set_custom_zone(None)
        return {"status": "ok"}

    # ── Recordings ────────────────────────────────────────────────────────────
    @application.get("/api/recordings")
    async def list_recordings(user: dict = Depends(require_role("viewer"))):
        runtime = registry.get_or_create(user["store_id"])
        recs = []
        for f in sorted(
            runtime.recordings_dir.glob("*.mp4"),
            key=lambda x: x.stat().st_mtime,
            reverse=True,
        ):
            if f.is_symlink() or not f.is_file():
                continue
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
                "filename": f.name,
                "size_mb": round(stat.st_size / 1_048_576, 1),
                "created": datetime.fromtimestamp(stat.st_mtime).strftime("%b %d, %H:%M"),
                "duration_s": duration,
            })
        return JSONResponse({"recordings": recs})

    @application.get("/recordings/{filename:path}")
    async def serve_recording(filename: str, user: dict = Depends(require_role("viewer"))):
        runtime = registry.get_or_create(user["store_id"])
        try:
            path = resolve_store_media_path(runtime.recordings_dir, filename)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=status.HTTP_400_BAD_REQUEST)

        if not path.is_file():
            return JSONResponse({"error": "not found"}, status_code=status.HTTP_404_NOT_FOUND)
        return FileResponse(
            str(path),
            media_type="video/mp4",
            headers={
                "Accept-Ranges": "bytes",
                "Cache-Control": "no-cache",
            },
        )

    # ── Alert Video Clips ─────────────────────────────────────────────────────
    @application.get("/alerts/{filename:path}")
    async def serve_alert_clip(filename: str, user: dict = Depends(require_role("viewer"))):
        runtime = registry.get_or_create(user["store_id"])
        try:
            path = resolve_store_media_path(runtime.alerts_dir, filename)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=status.HTTP_400_BAD_REQUEST)

        if not path.is_file():
            return JSONResponse({"error": "not found"}, status_code=status.HTTP_404_NOT_FOUND)
        return FileResponse(
            str(path),
            media_type="video/mp4",
            headers={
                "Accept-Ranges": "bytes",
                "Cache-Control": "public, max-age=31536000",
            },
        )

    # ── WebSocket (store-scoped alerts & stats) ───────────────────────────────
    @application.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        user = _authenticate_ws(ws, "viewer")
        if not user:
            await ws.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        runtime = registry.get_or_create(user["store_id"])
        await ws.accept()
        runtime.ws_clients.append(ws)
        d = runtime.detector
        await ws.send_json({
            "type": "connected",
            "store_id": runtime.store_id,
            "stats": {
                "fps": d.fps_display if d else 0,
                "active_persons": d.active_persons if d else 0,
                "total_alerts": runtime.alert_manager.total_count,
            },
        })
        try:
            while True:
                await asyncio.sleep(1.5)
                d = runtime.detector
                await ws.send_json({
                    "type": "stats",
                    "fps": d.fps_display if d else 0,
                    "active_persons": d.active_persons if d else 0,
                    "total_alerts": runtime.alert_manager.total_count,
                    "frame_count": d.frame_count if d else 0,
                    "source": runtime.current_source_label,
                    "running": bool(d and d._running),
                    "store_id": runtime.store_id,
                })
        except WebSocketDisconnect:
            pass
        finally:
            if ws in runtime.ws_clients:
                runtime.ws_clients.remove(ws)

    # ── Browser webcam stream endpoint (operator+) ────────────────────────────
    @application.websocket("/ws/stream")
    async def ws_stream(ws: WebSocket):
        """
        Browser sends raw JPEG frames as binary messages.
        Server processes each frame through the store's detector and sends back
        an annotated JPEG as a binary message.
        """
        user = _authenticate_ws(ws, "operator")
        if not user:
            await ws.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        runtime = registry.get_or_create(user["store_id"])
        await ws.accept()
        runtime.current_source_label = "BROWSER_CAM"

        with runtime.lock:
            if runtime.detector is None or not runtime.detector._running:
                runtime.detector = _build_detector(
                    runtime,
                    use_demo=False,
                    recording_path=None,
                    camera_id="BROWSER-CAM",
                )
                runtime.detector._running = True

        try:
            while True:
                raw = await ws.receive_bytes()
                arr = np.frombuffer(raw, np.uint8)
                frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame is None:
                    continue

                annotated = runtime.detector._process_frame(frame)
                _, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
                await ws.send_bytes(buf.tobytes())

        except WebSocketDisconnect:
            pass
        except Exception as e:
            print(f"[ws/stream:{runtime.store_id}] error: {e}")
        finally:
            if runtime.detector:
                runtime.detector.flush_pending_clips()
                runtime.detector._running = False

    return application


_default_app: Optional[FastAPI] = None


def __getattr__(name: str):
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_app()
        return _default_app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    # Validate security configuration immediately before starting uvicorn
    load_security_config()
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False, log_level="info")
