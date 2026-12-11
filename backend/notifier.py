import os
import smtplib
import threading
from email.message import EmailMessage
from typing import Optional
from dotenv import load_dotenv

import asyncio
from concurrent.futures import ThreadPoolExecutor
import httpx

load_dotenv()

# Expo Push API
EXPO_PUSH_URL = os.environ.get("EXPO_PUSH_URL", "https://exp.host/--/api/v2/push/send")

try:
    from supabase import create_client, Client
    _SUPABASE_URL = os.environ.get("SUPABASE_URL")
    _SUPABASE_KEY = os.environ.get("SUPABASE_KEY")
    _supabase: Optional[Client] = create_client(_SUPABASE_URL, _SUPABASE_KEY) if _SUPABASE_URL and _SUPABASE_KEY else None
except ImportError:
    _supabase = None

_push_tokens_lock = threading.Lock()
_push_tokens: dict[str, dict] = {}

# SMS
TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN")
TWILIO_FROM_NUMBER = os.environ.get("TWILIO_FROM_NUMBER")
ALERT_TARGET_PHONE = os.environ.get("ALERT_TARGET_PHONE")

# SMTP
SMTP_SERVER = os.environ.get("SMTP_SERVER", "smtp.gmail.com")
if not SMTP_SERVER:
    SMTP_SERVER = "smtp.gmail.com"

_port_str = os.environ.get("SMTP_PORT", "587")
SMTP_PORT = int(_port_str) if _port_str else 587

SMTP_USERNAME = os.environ.get("SMTP_USERNAME")
if not SMTP_USERNAME:
    SMTP_USERNAME = None

SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD")
if not SMTP_PASSWORD:
    SMTP_PASSWORD = None

ALERT_TARGET_EMAIL = os.environ.get("ALERT_TARGET_EMAIL")
if not ALERT_TARGET_EMAIL:
    ALERT_TARGET_EMAIL = None

try:
    from twilio.rest import Client as TwilioClient
    twilio_client = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN) if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN else None
except ImportError:
    twilio_client = None

# We use a thread pool to avoid blocking the main async FastAPI event loop when sending synchronous SMTP/Twilio HTTP requests.
_executor = ThreadPoolExecutor(max_workers=5)

class NotificationService:
    @staticmethod
    def _send_sms_sync(body: str) -> bool:
        """Synchronously dispatch SMS via Twilio."""
        if not twilio_client or not TWILIO_FROM_NUMBER or not ALERT_TARGET_PHONE:
            return False
            
        try:
            message = twilio_client.messages.create(
                body=body,
                from_=TWILIO_FROM_NUMBER,
                to=ALERT_TARGET_PHONE
            )
            print(f"[Notifier] SMS dispatched successfully. SID: {message.sid}")
            return True
        except Exception as e:
            print(f"[Notifier] Failed to dispatch SMS: {e}")
            return False

    @staticmethod
    def _send_email_sync(subject: str, body: str) -> bool:
        """Synchronously dispatch Email via SMTP."""
        if not SMTP_USERNAME or not SMTP_PASSWORD or not ALERT_TARGET_EMAIL:
            return False
            
        try:
            msg = EmailMessage()
            msg.set_content(body)
            msg['Subject'] = subject
            msg['From'] = SMTP_USERNAME
            msg['To'] = ALERT_TARGET_EMAIL

            with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT) as server:
                server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)
                
            print(f"[Notifier] Email dispatched successfully to {ALERT_TARGET_EMAIL}")
            return True
        except Exception as e:
            print(f"[Notifier] Failed to dispatch Email: {e}")
            return False

    @classmethod
    def register_push_token(
        cls,
        token: str,
        user_email: Optional[str] = None,
        platform: Optional[str] = None,
        device_name: Optional[str] = None,
    ) -> dict:
        """Register an Expo push token in memory and optionally persist to Supabase."""
        record = {
            "token": token,
            "user_email": user_email,
            "platform": platform or "unknown",
            "device_name": device_name or "",
        }
        with _push_tokens_lock:
            _push_tokens[token] = record

        if _supabase is not None:
            try:
                _supabase.table("push_tokens").upsert(record, on_conflict="token").execute()
            except Exception as e:
                print(f"[Notifier] Supabase push_tokens upsert failed: {e}")

        return record

    @classmethod
    def get_push_tokens(cls) -> list[str]:
        """Return all registered Expo push tokens (merging Supabase if configured)."""
        with _push_tokens_lock:
            tokens = set(_push_tokens.keys())

        if _supabase is not None:
            try:
                res = _supabase.table("push_tokens").select("token").execute()
                if res.data:
                    for row in res.data:
                        t = row.get("token")
                        if t:
                            tokens.add(t)
            except Exception as e:
                print(f"[Notifier] Supabase push_tokens fetch failed: {e}")

        return sorted(tokens)

    @classmethod
    def clear_push_tokens(cls) -> None:
        """Clear in-memory registered push tokens (primarily for testing)."""
        with _push_tokens_lock:
            _push_tokens.clear()

    @classmethod
    def _send_expo_push_sync(cls, alert_dict: dict) -> bool:
        """Synchronously dispatch Expo push notifications to all registered devices using httpx."""
        tokens = cls.get_push_tokens()
        if not tokens:
            return False

        alert_id = alert_dict.get("id", "")
        camera = alert_dict.get("camera_id", "Unknown Camera")
        confidence = float(alert_dict.get("confidence", 0.0))
        desc = alert_dict.get("description", "Suspicious activity detected.")
        conf_pct = int(round(confidence * 100))

        messages = [
            {
                "to": token,
                "sound": "default",
                "priority": "high",
                "title": f"Alert: {camera} ({conf_pct}%)",
                "body": desc,
                "data": {
                    "alert_id": alert_id,
                    "camera_id": camera,
                    "confidence": confidence,
                    "description": desc,
                    "url": f"#alert={alert_id}" if alert_id else "",
                },
            }
            for token in tokens
        ]

        try:
            response = httpx.post(
                EXPO_PUSH_URL,
                json=messages,
                headers={
                    "Accept": "application/json",
                    "Accept-Encoding": "gzip, deflate",
                    "Content-Type": "application/json",
                },
                timeout=10.0,
            )
            response.raise_for_status()
            print(f"[Notifier] Expo push dispatched to {len(tokens)} device(s) for alert {alert_id}")
            return True
        except Exception as e:
            print(f"[Notifier] Failed to dispatch Expo push: {e}")
            return False

    @classmethod
    async def send_alert_notification(cls, alert_dict: dict, video_url: Optional[str] = None):
        """
        Asynchronously formats and sends the alert to all configured channels.
        Pushes blocking network I/O into the executor thread pool.
        """
        camera = alert_dict.get('camera_id', 'Unknown Camera')
        confidence = alert_dict.get('confidence', 0.0)
        desc = alert_dict.get('description', 'Suspicious activity detected.')
        
        # Format the bodies
        subject = f"🚨 HIGH ALERT: {camera} - SentryAI 🚨"
        
        body = f"SENTRY-AI LOSS PREVENTION ALERT\n"
        body += f"Location: {camera}\n"
        body += f"Action: {desc}\n"
        body += f"Confidence: {int(confidence * 100)}%\n"
        
        if video_url:
            body += f"\nReview Incident Video:\n{video_url}\n"
        
        body += "\nPlease review immediately."

        # Fire and forget network requests on background threads
        loop = asyncio.get_running_loop()
        
        tasks = []
        if twilio_client and ALERT_TARGET_PHONE:
            tasks.append(loop.run_in_executor(_executor, cls._send_sms_sync, body))
            
        if SMTP_USERNAME and ALERT_TARGET_EMAIL:
            tasks.append(loop.run_in_executor(_executor, cls._send_email_sync, subject, body))

        if cls.get_push_tokens():
            tasks.append(loop.run_in_executor(_executor, cls._send_expo_push_sync, alert_dict))
            
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
