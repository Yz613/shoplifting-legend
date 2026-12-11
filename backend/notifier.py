import os
import smtplib
from email.message import EmailMessage
from typing import Optional
from dotenv import load_dotenv

import asyncio
from concurrent.futures import ThreadPoolExecutor

load_dotenv()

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

DASHBOARD_BASE_URL = os.environ.get("DASHBOARD_BASE_URL", "http://localhost:8000").rstrip("/")


def build_dashboard_alert_url(alert_id: Optional[str] = None, base_url: Optional[str] = None) -> str:
    """Build an authenticated dashboard link for an alert without exposing raw media URLs."""
    resolved_base = (base_url or os.environ.get("DASHBOARD_BASE_URL") or DASHBOARD_BASE_URL or "http://localhost:8000").strip().rstrip("/")
    if alert_id:
        return f"{resolved_base}/?alert={alert_id}"
    return f"{resolved_base}/"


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

    @staticmethod
    def format_alert_message(
        alert_dict: dict,
        *,
        video_ready: bool = False,
        dashboard_url: Optional[str] = None,
    ) -> tuple[str, str]:
        """Format notification subject and body linking only to the authenticated dashboard."""
        camera = alert_dict.get("camera_id", "Unknown Camera")
        confidence = float(alert_dict.get("confidence", 0.0) or 0.0)
        desc = alert_dict.get("description", "Suspicious activity detected.")
        alert_id = alert_dict.get("id")
        link = dashboard_url or build_dashboard_alert_url(alert_id)

        if video_ready:
            subject = f"📹 Incident Video Ready: {camera} - SentryAI"
            body = "SENTRY-AI INCIDENT VIDEO AVAILABLE\n"
            body += f"Location: {camera}\n"
            body += f"Description: {desc}\n"
            body += f"Confidence: {int(confidence * 100)}%\n"
        else:
            subject = f"🚨 HIGH ALERT: {camera} - SentryAI 🚨"
            body = "SENTRY-AI LOSS PREVENTION ALERT\n"
            body += f"Location: {camera}\n"
            body += f"Action: {desc}\n"
            body += f"Confidence: {int(confidence * 100)}%\n"

        body += f"\nSign in to review in SentryAI Dashboard:\n{link}\n"
        body += "\nPlease review immediately."
        return subject, body

    @classmethod
    async def send_alert_notification(
        cls,
        alert_dict: dict,
        video_url: Optional[str] = None,
        dashboard_url: Optional[str] = None,
    ):
        """
        Asynchronously formats and sends the alert to all configured channels.
        Direct media URLs (`video_url`) are intentionally omitted for privacy;
        notifications link only to the authenticated dashboard route.
        """
        del video_url  # Never embed direct media URLs in outbound notifications.
        subject, body = cls.format_alert_message(alert_dict, dashboard_url=dashboard_url)

        # Fire and forget both network requests on background threads
        loop = asyncio.get_running_loop()
        
        tasks = []
        if twilio_client and ALERT_TARGET_PHONE:
            tasks.append(loop.run_in_executor(_executor, cls._send_sms_sync, body))
            
        if SMTP_USERNAME and ALERT_TARGET_EMAIL:
            tasks.append(loop.run_in_executor(_executor, cls._send_email_sync, subject, body))
            
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
