import os
import re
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


def _resolve_store_target(env_prefix: str, default_value: Optional[str], store_id: Optional[str]) -> Optional[str]:
    if store_id:
        suffix = re.sub(r"[^A-Z0-9]+", "_", store_id.upper()).strip("_")
        if suffix:
            override = (os.environ.get(f"{env_prefix}_{suffix}") or "").strip()
            if override:
                return override
    return default_value


class NotificationService:
    @staticmethod
    def _send_sms_sync(body: str, store_id: Optional[str] = None) -> bool:
        """Synchronously dispatch SMS via Twilio."""
        target_phone = _resolve_store_target("ALERT_TARGET_PHONE", ALERT_TARGET_PHONE, store_id)
        if not twilio_client or not TWILIO_FROM_NUMBER or not target_phone:
            return False
            
        try:
            message = twilio_client.messages.create(
                body=body,
                from_=TWILIO_FROM_NUMBER,
                to=target_phone
            )
            print(f"[Notifier] SMS dispatched successfully. SID: {message.sid}")
            return True
        except Exception as e:
            print(f"[Notifier] Failed to dispatch SMS: {e}")
            return False

    @staticmethod
    def _send_email_sync(subject: str, body: str, store_id: Optional[str] = None) -> bool:
        """Synchronously dispatch Email via SMTP."""
        target_email = _resolve_store_target("ALERT_TARGET_EMAIL", ALERT_TARGET_EMAIL, store_id)
        if not SMTP_USERNAME or not SMTP_PASSWORD or not target_email:
            return False
            
        try:
            msg = EmailMessage()
            msg.set_content(body)
            msg['Subject'] = subject
            msg['From'] = SMTP_USERNAME
            msg['To'] = target_email

            with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT) as server:
                server.login(SMTP_USERNAME, SMTP_PASSWORD)
                server.send_message(msg)
                
            print(f"[Notifier] Email dispatched successfully to {target_email}")
            return True
        except Exception as e:
            print(f"[Notifier] Failed to dispatch Email: {e}")
            return False

    @classmethod
    async def send_alert_notification(
        cls,
        alert_dict: dict,
        video_url: Optional[str] = None,
        store_id: Optional[str] = None,
    ):
        """
        Asynchronously formats and sends the alert to all configured channels.
        Pushes blocking network I/O into the executor thread pool.
        """
        resolved_store = store_id or alert_dict.get("store_id")
        camera = alert_dict.get('camera_id', 'Unknown Camera')
        confidence = alert_dict.get('confidence', 0.0)
        desc = alert_dict.get('description', 'Suspicious activity detected.')
        
        # Format the bodies
        subject = f"🚨 HIGH ALERT: {camera} - SentryAI 🚨"
        
        body = f"SENTRY-AI LOSS PREVENTION ALERT\n"
        if resolved_store:
            body += f"Store: {resolved_store}\n"
        body += f"Location: {camera}\n"
        body += f"Action: {desc}\n"
        body += f"Confidence: {int(confidence * 100)}%\n"
        
        if video_url:
            body += f"\nReview Incident Video:\n{video_url}\n"
        
        body += "\nPlease review immediately."

        # Fire and forget both network requests on background threads
        loop = asyncio.get_running_loop()
        
        tasks = []
        target_phone = _resolve_store_target("ALERT_TARGET_PHONE", ALERT_TARGET_PHONE, resolved_store)
        target_email = _resolve_store_target("ALERT_TARGET_EMAIL", ALERT_TARGET_EMAIL, resolved_store)
        if twilio_client and target_phone:
            tasks.append(loop.run_in_executor(_executor, cls._send_sms_sync, body, resolved_store))
            
        if SMTP_USERNAME and target_email:
            tasks.append(loop.run_in_executor(_executor, cls._send_email_sync, subject, body, resolved_store))
            
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
