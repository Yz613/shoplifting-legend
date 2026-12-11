import json
import os
import smtplib
import urllib.request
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

# Optional deterrence & caution webhooks
DETERRENCE_WEBHOOK_URL = os.environ.get("DETERRENCE_WEBHOOK_URL") or None
CAUTION_WEBHOOK_URL = os.environ.get("CAUTION_WEBHOOK_URL") or DETERRENCE_WEBHOOK_URL
DETERRENCE_GREET_WEBHOOK_URL = os.environ.get("DETERRENCE_GREET_WEBHOOK_URL") or DETERRENCE_WEBHOOK_URL
DETERRENCE_CHIME_WEBHOOK_URL = os.environ.get("DETERRENCE_CHIME_WEBHOOK_URL") or DETERRENCE_WEBHOOK_URL

try:
    from twilio.rest import Client as TwilioClient
    twilio_client = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN) if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN else None
except ImportError:
    twilio_client = None

# We use a thread pool to avoid blocking the main async FastAPI event loop when sending synchronous SMTP/Twilio HTTP requests.
_executor = ThreadPoolExecutor(max_workers=5)

class NotificationService:
    @staticmethod
    def _send_webhook_sync(url: Optional[str], payload: dict, timeout: float = 5.0) -> bool:
        """Synchronously POST JSON payload to a configured webhook URL."""
        if not url:
            return False
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status_code = getattr(resp, "status", 200)
                print(f"[Notifier] Webhook dispatched to {url} (status={status_code})")
                return 200 <= status_code < 300
        except Exception as e:
            print(f"[Notifier] Failed to dispatch webhook to {url}: {e}")
            return False

    @classmethod
    def send_caution_webhook_sync(cls, alert_dict: dict) -> bool:
        """Send a Caution-tier alert to the optional deterrence webhook (no SMS/email)."""
        url = os.environ.get("CAUTION_WEBHOOK_URL") or CAUTION_WEBHOOK_URL
        if not url:
            return False
        payload = {
            "event": "caution_alert",
            "severity": "caution",
            "alert_id": alert_dict.get("id"),
            "camera_id": alert_dict.get("camera_id"),
            "person_id": alert_dict.get("person_id"),
            "confidence": alert_dict.get("confidence"),
            "risk_trend": alert_dict.get("risk_trend", "stable"),
            "description": alert_dict.get("description"),
        }
        return cls._send_webhook_sync(url, payload)

    @classmethod
    def dispatch_deterrence_hook_sync(cls, action: str, payload: dict) -> bool:
        """Trigger operator-confirmed deterrence webhook (greet_shopper / play_chime)."""
        if action == "greet_shopper":
            url = os.environ.get("DETERRENCE_GREET_WEBHOOK_URL") or os.environ.get("DETERRENCE_WEBHOOK_URL") or DETERRENCE_GREET_WEBHOOK_URL
        elif action == "play_chime":
            url = os.environ.get("DETERRENCE_CHIME_WEBHOOK_URL") or os.environ.get("DETERRENCE_WEBHOOK_URL") or DETERRENCE_CHIME_WEBHOOK_URL
        else:
            return False
        if not url:
            return False
        return cls._send_webhook_sync(url, {"event": "operator_intervention", "action": action, **payload})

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
    async def send_alert_notification(cls, alert_dict: dict, video_url: Optional[str] = None):
        """
        Asynchronously routes outbound notifications by severity tier:
        - watch: UI only (no outbound channels)
        - caution: optional deterrence webhook only
        - critical: SMS + SMTP email
        """
        severity = (alert_dict.get("severity") or "critical").strip().lower()
        if severity == "watch":
            return

        loop = asyncio.get_running_loop()

        if severity == "caution":
            url = os.environ.get("CAUTION_WEBHOOK_URL") or CAUTION_WEBHOOK_URL
            if url:
                await loop.run_in_executor(_executor, cls.send_caution_webhook_sync, alert_dict)
            return

        camera = alert_dict.get('camera_id', 'Unknown Camera')
        confidence = alert_dict.get('confidence', 0.0)
        desc = alert_dict.get('description', 'Suspicious activity detected.')
        
        # Format the bodies for Critical alerts
        subject = f"🚨 CRITICAL ALERT: {camera} - SentryAI 🚨"
        
        body = f"SENTRY-AI LOSS PREVENTION ALERT (CRITICAL)\n"
        body += f"Location: {camera}\n"
        body += f"Action: {desc}\n"
        body += f"Confidence: {int(confidence * 100)}%\n"
        
        if video_url:
            body += f"\nReview Incident Video:\n{video_url}\n"
        
        body += "\nPlease review immediately."

        # Fire and forget both network requests on background threads
        tasks = []
        if twilio_client and ALERT_TARGET_PHONE:
            tasks.append(loop.run_in_executor(_executor, cls._send_sms_sync, body))
            
        if SMTP_USERNAME and ALERT_TARGET_EMAIL:
            tasks.append(loop.run_in_executor(_executor, cls._send_email_sync, subject, body))
            
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
