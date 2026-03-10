import asyncio
import os
import smtplib
from concurrent.futures import ThreadPoolExecutor
from email.message import EmailMessage
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

# SMS
TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN")
TWILIO_FROM_NUMBER = os.environ.get("TWILIO_FROM_NUMBER")
ALERT_TARGET_PHONE = os.environ.get("ALERT_TARGET_PHONE")

# SMTP
SMTP_SERVER = (os.environ.get("SMTP_SERVER") or "smtp.gmail.com").strip()
_port_str = (os.environ.get("SMTP_PORT") or "465").strip()
try:
    SMTP_PORT = int(_port_str)
except ValueError:
    SMTP_PORT = 465

SMTP_SECURITY = (os.environ.get("SMTP_SECURITY") or "auto").strip().lower()
SMTP_USERNAME = (os.environ.get("SMTP_USERNAME") or "").strip() or None
SMTP_PASSWORD = (os.environ.get("SMTP_PASSWORD") or "").strip() or None
ALERT_TARGET_EMAIL = (os.environ.get("ALERT_TARGET_EMAIL") or "").strip() or None

VALID_SMTP_SECURITY = {"auto", "ssl", "starttls", "plain"}
STARTTLS_PORTS = {25, 587, 2525}

try:
    from twilio.rest import Client as TwilioClient

    twilio_client = (
        TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN
        else None
    )
except ImportError:
    twilio_client = None

# We use a thread pool to avoid blocking the main async FastAPI event loop when
# sending synchronous SMTP/Twilio HTTP requests.
_executor = ThreadPoolExecutor(max_workers=5)


def _resolve_smtp_security(port: int, security: str) -> str:
    if security not in VALID_SMTP_SECURITY:
        return "invalid"
    if security != "auto":
        return security
    if port == 465:
        return "ssl"
    if port in STARTTLS_PORTS:
        return "starttls"
    return "plain"


class NotificationService:
    @staticmethod
    def email_config_issues() -> list[str]:
        configured_values = {
            "SMTP_USERNAME": SMTP_USERNAME,
            "SMTP_PASSWORD": SMTP_PASSWORD,
            "ALERT_TARGET_EMAIL": ALERT_TARGET_EMAIL,
        }
        provided = [key for key, value in configured_values.items() if value]
        issues: list[str] = []

        if provided and len(provided) != len(configured_values):
            missing = sorted(key for key, value in configured_values.items() if not value)
            issues.append(
                "Incomplete SMTP configuration. Missing: " + ", ".join(missing)
            )

        if SMTP_SECURITY not in VALID_SMTP_SECURITY:
            issues.append(
                "SMTP_SECURITY must be one of auto, ssl, starttls, plain."
            )

        effective_security = _resolve_smtp_security(SMTP_PORT, SMTP_SECURITY)
        if effective_security == "invalid":
            return issues

        if SMTP_SECURITY == "ssl" and SMTP_PORT in STARTTLS_PORTS:
            issues.append(
                f"SMTP_SECURITY=ssl conflicts with port {SMTP_PORT}. "
                "Use port 465 for implicit SSL or set SMTP_SECURITY=starttls."
            )
        if SMTP_SECURITY == "starttls" and SMTP_PORT == 465:
            issues.append(
                "SMTP_SECURITY=starttls conflicts with port 465. "
                "Use port 587/25/2525 for STARTTLS or set SMTP_SECURITY=ssl."
            )

        return issues

    @staticmethod
    def email_is_configured() -> bool:
        return bool(SMTP_USERNAME and SMTP_PASSWORD and ALERT_TARGET_EMAIL)

    @staticmethod
    def describe_email_config() -> str:
        effective_security = _resolve_smtp_security(SMTP_PORT, SMTP_SECURITY)
        recipient = ALERT_TARGET_EMAIL or "<unset>"
        username = SMTP_USERNAME or "<unset>"
        return (
            f"server={SMTP_SERVER} port={SMTP_PORT} security={effective_security} "
            f"username={username} recipient={recipient}"
        )

    @staticmethod
    def _send_sms_sync(body: str) -> bool:
        """Synchronously dispatch SMS via Twilio."""
        if not twilio_client or not TWILIO_FROM_NUMBER or not ALERT_TARGET_PHONE:
            return False

        try:
            message = twilio_client.messages.create(
                body=body,
                from_=TWILIO_FROM_NUMBER,
                to=ALERT_TARGET_PHONE,
            )
            print(f"[Notifier] SMS dispatched successfully. SID: {message.sid}")
            return True
        except Exception as e:
            print(f"[Notifier] Failed to dispatch SMS: {e}")
            return False

    @staticmethod
    def _send_email_sync(subject: str, body: str) -> bool:
        """Synchronously dispatch Email via SMTP."""
        issues = NotificationService.email_config_issues()
        if issues:
            print("[Notifier] Email disabled due configuration issue(s):")
            for issue in issues:
                print(f"[Notifier] - {issue}")
            return False

        if not NotificationService.email_is_configured():
            return False

        msg = EmailMessage()
        msg.set_content(body)
        msg["Subject"] = subject
        msg["From"] = SMTP_USERNAME
        msg["To"] = ALERT_TARGET_EMAIL

        effective_security = _resolve_smtp_security(SMTP_PORT, SMTP_SECURITY)

        try:
            if effective_security == "ssl":
                with smtplib.SMTP_SSL(SMTP_SERVER, SMTP_PORT, timeout=20) as server:
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=20) as server:
                    server.ehlo()
                    if effective_security == "starttls":
                        server.starttls()
                        server.ehlo()
                    server.login(SMTP_USERNAME, SMTP_PASSWORD)
                    server.send_message(msg)

            print(
                f"[Notifier] Email dispatched successfully to {ALERT_TARGET_EMAIL} "
                f"using {effective_security.upper()}."
            )
            return True
        except Exception as e:
            print(
                "[Notifier] Failed to dispatch Email "
                f"({NotificationService.describe_email_config()}): {e}"
            )
            return False

    @classmethod
    async def send_alert_notification(
        cls, alert_dict: dict, video_url: Optional[str] = None
    ):
        """
        Asynchronously formats and sends the alert to all configured channels.
        Pushes blocking network I/O into the executor thread pool.
        """
        camera = alert_dict.get("camera_id", "Unknown Camera")
        confidence = alert_dict.get("confidence", 0.0)
        desc = alert_dict.get("description", "Suspicious activity detected.")

        subject = f"HIGH ALERT: {camera} - SentryAI"

        body = "SENTRY-AI LOSS PREVENTION ALERT\n"
        body += f"Location: {camera}\n"
        body += f"Action: {desc}\n"
        body += f"Confidence: {int(confidence * 100)}%\n"

        if video_url:
            body += f"\nReview Incident Video:\n{video_url}\n"

        body += "\nPlease review immediately."

        loop = asyncio.get_running_loop()

        tasks = []
        if twilio_client and ALERT_TARGET_PHONE:
            tasks.append(loop.run_in_executor(_executor, cls._send_sms_sync, body))

        if cls.email_is_configured() or cls.email_config_issues():
            tasks.append(
                loop.run_in_executor(_executor, cls._send_email_sync, subject, body)
            )

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
