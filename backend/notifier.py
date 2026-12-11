import asyncio
import logging
import os
import smtplib
import ssl
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Mapping, Optional
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

BRAND_NAME = "ShopliftGuard AI"
DEFAULT_SMTP_SERVER = "smtp.gmail.com"
DEFAULT_SMTP_PORT = 587
DEFAULT_SMTP_SECURITY = "auto"
DEFAULT_SMTP_TIMEOUT = 15.0
VALID_SMTP_SECURITY_MODES = ("auto", "starttls", "ssl")

# SMS
TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN")
TWILIO_FROM_NUMBER = os.environ.get("TWILIO_FROM_NUMBER")
ALERT_TARGET_PHONE = os.environ.get("ALERT_TARGET_PHONE")


@dataclass(frozen=True)
class SMTPConfig:
    server: str
    port: Optional[int]
    security: str
    transport: Optional[str]  # "ssl" or "starttls"
    timeout: float
    username: Optional[str]
    password: Optional[str]
    target_email: Optional[str]
    error: Optional[str] = None

    @property
    def is_configured(self) -> bool:
        return bool(self.username and self.password and self.target_email)


def _log_config_error(message: str) -> None:
    logger.error(message)
    print(message)


def resolve_smtp_config(env: Optional[Mapping[str, str]] = None) -> SMTPConfig:
    """Safely parse and validate SMTP configuration without raising on bad env values."""
    source = os.environ if env is None else env

    server = (source.get("SMTP_SERVER") or "").strip() or DEFAULT_SMTP_SERVER
    username = (source.get("SMTP_USERNAME") or "").strip() or None
    password = (source.get("SMTP_PASSWORD") or "").strip() or None
    target_email = (source.get("ALERT_TARGET_EMAIL") or "").strip() or None

    raw_port = (source.get("SMTP_PORT") or "").strip()
    port: Optional[int] = DEFAULT_SMTP_PORT
    errors: list[str] = []

    if raw_port:
        try:
            parsed_port = int(raw_port)
            if 1 <= parsed_port <= 65535:
                port = parsed_port
            else:
                port = None
                errors.append(
                    f"Invalid SMTP_PORT '{raw_port}': must be an integer between 1 and 65535."
                )
        except ValueError:
            port = None
            errors.append(
                f"Invalid SMTP_PORT '{raw_port}': must be an integer between 1 and 65535."
            )

    raw_security = (source.get("SMTP_SECURITY") or "").strip().lower()
    security = raw_security or DEFAULT_SMTP_SECURITY
    if security not in VALID_SMTP_SECURITY_MODES:
        errors.append(
            f"Invalid SMTP_SECURITY '{raw_security}': expected one of {', '.join(VALID_SMTP_SECURITY_MODES)}."
        )

    raw_timeout = (source.get("SMTP_TIMEOUT") or "").strip()
    timeout = DEFAULT_SMTP_TIMEOUT
    if raw_timeout:
        try:
            parsed_timeout = float(raw_timeout)
            if parsed_timeout > 0:
                timeout = parsed_timeout
            else:
                errors.append(
                    f"Invalid SMTP_TIMEOUT '{raw_timeout}': must be a positive number."
                )
        except ValueError:
            errors.append(
                f"Invalid SMTP_TIMEOUT '{raw_timeout}': must be a positive number."
            )

    transport: Optional[str] = None
    if not errors and port is not None:
        if security == "ssl" or (security == "auto" and port == 465):
            transport = "ssl"
        else:
            transport = "starttls"

    error_message = " ".join(errors) if errors else None
    return SMTPConfig(
        server=server,
        port=port,
        security=security,
        transport=transport,
        timeout=timeout,
        username=username,
        password=password,
        target_email=target_email,
        error=error_message,
    )


def resolve_external_video_url(
    video_url: Optional[str],
    public_base_url: Optional[str] = None,
) -> Optional[str]:
    """Resolve an externally reachable video URL for outbound notifications."""
    if not video_url:
        return None

    candidate = video_url.strip()
    if not candidate:
        return None

    lowered = candidate.lower()
    if lowered.startswith("http://") or lowered.startswith("https://"):
        return candidate

    raw_base = (
        os.environ.get("PUBLIC_BASE_URL", "")
        if public_base_url is None
        else public_base_url
    ).strip()
    if not raw_base:
        return None

    lowered_base = raw_base.lower()
    if not (lowered_base.startswith("http://") or lowered_base.startswith("https://")):
        _log_config_error(
            f"[Notifier] Invalid PUBLIC_BASE_URL '{raw_base}': must start with http:// or https://. Omitting video link."
        )
        return None

    return f"{raw_base.rstrip('/')}/{candidate.lstrip('/')}"


# Module-level snapshot for visibility/compatibility; never crash startup on bad env values.
_initial_smtp_config = resolve_smtp_config()
if _initial_smtp_config.error:
    _log_config_error(f"[Notifier] SMTP configuration error: {_initial_smtp_config.error}")

SMTP_SERVER = _initial_smtp_config.server
SMTP_PORT = _initial_smtp_config.port
SMTP_SECURITY = _initial_smtp_config.security
SMTP_TIMEOUT = _initial_smtp_config.timeout
SMTP_USERNAME = _initial_smtp_config.username
SMTP_PASSWORD = _initial_smtp_config.password
ALERT_TARGET_EMAIL = _initial_smtp_config.target_email
PUBLIC_BASE_URL = (os.environ.get("PUBLIC_BASE_URL") or "").strip() or None

try:
    from twilio.rest import Client as TwilioClient
    twilio_client = TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN) if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN else None
except ImportError:
    twilio_client = None

# We use a thread pool to avoid blocking the main async FastAPI event loop when sending synchronous SMTP/Twilio HTTP requests.
_executor = ThreadPoolExecutor(max_workers=5)


class NotificationService:
    @staticmethod
    def resolve_external_video_url(
        video_url: Optional[str],
        public_base_url: Optional[str] = None,
    ) -> Optional[str]:
        return resolve_external_video_url(video_url, public_base_url=public_base_url)

    @classmethod
    def format_alert_message(
        cls,
        alert_dict: dict,
        video_url: Optional[str] = None,
        public_base_url: Optional[str] = None,
    ) -> tuple[str, str]:
        """Format outbound alert subject and body with ShopliftGuard AI branding."""
        camera = alert_dict.get("camera_id", "Unknown Camera")
        confidence = alert_dict.get("confidence", 0.0)
        desc = alert_dict.get("description", "Suspicious activity detected.")
        raw_video_url = video_url if video_url is not None else alert_dict.get("video_url")
        external_video_url = cls.resolve_external_video_url(
            raw_video_url,
            public_base_url=public_base_url,
        )

        subject = f"🚨 HIGH ALERT: {camera} - {BRAND_NAME} 🚨"

        body = f"{BRAND_NAME} Loss Prevention Alert\n"
        body += f"Location: {camera}\n"
        body += f"Action: {desc}\n"
        body += f"Confidence: {int(confidence * 100)}%\n"

        if external_video_url:
            body += f"\nReview Incident Video:\n{external_video_url}\n"
        else:
            body += f"\nPlease review the incident clip in the {BRAND_NAME} dashboard.\n"

        body += "\nPlease review immediately."
        return subject, body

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
            logger.error("[Notifier] Failed to dispatch SMS: %s", e)
            print(f"[Notifier] Failed to dispatch SMS: {e}")
            return False

    @staticmethod
    def _send_email_sync(subject: str, body: str) -> bool:
        """Synchronously dispatch Email via SMTP (SSL on 465 or STARTTLS on 587)."""
        config = resolve_smtp_config()
        if config.error:
            _log_config_error(f"[Notifier] Skipping email dispatch due to invalid SMTP config: {config.error}")
            return False

        if not config.is_configured or config.port is None or config.transport is None:
            return False

        try:
            msg = EmailMessage()
            msg.set_content(body)
            msg["Subject"] = subject
            msg["From"] = config.username
            msg["To"] = config.target_email

            tls_context = ssl.create_default_context()
            if config.transport == "ssl":
                with smtplib.SMTP_SSL(
                    config.server,
                    config.port,
                    timeout=config.timeout,
                    context=tls_context,
                ) as server:
                    server.login(config.username, config.password)
                    server.send_message(msg)
            else:
                with smtplib.SMTP(
                    config.server,
                    config.port,
                    timeout=config.timeout,
                ) as server:
                    server.ehlo()
                    server.starttls(context=tls_context)
                    server.ehlo()
                    server.login(config.username, config.password)
                    server.send_message(msg)

            print(f"[Notifier] Email dispatched successfully to {config.target_email}")
            return True
        except Exception as e:
            logger.error("[Notifier] Failed to dispatch Email: %s", e)
            print(f"[Notifier] Failed to dispatch Email: {e}")
            return False

    @classmethod
    async def send_alert_notification(cls, alert_dict: dict, video_url: Optional[str] = None):
        """
        Asynchronously formats and sends the alert to all configured channels.
        Pushes blocking network I/O into the executor thread pool.
        """
        subject, body = cls.format_alert_message(alert_dict, video_url=video_url)

        # Fire and forget both network requests on background threads
        loop = asyncio.get_running_loop()

        tasks = []
        if twilio_client and TWILIO_FROM_NUMBER and ALERT_TARGET_PHONE:
            tasks.append(loop.run_in_executor(_executor, cls._send_sms_sync, body))

        smtp_config = resolve_smtp_config()
        if smtp_config.error:
            _log_config_error(
                f"[Notifier] Skipping email dispatch due to invalid SMTP config: {smtp_config.error}"
            )
        elif smtp_config.is_configured:
            tasks.append(loop.run_in_executor(_executor, cls._send_email_sync, subject, body))

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
