import asyncio
import logging
import os
import smtplib
import ssl
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from email.message import EmailMessage
from typing import Dict, Optional, Tuple

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger(__name__)

# SMS
TWILIO_ACCOUNT_SID = os.environ.get("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.environ.get("TWILIO_AUTH_TOKEN")
TWILIO_FROM_NUMBER = os.environ.get("TWILIO_FROM_NUMBER")
ALERT_TARGET_PHONE = os.environ.get("ALERT_TARGET_PHONE")

# SMTP defaults (also resolved dynamically at dispatch time so env changes take effect)
DEFAULT_SMTP_SERVER = "smtp.gmail.com"
DEFAULT_SMTP_PORT = 587
DEFAULT_SMTP_SECURITY = "auto"
DEFAULT_SMTP_TIMEOUT = 10.0
VALID_SMTP_SECURITY_MODES = ("auto", "starttls", "ssl")

SMTP_SERVER = os.environ.get("SMTP_SERVER", "").strip() or DEFAULT_SMTP_SERVER
_raw_port = os.environ.get("SMTP_PORT", "").strip()
try:
    SMTP_PORT = int(_raw_port) if _raw_port else DEFAULT_SMTP_PORT
except ValueError:
    SMTP_PORT = DEFAULT_SMTP_PORT

SMTP_SECURITY = os.environ.get("SMTP_SECURITY", "").strip().lower() or DEFAULT_SMTP_SECURITY
SMTP_USERNAME = os.environ.get("SMTP_USERNAME") or None
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD") or None
ALERT_TARGET_EMAIL = os.environ.get("ALERT_TARGET_EMAIL") or None

try:
    from twilio.rest import Client as TwilioClient
    twilio_client = (
        TwilioClient(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
        if TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN
        else None
    )
except ImportError:
    twilio_client = None

# Thread pool to avoid blocking the main async FastAPI event loop during SMTP/Twilio I/O.
_executor = ThreadPoolExecutor(max_workers=5)


@dataclass(frozen=True)
class SmtpConfig:
    server: str
    port: int
    security: str
    transport: str  # resolved: "starttls" or "ssl"
    timeout: float
    username: str
    password: str
    target_email: str


def _log_error(message: str) -> None:
    logger.error(message)
    print(message)


def _log_info(message: str) -> None:
    logger.info(message)
    print(message)


def resolve_smtp_transport(port: int, security: str) -> str:
    """Resolve effective SMTP transport ('starttls' or 'ssl') from port and SMTP_SECURITY."""
    normalized_security = (security or DEFAULT_SMTP_SECURITY).strip().lower()
    if normalized_security not in VALID_SMTP_SECURITY_MODES:
        raise ValueError(
            f"Unsupported SMTP_SECURITY='{security}'. "
            f"Expected one of: {', '.join(VALID_SMTP_SECURITY_MODES)}."
        )

    if normalized_security == "auto":
        if port == 587:
            return "starttls"
        if port == 465:
            return "ssl"
        raise ValueError(
            f"Ambiguous SMTP port {port} for SMTP_SECURITY='auto'. "
            "Use port 587 (STARTTLS) or 465 (SSL), or set SMTP_SECURITY explicitly to 'starttls' or 'ssl'."
        )

    return normalized_security


def _load_and_validate_smtp_config() -> Optional[SmtpConfig]:
    """
    Read and validate SMTP settings from environment variables.

    Returns:
        SmtpConfig if email is configured and valid.
        None if email alerts are unconfigured or misconfigured (with explicit error logged).
    """
    server = os.environ.get("SMTP_SERVER", "").strip() or DEFAULT_SMTP_SERVER
    port_raw = os.environ.get("SMTP_PORT", "").strip()
    security_raw = os.environ.get("SMTP_SECURITY", "").strip()
    security = security_raw.lower() if security_raw else DEFAULT_SMTP_SECURITY
    timeout_raw = os.environ.get("SMTP_TIMEOUT", "").strip()

    username = (os.environ.get("SMTP_USERNAME") or "").strip() or None
    password = (os.environ.get("SMTP_PASSWORD") or "").strip() or None
    target_email = (os.environ.get("ALERT_TARGET_EMAIL") or "").strip() or None

    # If no email credentials/target are configured at all, treat email alerts as disabled.
    if not username and not password and not target_email:
        return None

    missing = []
    if not username:
        missing.append("SMTP_USERNAME")
    if not password:
        missing.append("SMTP_PASSWORD")
    if not target_email:
        missing.append("ALERT_TARGET_EMAIL")
    if missing:
        _log_error(
            f"[Notifier] SMTP configuration error "
            f"(server={server}, port={port_raw or DEFAULT_SMTP_PORT}, security={security}): "
            f"missing required credential(s): {', '.join(missing)}"
        )
        return None

    if not port_raw:
        port = DEFAULT_SMTP_PORT
    else:
        try:
            port = int(port_raw)
        except ValueError:
            _log_error(
                f"[Notifier] SMTP configuration error "
                f"(server={server}, port={port_raw}, security={security}): "
                f"SMTP_PORT must be an integer between 1 and 65535"
            )
            return None

    if not (1 <= port <= 65535):
        _log_error(
            f"[Notifier] SMTP configuration error "
            f"(server={server}, port={port}, security={security}): "
            f"SMTP_PORT must be between 1 and 65535"
        )
        return None

    try:
        transport = resolve_smtp_transport(port, security)
    except ValueError as exc:
        _log_error(
            f"[Notifier] SMTP configuration error "
            f"(server={server}, port={port}, security={security}): {exc}"
        )
        return None

    timeout = DEFAULT_SMTP_TIMEOUT
    if timeout_raw:
        try:
            parsed_timeout = float(timeout_raw)
            if parsed_timeout <= 0:
                raise ValueError("timeout must be > 0")
            timeout = parsed_timeout
        except ValueError:
            _log_error(
                f"[Notifier] SMTP configuration error "
                f"(server={server}, port={port}, security={security}): "
                f"invalid SMTP_TIMEOUT='{timeout_raw}', falling back to {DEFAULT_SMTP_TIMEOUT}s"
            )

    return SmtpConfig(
        server=server,
        port=port,
        security=security,
        transport=transport,
        timeout=timeout,
        username=username,
        password=password,
        target_email=target_email,
    )


class NotificationService:
    @staticmethod
    def format_alert_message(
        alert_dict: dict, video_url: Optional[str] = None
    ) -> Tuple[str, str]:
        """Format outbound email subject and email/SMS body for an incident alert."""
        camera = alert_dict.get("camera_id", "Unknown Camera")
        confidence = alert_dict.get("confidence", 0.0)
        desc = alert_dict.get("description", "Suspicious activity detected.")

        subject = f"🚨 HIGH ALERT: {camera} - SentryAI 🚨"

        body = "SENTRY-AI LOSS PREVENTION ALERT\n"
        body += f"Location: {camera}\n"
        body += f"Action: {desc}\n"
        body += f"Confidence: {int(confidence * 100)}%\n"

        if video_url:
            body += f"\nReview Incident Video:\n{video_url}\n"
        else:
            body += "\nReview this incident on the live dashboard.\n"

        body += "\nPlease review immediately."
        return subject, body

    @staticmethod
    def _send_sms_sync(body: str) -> bool:
        """Synchronously dispatch SMS via Twilio."""
        from_number = os.environ.get("TWILIO_FROM_NUMBER") or TWILIO_FROM_NUMBER
        target_phone = os.environ.get("ALERT_TARGET_PHONE") or ALERT_TARGET_PHONE
        if not twilio_client or not from_number or not target_phone:
            return False

        try:
            message = twilio_client.messages.create(
                body=body,
                from_=from_number,
                to=target_phone,
            )
            _log_info(f"[Notifier] SMS dispatched successfully. SID: {message.sid}")
            return True
        except Exception as e:
            _log_error(f"[Notifier] Failed to dispatch SMS: {e}")
            return False

    @staticmethod
    def _send_email_sync(subject: str, body: str) -> bool:
        """Synchronously dispatch Email via SMTP with normalized transport and timeout."""
        config = _load_and_validate_smtp_config()
        if config is None:
            return False

        msg = EmailMessage()
        msg.set_content(body)
        msg["Subject"] = subject
        msg["From"] = config.username
        msg["To"] = config.target_email

        tls_context = ssl.create_default_context()

        try:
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

            _log_info(
                f"[Notifier] Email dispatched successfully to {config.target_email} "
                f"(server={config.server}, port={config.port}, security={config.security}, transport={config.transport})"
            )
            return True
        except (smtplib.SMTPException, ssl.SSLError, OSError) as e:
            _log_error(
                f"[Notifier] Failed to dispatch Email "
                f"(server={config.server}, port={config.port}, security={config.security}, transport={config.transport}): "
                f"{type(e).__name__}: {e}"
            )
            return False
        except Exception as e:
            _log_error(
                f"[Notifier] Failed to dispatch Email "
                f"(server={config.server}, port={config.port}, security={config.security}, transport={config.transport}): "
                f"{type(e).__name__}: {e}"
            )
            return False

    @classmethod
    def send_alert_notification_sync(
        cls, alert_dict: dict, video_url: Optional[str] = None
    ) -> Dict[str, bool]:
        """
        Synchronously format and dispatch a single consolidated alert notification
        across all configured channels (Email and SMS).
        """
        subject, body = cls.format_alert_message(alert_dict, video_url=video_url)
        email_sent = cls._send_email_sync(subject, body)
        sms_sent = cls._send_sms_sync(body)
        return {"email": email_sent, "sms": sms_sent}

    @classmethod
    async def send_alert_notification(
        cls, alert_dict: dict, video_url: Optional[str] = None
    ) -> Dict[str, bool]:
        """
        Asynchronously format and send the alert to all configured channels.
        Pushes blocking network I/O into the executor thread pool.
        """
        subject, body = cls.format_alert_message(alert_dict, video_url=video_url)
        loop = asyncio.get_running_loop()

        email_future = loop.run_in_executor(_executor, cls._send_email_sync, subject, body)
        sms_future = loop.run_in_executor(_executor, cls._send_sms_sync, body)

        email_result, sms_result = await asyncio.gather(
            email_future, sms_future, return_exceptions=True
        )
        return {
            "email": email_result is True,
            "sms": sms_result is True,
        }
