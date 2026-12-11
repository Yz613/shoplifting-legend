"""
Manual smoke script for NotificationService using the synchronous dispatch path
invoked by AlertManager.

Relevant environment variables:
  SMTP_SERVER, SMTP_PORT (587 STARTTLS or 465 SSL), SMTP_SECURITY (auto|starttls|ssl),
  SMTP_USERNAME, SMTP_PASSWORD, ALERT_TARGET_EMAIL,
  TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER, ALERT_TARGET_PHONE,
  PUBLIC_BASE_URL, ALERT_NOTIFY_FALLBACK_SECONDS
"""
import os

try:
    from .notifier import NotificationService
except ImportError:
    from notifier import NotificationService


def test_notifications():
    print("Testing NotificationService synchronous dispatch...")

    fake_alert = {
        "id": "1234-test",
        "person_id": 99,
        "timestamp": 1690000000.0,
        "confidence": 0.895,
        "camera_id": "TEST_CAM_01",
        "description": "Person concealed item (SIMULATED TEST)",
        "archived": False,
    }

    public_base_url = os.environ.get("PUBLIC_BASE_URL", "").strip().rstrip("/")
    if public_base_url.lower().startswith(("http://", "https://")):
        fake_video_url = f"{public_base_url}/alerts/fake_evidence_123.mp4"
    else:
        fake_video_url = None

    # Force credentials explicitly for local testing if not using .env:
    # os.environ["SMTP_SERVER"] = "smtp.gmail.com"
    # os.environ["SMTP_PORT"] = "587"
    # os.environ["SMTP_SECURITY"] = "auto"
    # os.environ["SMTP_USERNAME"] = "..."
    # os.environ["SMTP_PASSWORD"] = "..."
    # os.environ["ALERT_TARGET_EMAIL"] = "..."
    # os.environ["PUBLIC_BASE_URL"] = "https://sentry.example.com"
    # os.environ["ALERT_NOTIFY_FALLBACK_SECONDS"] = "15"

    print("Dispatching synchronous notifications (AlertManager path)...")
    results = NotificationService.send_alert_notification_sync(fake_alert, fake_video_url)
    print(f"Dispatch complete: {results}. Check your logs/inbox.")


if __name__ == "__main__":
    test_notifications()
