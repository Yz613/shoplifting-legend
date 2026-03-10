import asyncio
from notifier import NotificationService

async def test_notifications():
    print("Testing NotificationService...")
    print("SMTP config:", NotificationService.describe_email_config())
    issues = NotificationService.email_config_issues()
    if issues:
        print("SMTP config issues detected:")
        for issue in issues:
            print(f" - {issue}")
    else:
        print("SMTP config looks valid.")
    
    # Fake Alert Payload
    fake_alert = {
        "id": "1234-test",
        "person_id": 99,
        "timestamp": 1690000000.0,
        "confidence": 0.895,
        "camera_id": "TEST_CAM_01",
        "description": "Person concealed item (SIMULATED TEST)",
        "archived": False
    }
    
    fake_video_url = "https://example.com/alerts/fake_evidence_123.mp4"
    
    # Force credentials explicitly for the test script if you want to run it without .env
    # import os
    # os.environ["TWILIO_ACCOUNT_SID"] = "..."
    # os.environ["TWILIO_AUTH_TOKEN"] = "..."
    # os.environ["TWILIO_FROM_NUMBER"] = "..."
    # os.environ["ALERT_TARGET_PHONE"] = "..."
    # os.environ["SMTP_USERNAME"] = "..."
    # os.environ["SMTP_PASSWORD"] = "..."
    # os.environ["ALERT_TARGET_EMAIL"] = "..."
    
    print("Dispatching asynchronous notifications...")
    await NotificationService.send_alert_notification(fake_alert, fake_video_url)
    print("Dispatch complete. Check your logs/inbox.")

if __name__ == "__main__":
    asyncio.run(test_notifications())
