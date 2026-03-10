import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import app as webapp
from alert_manager import Alert


def reset_app_state():
    webapp.app.dependency_overrides.clear()
    webapp.alert_manager._alerts.clear()
    webapp.alert_manager._total_count = 0
    webapp.alert_manager._last_alert_time.clear()
    webapp.current_source_label = "WAITING"
    webapp.current_custom_zone = None
    webapp.detector = None
    webapp.detector_thread = None


def seed_alert(person_id: int = 1, archived: bool = False) -> Alert:
    alert = Alert(
        id=f"alert-{person_id}-{int(time.time() * 1000)}",
        person_id=person_id,
        timestamp=time.time(),
        confidence=0.9,
        camera_id="TEST-CAM",
        description="Synthetic test alert",
        archived=archived,
    )
    webapp.alert_manager._alerts.appendleft(alert)
    webapp.alert_manager._total_count += 1
    return alert


@pytest.fixture(autouse=True)
def clean_state():
    reset_app_state()
    yield
    reset_app_state()


@pytest.fixture
def client():
    with TestClient(webapp.app) as test_client:
        yield test_client


@pytest.fixture
def auth_client():
    webapp.app.dependency_overrides[webapp.require_auth] = (
        lambda request=None: {"email": "tester@example.com"}
    )
    with TestClient(webapp.app) as test_client:
        yield test_client
