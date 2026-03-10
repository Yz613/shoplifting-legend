import app as webapp
from conftest import seed_alert


def test_health_is_public(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_dashboard_redirects_when_unauthenticated(client):
    response = client.get("/", follow_redirects=False)

    assert response.status_code in {302, 307}
    assert response.headers["location"] == "/login"


def test_alert_routes_require_auth(client):
    response = client.get("/api/alerts")

    assert response.status_code == 401
    assert response.json()["detail"] == "Not authenticated"


def test_history_archive_and_clear_flow(auth_client):
    first = seed_alert(person_id=1)
    second = seed_alert(person_id=2)

    history = auth_client.get("/api/alerts/history")
    assert history.status_code == 200
    payload = history.json()
    assert payload["total"] == 2
    assert len(payload["alerts"]) == 2

    archive_response = auth_client.post(f"/api/alerts/{first.id}/archive")
    assert archive_response.status_code == 200
    assert archive_response.json() == {"archived": True}

    history_after_archive = auth_client.get("/api/alerts/history").json()["alerts"]
    archived_ids = {
        alert["id"] for alert in history_after_archive if alert["archived"] is True
    }
    assert first.id in archived_ids
    assert second.id not in archived_ids

    clear_response = auth_client.post("/api/alerts/clear")
    assert clear_response.status_code == 200
    assert clear_response.json() == {"archived": 1}

    history_after_clear = auth_client.get("/api/alerts/history").json()["alerts"]
    assert all(alert["archived"] is True for alert in history_after_clear)

    recent = auth_client.get("/api/alerts").json()
    assert recent["total"] == 2
    assert recent["alerts"] == []


def test_stats_endpoint_reports_idle_defaults(auth_client):
    response = auth_client.get("/api/stats")

    assert response.status_code == 200
    assert response.json() == {
        "fps": 0,
        "active_persons": 0,
        "total_alerts": 0,
        "frame_count": 0,
        "source": "WAITING",
        "running": False,
    }
