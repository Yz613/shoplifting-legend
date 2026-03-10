import importlib
import smtplib
import sys


def reload_notifier(monkeypatch, **env):
    keys = {
        "SMTP_SERVER",
        "SMTP_PORT",
        "SMTP_SECURITY",
        "SMTP_USERNAME",
        "SMTP_PASSWORD",
        "ALERT_TARGET_EMAIL",
    }
    for key in keys:
        if key in env:
            monkeypatch.setenv(key, str(env[key]))
        else:
            monkeypatch.delenv(key, raising=False)

    if "notifier" in sys.modules:
        return importlib.reload(sys.modules["notifier"])

    import notifier

    return importlib.reload(notifier)


def test_email_config_issues_for_incomplete_setup(monkeypatch):
    notifier = reload_notifier(
        monkeypatch,
        SMTP_SERVER="smtp.example.com",
        SMTP_PORT="465",
        SMTP_SECURITY="auto",
        SMTP_USERNAME="mailer@example.com",
    )

    issues = notifier.NotificationService.email_config_issues()

    assert issues
    assert "Incomplete SMTP configuration." in issues[0]


def test_send_email_uses_ssl_for_port_465(monkeypatch):
    notifier = reload_notifier(
        monkeypatch,
        SMTP_SERVER="smtp.example.com",
        SMTP_PORT="465",
        SMTP_SECURITY="auto",
        SMTP_USERNAME="mailer@example.com",
        SMTP_PASSWORD="secret",
        ALERT_TARGET_EMAIL="target@example.com",
    )

    events = {"ssl": False, "login": False, "send": False}

    class DummySMTPSSL:
        def __init__(self, host, port, timeout):
            assert host == "smtp.example.com"
            assert port == 465
            assert timeout == 20

        def __enter__(self):
            events["ssl"] = True
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def login(self, username, password):
            events["login"] = (username, password) == (
                "mailer@example.com",
                "secret",
            )

        def send_message(self, msg):
            events["send"] = msg["To"] == "target@example.com"

    def fail_smtp(*args, **kwargs):
        raise AssertionError("SMTP should not be used for implicit SSL")

    monkeypatch.setattr(notifier.smtplib, "SMTP_SSL", DummySMTPSSL)
    monkeypatch.setattr(notifier.smtplib, "SMTP", fail_smtp)

    assert notifier.NotificationService._send_email_sync("subject", "body") is True
    assert events == {"ssl": True, "login": True, "send": True}


def test_send_email_uses_starttls_for_port_587(monkeypatch):
    notifier = reload_notifier(
        monkeypatch,
        SMTP_SERVER="smtp.example.com",
        SMTP_PORT="587",
        SMTP_SECURITY="auto",
        SMTP_USERNAME="mailer@example.com",
        SMTP_PASSWORD="secret",
        ALERT_TARGET_EMAIL="target@example.com",
    )

    events = {
        "smtp": False,
        "ehlo": 0,
        "starttls": False,
        "login": False,
        "send": False,
    }

    class DummySMTP:
        def __init__(self, host, port, timeout):
            assert host == "smtp.example.com"
            assert port == 587
            assert timeout == 20

        def __enter__(self):
            events["smtp"] = True
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def ehlo(self):
            events["ehlo"] += 1

        def starttls(self):
            events["starttls"] = True

        def login(self, username, password):
            events["login"] = (username, password) == (
                "mailer@example.com",
                "secret",
            )

        def send_message(self, msg):
            events["send"] = msg["To"] == "target@example.com"

    def fail_smtp_ssl(*args, **kwargs):
        raise AssertionError("SMTP_SSL should not be used for STARTTLS")

    monkeypatch.setattr(notifier.smtplib, "SMTP", DummySMTP)
    monkeypatch.setattr(notifier.smtplib, "SMTP_SSL", fail_smtp_ssl)

    assert notifier.NotificationService._send_email_sync("subject", "body") is True
    assert events["smtp"] is True
    assert events["ehlo"] == 2
    assert events["starttls"] is True
    assert events["login"] is True
    assert events["send"] is True


def test_invalid_explicit_security_is_reported(monkeypatch):
    notifier = reload_notifier(
        monkeypatch,
        SMTP_PORT="465",
        SMTP_SECURITY="bogus",
        SMTP_USERNAME="mailer@example.com",
        SMTP_PASSWORD="secret",
        ALERT_TARGET_EMAIL="target@example.com",
    )

    issues = notifier.NotificationService.email_config_issues()

    assert issues == ["SMTP_SECURITY must be one of auto, ssl, starttls, plain."]
