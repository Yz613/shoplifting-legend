"""
Authentication and authorization policy helpers for ShopliftGuard.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping

INSECURE_DEFAULT_SECRET_KEY = "fallback_secret_12345"
DEFAULT_ROLE = "operator"
DEFAULT_ALLOWED_ROLES: frozenset[str] = frozenset({"operator", "admin"})


def _env_bool(value: str | None, default: bool) -> bool:
    if value is None or not value.strip():
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_csv_set(value: str | None, *, strip_leading_at: bool = False) -> frozenset[str]:
    if not value:
        return frozenset()
    items: set[str] = set()
    for raw_item in value.split(","):
        item = raw_item.strip().lower()
        if strip_leading_at:
            item = item.lstrip("@")
        if item:
            items.add(item)
    return frozenset(items)


def normalize_email(email: Any) -> str:
    if not isinstance(email, str):
        return ""
    normalized = email.strip().lower()
    local, sep, domain = normalized.partition("@")
    if not local or not sep or not domain or "@" in domain:
        return ""
    return normalized


@dataclass(frozen=True)
class AuthConfig:
    secret_key: str
    allowed_emails: frozenset[str] = frozenset()
    allowed_domains: frozenset[str] = frozenset()
    session_https_only: bool = True
    allowed_roles: frozenset[str] = DEFAULT_ALLOWED_ROLES

    def is_email_allowed(self, email: Any) -> bool:
        normalized = normalize_email(email)
        if not normalized:
            return False
        # Fail closed when neither allowlist is configured.
        if not self.allowed_emails and not self.allowed_domains:
            return False
        if normalized in self.allowed_emails:
            return True
        domain = normalized.rsplit("@", 1)[1]
        return domain in self.allowed_domains

    def is_role_allowed(self, role: Any) -> bool:
        if not isinstance(role, str):
            return False
        return role.strip().lower() in self.allowed_roles

    def authorize_oidc_userinfo(self, userinfo: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(userinfo, Mapping):
            return None
        if userinfo.get("email_verified") is not True:
            return None
        email = normalize_email(userinfo.get("email"))
        if not self.is_email_allowed(email):
            return None

        session_user = dict(userinfo)
        session_user["email"] = email
        session_user["email_verified"] = True
        session_user["role"] = DEFAULT_ROLE
        return session_user

    def validate_session_user(self, session_user: Any) -> dict[str, Any] | None:
        if not isinstance(session_user, Mapping):
            return None
        if session_user.get("email_verified") is not True:
            return None
        email = normalize_email(session_user.get("email"))
        if not self.is_email_allowed(email):
            return None
        role = session_user.get("role")
        if not self.is_role_allowed(role):
            return None

        validated = dict(session_user)
        validated["email"] = email
        validated["role"] = role.strip().lower()
        return validated


def load_auth_config(env: Mapping[str, str] | None = None) -> AuthConfig:
    source = os.environ if env is None else env
    secret_key = (source.get("SECRET_KEY") or "").strip()
    if not secret_key or secret_key == INSECURE_DEFAULT_SECRET_KEY:
        raise RuntimeError(
            "SECRET_KEY must be configured with a non-default value before starting the server."
        )

    return AuthConfig(
        secret_key=secret_key,
        allowed_emails=_parse_csv_set(source.get("ALLOWED_EMAILS")),
        allowed_domains=_parse_csv_set(source.get("ALLOWED_DOMAINS"), strip_leading_at=True),
        session_https_only=_env_bool(source.get("SESSION_HTTPS_ONLY"), default=True),
    )
