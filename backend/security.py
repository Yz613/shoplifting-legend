"""
Security configuration, OAuth allowlist/membership authorization, RBAC,
demo auth mode, and safe store-scoped media path validation.
"""

from __future__ import annotations

import json
import os
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional

VALID_ROLES = ("viewer", "operator", "admin")
ROLE_LEVELS = {
    "viewer": 1,
    "operator": 2,
    "admin": 3,
}

DEMO_STORE_ID = "demo-store"
DEMO_USER_EMAIL = "demo@demo-store.local"
DEMO_USER_NAME = "Demo Evaluator"
DEMO_USER_ROLE = "operator"

DISALLOWED_SECRET_KEYS = {
    "fallback_secret_12345",
    "replace_with_a_long_random_secret",
    "changeme",
    "secret",
}
MIN_SECRET_KEY_LENGTH = 32

STORE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    raw = str(value).strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_csv_lower(value: Optional[str]) -> frozenset[str]:
    if not value:
        return frozenset()
    items = [item.strip().lower() for item in value.split(",") if item.strip()]
    return frozenset(items)


def validate_store_id(store_id: str) -> str:
    if not isinstance(store_id, str):
        raise ValueError("store_id must be a string")
    cleaned = store_id.strip()
    if not STORE_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid store_id {store_id!r}: must match {STORE_ID_RE.pattern}"
        )
    return cleaned


def validate_role(role: str) -> str:
    if not isinstance(role, str):
        raise ValueError("role must be a string")
    cleaned = role.strip().lower()
    if cleaned not in ROLE_LEVELS:
        raise ValueError(f"Invalid role {role!r}: must be one of {VALID_ROLES}")
    return cleaned


def has_role(user_role: Optional[str], required_role: str) -> bool:
    if not user_role or required_role not in ROLE_LEVELS:
        return False
    return ROLE_LEVELS.get(user_role.strip().lower(), 0) >= ROLE_LEVELS[required_role]


def _parse_memberships(raw: Optional[str]) -> dict[str, dict[str, str]]:
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"STORE_MEMBERSHIPS must be valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("STORE_MEMBERSHIPS must be a JSON object mapping email or @domain to {store_id, role}")

    normalized: dict[str, dict[str, str]] = {}
    for key, value in parsed.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("STORE_MEMBERSHIPS keys must be non-empty strings")
        if not isinstance(value, dict):
            raise ValueError(f"STORE_MEMBERSHIPS entry for {key!r} must be an object with store_id and role")
        store_id = validate_store_id(str(value.get("store_id", "")))
        role = validate_role(str(value.get("role", "")))
        normalized[key.strip().lower()] = {"store_id": store_id, "role": role}
    return normalized


@dataclass(frozen=True)
class SecurityConfig:
    env: str
    demo_mode: bool
    secret_key: str
    session_https_only: bool
    google_client_id: Optional[str] = None
    google_client_secret: Optional[str] = None
    allowed_emails: frozenset[str] = field(default_factory=frozenset)
    allowed_domains: frozenset[str] = field(default_factory=frozenset)
    store_memberships: dict[str, dict[str, str]] = field(default_factory=dict)
    default_store_id: Optional[str] = None
    default_role: Optional[str] = None


def load_security_config(env_map: Optional[Mapping[str, str]] = None) -> SecurityConfig:
    source = os.environ if env_map is None else env_map

    env_name = (source.get("ENV") or "development").strip().lower()
    demo_mode = _parse_bool(source.get("DEMO_MODE"), default=False)
    google_client_id = (source.get("GOOGLE_CLIENT_ID") or "").strip() or None
    google_client_secret = (source.get("GOOGLE_CLIENT_SECRET") or "").strip() or None

    # Guardrail: never allow DEMO_MODE in production or alongside OAuth credentials.
    if demo_mode:
        if env_name == "production":
            raise RuntimeError(
                "Configuration error: DEMO_MODE='true' cannot be combined with ENV='production'."
            )
        if google_client_id or google_client_secret:
            raise RuntimeError(
                "Configuration error: DEMO_MODE='true' cannot be combined with configured "
                "GOOGLE_CLIENT_ID or GOOGLE_CLIENT_SECRET."
            )

    raw_secret = (source.get("SECRET_KEY") or "").strip()
    if raw_secret in DISALLOWED_SECRET_KEYS:
        raise RuntimeError(
            "Configuration error: SECRET_KEY uses a disallowed weak/default value. "
            "Provide a strong random SECRET_KEY (at least 32 characters)."
        )

    if demo_mode:
        secret_key = raw_secret or secrets.token_urlsafe(32)
    else:
        if not raw_secret:
            raise RuntimeError(
                "Configuration error: SECRET_KEY is required when DEMO_MODE is disabled. "
                "Generate one with `python -c \"import secrets; print(secrets.token_urlsafe(32))\"`."
            )
        if len(raw_secret) < MIN_SECRET_KEY_LENGTH:
            raise RuntimeError(
                f"Configuration error: SECRET_KEY must be at least {MIN_SECRET_KEY_LENGTH} characters "
                "when DEMO_MODE is disabled."
            )
        secret_key = raw_secret

    https_only_raw = source.get("SESSION_HTTPS_ONLY")
    if https_only_raw is not None and str(https_only_raw).strip() != "":
        session_https_only = _parse_bool(https_only_raw, default=(env_name == "production"))
    else:
        session_https_only = env_name == "production"

    allowed_emails = _parse_csv_lower(source.get("OAUTH_ALLOWED_EMAILS"))
    allowed_domains = frozenset(
        d.lstrip("@") for d in _parse_csv_lower(source.get("OAUTH_ALLOWED_DOMAINS"))
    )
    store_memberships = _parse_memberships(source.get("STORE_MEMBERSHIPS"))

    default_store_raw = (source.get("DEFAULT_STORE_ID") or "").strip()
    default_role_raw = (source.get("DEFAULT_ROLE") or "").strip()
    default_store_id = validate_store_id(default_store_raw) if default_store_raw else None
    default_role = validate_role(default_role_raw) if default_role_raw else None

    return SecurityConfig(
        env=env_name,
        demo_mode=demo_mode,
        secret_key=secret_key,
        session_https_only=session_https_only,
        google_client_id=google_client_id,
        google_client_secret=google_client_secret,
        allowed_emails=allowed_emails,
        allowed_domains=allowed_domains,
        store_memberships=store_memberships,
        default_store_id=default_store_id,
        default_role=default_role,
    )


def build_demo_user() -> dict[str, str]:
    return {
        "email": DEMO_USER_EMAIL,
        "name": DEMO_USER_NAME,
        "picture": "",
        "store_id": DEMO_STORE_ID,
        "role": DEMO_USER_ROLE,
        "auth_mode": "demo",
    }


def authorize_oauth_user(
    userinfo: Optional[Mapping[str, object]],
    config: SecurityConfig,
) -> Optional[dict[str, str]]:
    """
    Validate Google OAuth userinfo against the configured allowlist and store membership map.
    Returns a normalized session user dict with `store_id` and `role`, or None if rejected.
    """
    if not userinfo or not isinstance(userinfo, Mapping):
        return None

    email_raw = userinfo.get("email")
    if not isinstance(email_raw, str) or "@" not in email_raw:
        return None

    email = email_raw.strip().lower()
    if userinfo.get("email_verified") is False:
        return None

    domain = email.rsplit("@", 1)[1]

    # If an explicit email or domain allowlist is configured, the user must match it.
    has_allowlist = bool(config.allowed_emails or config.allowed_domains)
    if has_allowlist:
        if email not in config.allowed_emails and domain not in config.allowed_domains:
            return None

    # Resolve store membership (exact email takes precedence over @domain entry).
    membership = config.store_memberships.get(email) or config.store_memberships.get(f"@{domain}")

    if membership is None:
        # Only fall back to DEFAULT_STORE_ID / DEFAULT_ROLE if an explicit allowlist matched
        # AND both defaults were explicitly configured.
        if has_allowlist and config.default_store_id and config.default_role:
            membership = {
                "store_id": config.default_store_id,
                "role": config.default_role,
            }
        else:
            return None

    try:
        store_id = validate_store_id(membership["store_id"])
        role = validate_role(membership["role"])
    except ValueError:
        return None

    return {
        "email": email,
        "name": str(userinfo.get("name") or ""),
        "picture": str(userinfo.get("picture") or ""),
        "store_id": store_id,
        "role": role,
        "auth_mode": "oauth",
    }


def sanitize_upload_filename(filename: Optional[str]) -> str:
    if not filename:
        return "upload.mp4"
    # Strip any directory components (both POSIX and Windows separators).
    base = filename.replace("\\", "/").rsplit("/", 1)[-1]
    safe = "".join(c for c in base if c.isalnum() or c in "._- ").strip(" .")
    if not safe or safe in {".", ".."} or ".." in safe:
        return "upload.mp4"
    return safe


def resolve_store_media_path(base_dir: Path, filename: str) -> Path:
    """
    Validate and resolve `filename` strictly inside `base_dir`.
    Raises ValueError on any traversal, nested path, absolute path, or symlink escape.
    """
    if not filename or not isinstance(filename, str):
        raise ValueError("Invalid filename")
    if "\x00" in filename or "/" in filename or "\\" in filename:
        raise ValueError("Invalid filename")
    if filename in {".", ".."} or ".." in filename:
        raise ValueError("Invalid filename")
    if Path(filename).is_absolute():
        raise ValueError("Absolute paths are not allowed")

    base_resolved = base_dir.resolve()
    candidate = base_resolved / filename

    if candidate.is_symlink():
        raise ValueError("Symlinks are not allowed")

    target_resolved = candidate.resolve()
    try:
        target_resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError("Path escapes store media directory") from exc

    if target_resolved == base_resolved or target_resolved.parent != base_resolved:
        raise ValueError("Path must be a direct file inside the store media directory")

    return target_resolved
