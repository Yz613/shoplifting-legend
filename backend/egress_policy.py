"""
Egress Allowlist & Content-Security-Policy configuration for remote GPU routing.

Restricts dashboard API/WebSocket connections to server-approved hosts and removes
wildcard tunnel hosts (*.loca.lt) from the default CSP unless explicitly enabled
for development via ALLOW_DEV_TUNNEL_HOSTS=true.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Optional
from urllib.parse import urlparse

DEFAULT_ALLOWED_HOSTS = ("localhost:8000", "127.0.0.1:8000")
DEFAULT_APPROVAL_CONTACT = "security@retailops.local"
LOOPBACK_HOSTNAMES = {"localhost", "127.0.0.1", "::1"}


def _env_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_host_entry(raw: str) -> str:
    item = raw.strip().lower()
    if not item:
        return ""
    if "://" in item:
        parsed = urlparse(item)
        return (parsed.netloc or "").strip().lower()
    return item.split("/")[0].strip().lower()


@dataclass(frozen=True)
class EgressPolicy:
    allowed_hosts: tuple[str, ...]
    allow_dev_tunnels: bool = False
    approval_contact: str = DEFAULT_APPROVAL_CONTACT

    def as_dict(self) -> dict:
        return {
            "allowed_hosts": list(self.allowed_hosts),
            "allow_dev_tunnels": self.allow_dev_tunnels,
            "approval_contact": self.approval_contact,
            "warning_message": (
                "Connecting to a remote GPU host transmits live store camera feeds "
                "and shopper video frames outside this local server. Only connect to "
                "IT-approved endpoints."
            ),
        }

    def _is_host_allowed(self, netloc: str, hostname: str) -> bool:
        netloc_l = netloc.lower()
        hostname_l = hostname.lower()

        for entry in self.allowed_hosts:
            if entry == netloc_l or entry == hostname_l:
                return True
            if entry.startswith("*.") and hostname_l.endswith(entry[1:]) and len(hostname_l) > len(entry) - 1:
                return True

        if self.allow_dev_tunnels and hostname_l.endswith(".loca.lt") and len(hostname_l) > len(".loca.lt"):
            return True

        return False

    def validate_url(self, raw_url: str, *, same_origin_host: Optional[str] = None) -> dict:
        """Validate a candidate remote API URL against the server allowlist."""
        candidate = (raw_url or "").strip().rstrip("/")
        if not candidate:
            return {
                "allowed": False,
                "error": "Please enter a remote GPU server URL.",
                "approval_instructions": self._approval_instructions(),
            }

        parsed = urlparse(candidate)
        scheme = (parsed.scheme or "").lower()
        hostname = (parsed.hostname or "").lower()
        netloc = (parsed.netloc or "").lower()

        if scheme not in {"http", "https"} or not hostname or not netloc:
            return {
                "allowed": False,
                "error": "Invalid URL. Enter a full https:// (or local http://) host URL.",
                "approval_instructions": self._approval_instructions(),
            }

        if parsed.username or parsed.password:
            return {
                "allowed": False,
                "error": "Embedded credentials in remote endpoint URLs are not permitted.",
                "approval_instructions": self._approval_instructions(),
            }

        if parsed.query or parsed.fragment or (parsed.path and parsed.path != "/"):
            return {
                "allowed": False,
                "error": "Remote endpoint URL must be an origin (scheme + host[:port]) without path or query parameters.",
                "approval_instructions": self._approval_instructions(),
            }

        # Require HTTPS for non-loopback hosts.
        if scheme == "http" and hostname not in LOOPBACK_HOSTNAMES:
            return {
                "allowed": False,
                "error": f"Remote host '{netloc}' must use https:// for encrypted video transport.",
                "approval_instructions": self._approval_instructions(),
            }

        same_origin_norm = _normalize_host_entry(same_origin_host) if same_origin_host else ""
        is_same_origin = bool(same_origin_norm and netloc == same_origin_norm)

        if not is_same_origin and not self._is_host_allowed(netloc, hostname):
            return {
                "allowed": False,
                "host": netloc,
                "error": f"Host '{netloc}' is not in the server-approved remote GPU allowlist.",
                "approval_instructions": self._approval_instructions(netloc),
            }

        normalized_url = f"{scheme}://{netloc}"
        return {
            "allowed": True,
            "host": netloc,
            "normalized_url": normalized_url,
            "is_local": hostname in LOOPBACK_HOSTNAMES or is_same_origin,
        }

    def _approval_instructions(self, host: Optional[str] = None) -> str:
        target = f" for '{host}'" if host else ""
        return (
            f"To request egress approval{target}, contact {self.approval_contact} "
            "and ask an administrator to add the host to ALLOWED_REMOTE_API_HOSTS "
            "on the server."
        )


def load_egress_policy(env: Optional[Mapping[str, str]] = None) -> EgressPolicy:
    source = env if env is not None else os.environ
    raw_hosts = source.get("ALLOWED_REMOTE_API_HOSTS", "")
    parsed_hosts: list[str] = []

    if raw_hosts.strip():
        for part in raw_hosts.split(","):
            norm = _normalize_host_entry(part)
            if norm and norm not in parsed_hosts:
                parsed_hosts.append(norm)

    # Always keep default local development endpoints unless explicitly overridden with them included.
    for default_host in DEFAULT_ALLOWED_HOSTS:
        if default_host not in parsed_hosts:
            parsed_hosts.append(default_host)

    allow_dev_tunnels = _env_bool(source.get("ALLOW_DEV_TUNNEL_HOSTS"), default=False)
    approval_contact = (source.get("EGRESS_APPROVAL_CONTACT") or DEFAULT_APPROVAL_CONTACT).strip()

    return EgressPolicy(
        allowed_hosts=tuple(parsed_hosts),
        allow_dev_tunnels=allow_dev_tunnels,
        approval_contact=approval_contact,
    )


def build_csp_header(policy: Optional[EgressPolicy] = None) -> str:
    """Build Content-Security-Policy without wildcard *.loca.lt tunnels by default."""
    active_policy = policy or load_egress_policy()
    connect_sources = ["'self'", "ws:", "wss:", "http://localhost:8000", "http://127.0.0.1:8000"]
    img_sources = ["'self'", "data:", "blob:", "https://lh3.googleusercontent.com", "http://localhost:8000", "http://127.0.0.1:8000"]
    media_sources = ["'self'", "blob:", "https://*.supabase.co", "http://localhost:8000", "http://127.0.0.1:8000"]

    for host in active_policy.allowed_hosts:
        hostname = host.split(":")[0]
        if hostname in LOOPBACK_HOSTNAMES:
            for proto in ("http", "ws"):
                origin = f"{proto}://{host}"
                if origin not in connect_sources:
                    connect_sources.append(origin)
            http_origin = f"http://{host}"
            if http_origin not in img_sources:
                img_sources.append(http_origin)
            if http_origin not in media_sources:
                media_sources.append(http_origin)
        else:
            for proto in ("https", "wss"):
                origin = f"{proto}://{host}"
                if origin not in connect_sources:
                    connect_sources.append(origin)
            https_origin = f"https://{host}"
            if https_origin not in img_sources:
                img_sources.append(https_origin)
            if https_origin not in media_sources:
                media_sources.append(https_origin)

    if active_policy.allow_dev_tunnels:
        connect_sources.extend(["https://*.loca.lt", "wss://*.loca.lt"])
        img_sources.append("https://*.loca.lt")
        media_sources.append("https://*.loca.lt")

    connect_src = " ".join(connect_sources)
    img_src = " ".join(img_sources)
    media_src = " ".join(media_sources)
    return (
        "default-src 'self' ws: wss: localhost:8000; "
        "script-src 'self' 'unsafe-inline' 'unsafe-eval' https://cdn.tailwindcss.com https://cdnjs.cloudflare.com; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        f"img-src {img_src}; "
        f"connect-src {connect_src}; "
        f"media-src {media_src};"
    )
