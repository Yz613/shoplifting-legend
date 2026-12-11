"""
Persistent multi-zone store — atomic local JSON storage for privacy exclusion
and merchandise shelf polygons.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

VALID_ZONE_TYPES = ("exclusion", "merchandise")
MAX_ZONE_NAME_LENGTH = 80
DEFAULT_ZONES_PATH = Path(__file__).parent / "zones.json"


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def sanitize_zone_name(name: Any, zone_type: str, fallback_index: int = 1) -> str:
    raw = str(name).strip() if name is not None else ""
    # Strip control characters and collapse internal whitespace to single spaces
    cleaned = "".join(ch if ch.isprintable() else " " for ch in raw)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        prefix = "Privacy Mask" if zone_type == "exclusion" else "Shelf Zone"
        return f"{prefix} {fallback_index}"
    return cleaned[:MAX_ZONE_NAME_LENGTH]


def normalize_zone_points(points: Any) -> list[dict[str, float]]:
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError("A zone polygon must contain at least 3 points.")

    normalized: list[dict[str, float]] = []
    for idx, pt in enumerate(points):
        if not isinstance(pt, dict) or "x" not in pt or "y" not in pt:
            raise ValueError(f"Point at index {idx} must be an object with 'x' and 'y'.")
        try:
            x = float(pt["x"])
            y = float(pt["y"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Point at index {idx} has non-numeric coordinates.") from exc
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Point at index {idx} must have finite coordinates.")
        normalized.append({"x": round(_clamp01(x), 6), "y": round(_clamp01(y), 6)})

    return normalized


def normalize_zone_record(raw: dict[str, Any], fallback_index: int = 1) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Zone definition must be a JSON object.")

    zone_type = str(raw.get("type", "merchandise")).strip().lower()
    if zone_type not in VALID_ZONE_TYPES:
        raise ValueError(f"Invalid zone type {zone_type!r}. Must be one of {VALID_ZONE_TYPES}.")

    raw_points = raw.get("points")
    points = normalize_zone_points(raw_points)

    raw_id = raw.get("id")
    zone_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else str(uuid.uuid4())

    enabled = bool(raw.get("enabled", True))
    name = sanitize_zone_name(raw.get("name"), zone_type, fallback_index=fallback_index)

    return {
        "id": zone_id,
        "name": name,
        "type": zone_type,
        "enabled": enabled,
        "points": points,
    }


def parse_create_zone_payload(payload: Any, fallback_index: int = 1) -> dict[str, Any]:
    """Parse either a typed zone payload or a legacy ``{"zone": [...]}`` payload."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    if "points" in payload:
        zone_type = str(payload.get("type", "merchandise")).strip().lower()
        return normalize_zone_record(
            {
                "id": payload.get("id"),
                "name": payload.get("name"),
                "type": zone_type,
                "enabled": payload.get("enabled", True),
                "points": payload.get("points"),
            },
            fallback_index=fallback_index,
        )

    if "zone" in payload:
        return normalize_zone_record(
            {
                "id": payload.get("id"),
                "name": payload.get("name"),
                "type": "merchandise",
                "enabled": payload.get("enabled", True),
                "points": payload.get("zone"),
            },
            fallback_index=fallback_index,
        )

    raise ValueError("Payload must include 'points' (or legacy 'zone') polygon coordinates.")


class ZoneStore:
    """Thread-safe, atomically persisted JSON store for typed surveillance zones."""

    def __init__(self, path: Optional[Path | str] = None):
        self.path = Path(path) if path is not None else DEFAULT_ZONES_PATH
        self._lock = threading.Lock()
        self._zones: list[dict[str, Any]] = []
        self.reload()

    def reload(self) -> list[dict[str, Any]]:
        with self._lock:
            self._zones = self._read_from_disk()
            return [self._clone(z) for z in self._zones]

    def list_zones(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._clone(z) for z in self._zones]

    def add_zone(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            zone = parse_create_zone_payload(payload, fallback_index=len(self._zones) + 1)
            # Ensure unique ID if caller reused one
            existing_ids = {z["id"] for z in self._zones}
            if zone["id"] in existing_ids:
                zone["id"] = str(uuid.uuid4())
            self._zones.append(zone)
            self._write_atomic(self._zones)
            return self._clone(zone)

    def delete_zone(self, zone_id: str) -> bool:
        with self._lock:
            before = len(self._zones)
            self._zones = [z for z in self._zones if z["id"] != zone_id]
            if len(self._zones) == before:
                return False
            self._write_atomic(self._zones)
            return True

    def clear_zones(self) -> int:
        with self._lock:
            removed = len(self._zones)
            self._zones = []
            self._write_atomic(self._zones)
            return removed

    def _read_from_disk(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[ZoneStore] Failed to load {self.path}: {exc} — starting with empty zones.")
            return []

        items = raw.get("zones", []) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return []

        loaded: list[dict[str, Any]] = []
        for idx, item in enumerate(items, start=1):
            try:
                loaded.append(normalize_zone_record(item, fallback_index=idx))
            except ValueError as exc:
                print(f"[ZoneStore] Skipping invalid zone record #{idx}: {exc}")
        return loaded

    def _write_atomic(self, zones: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({"zones": zones}, indent=2)
        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.path.parent),
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp.write(payload)
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp_path = tmp.name
            os.replace(tmp_path, self.path)
            tmp_path = None
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    @staticmethod
    def _clone(zone: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": zone["id"],
            "name": zone["name"],
            "type": zone["type"],
            "enabled": zone["enabled"],
            "points": [{"x": p["x"], "y": p["y"]} for p in zone["points"]],
        }
