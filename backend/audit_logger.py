"""
Media Access Audit Logger — persistent SQLite audit trail for media views,
live streams, webcam sessions, and justified clip downloads.

Guardrail: Audit records store metadata only — never raw video frames
or shopper biometric identifiers.
"""
from __future__ import annotations

import csv
import io
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DEFAULT_AUDIT_DB_PATH = Path(__file__).parent / "audit_logs.db"

ALLOWED_EXPORT_REASONS = (
    "Law Enforcement Request",
    "Internal Loss Prevention Review",
    "Store Safety Incident",
    "Insurance Claim Documentation",
)

AUDIT_CSV_FIELDS = [
    "id",
    "timestamp",
    "operator_email",
    "action",
    "resource_path",
    "client_ip",
    "reason",
    "case_reference",
    "policy_confirmed",
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class MediaAuditLogger:
    """Thread-safe SQLite logger for authenticated media access events."""

    def __init__(self, db_path: Optional[str | Path] = None):
        env_path = os.environ.get("AUDIT_DB_PATH")
        self.db_path = Path(db_path or env_path or DEFAULT_AUDIT_DB_PATH)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS media_audit_logs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT NOT NULL,
                        operator_email TEXT NOT NULL,
                        action TEXT NOT NULL,
                        resource_path TEXT NOT NULL,
                        client_ip TEXT NOT NULL,
                        reason TEXT,
                        case_reference TEXT,
                        policy_confirmed INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON media_audit_logs (timestamp DESC)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_audit_operator ON media_audit_logs (operator_email)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_audit_action ON media_audit_logs (action)"
                )
                conn.commit()

    def log_event(
        self,
        *,
        operator_email: str,
        action: str,
        resource_path: str,
        client_ip: str,
        reason: Optional[str] = None,
        case_reference: Optional[str] = None,
        policy_confirmed: bool = False,
        timestamp: Optional[str] = None,
    ) -> dict:
        """Write an audit record and return the persisted entry.

        Raises on database errors so callers (such as clip downloads) can fail closed.
        """
        ts = timestamp or _utc_now_iso()
        email = (operator_email or "unknown").strip()[:255]
        act = (action or "unknown").strip()[:64]
        resource = (resource_path or "").strip()[:512]
        ip = (client_ip or "unknown").strip()[:128]
        clean_reason = reason.strip()[:255] if reason else None
        clean_case = case_reference.strip()[:128] if case_reference else None
        confirmed_int = 1 if policy_confirmed else 0

        with self._lock:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO media_audit_logs (
                        timestamp,
                        operator_email,
                        action,
                        resource_path,
                        client_ip,
                        reason,
                        case_reference,
                        policy_confirmed
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (ts, email, act, resource, ip, clean_reason, clean_case, confirmed_int),
                )
                conn.commit()
                record_id = cur.lastrowid

        return {
            "id": record_id,
            "timestamp": ts,
            "operator_email": email,
            "action": act,
            "resource_path": resource,
            "client_ip": ip,
            "reason": clean_reason,
            "case_reference": clean_case,
            "policy_confirmed": bool(confirmed_int),
        }

    def query_logs(
        self,
        *,
        operator: Optional[str] = None,
        action: Optional[str] = None,
        limit: int = 200,
    ) -> list[dict]:
        """Return matching audit records ordered newest-first."""
        safe_limit = max(1, min(int(limit), 1000))
        clauses = []
        params: list[object] = []

        if operator and operator.strip():
            clauses.append("LOWER(operator_email) LIKE ?")
            params.append(f"%{operator.strip().lower()}%")
        if action and action.strip() and action.strip().lower() != "all":
            clauses.append("action = ?")
            params.append(action.strip())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, timestamp, operator_email, action, resource_path,
                   client_ip, reason, case_reference, policy_confirmed
            FROM media_audit_logs
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
        """
        params.append(safe_limit)

        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()

        return [
            {
                "id": row["id"],
                "timestamp": row["timestamp"],
                "operator_email": row["operator_email"],
                "action": row["action"],
                "resource_path": row["resource_path"],
                "client_ip": row["client_ip"],
                "reason": row["reason"],
                "case_reference": row["case_reference"],
                "policy_confirmed": bool(row["policy_confirmed"]),
            }
            for row in rows
        ]

    def export_csv(
        self,
        *,
        operator: Optional[str] = None,
        action: Optional[str] = None,
        limit: int = 1000,
    ) -> str:
        """Render filtered audit records as a CSV string."""
        logs = self.query_logs(operator=operator, action=action, limit=limit)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=AUDIT_CSV_FIELDS)
        writer.writeheader()
        for entry in logs:
            writer.writerow(
                {
                    **entry,
                    "reason": entry["reason"] or "",
                    "case_reference": entry["case_reference"] or "",
                    "policy_confirmed": "true" if entry["policy_confirmed"] else "false",
                }
            )
        return buf.getvalue()
