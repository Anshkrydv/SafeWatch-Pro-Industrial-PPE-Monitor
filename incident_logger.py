"""
Incident Logger Module
Persists safety incidents to SQLite with full query / export support.
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import Optional, List, Dict
import pandas as pd
from config import CONFIG


_SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp           TEXT    NOT NULL,
    level               TEXT    NOT NULL,
    violation_type      TEXT    NOT NULL,
    message             TEXT    NOT NULL,
    persons_detected    INTEGER DEFAULT 0,
    violations_detected INTEGER DEFAULT 0,
    compliance_rate     REAL    DEFAULT 100.0,
    zone                TEXT    DEFAULT 'Zone A',
    camera_id           TEXT    DEFAULT 'CAM-01',
    acknowledged        INTEGER DEFAULT 0,
    meta_json           TEXT
);

CREATE INDEX IF NOT EXISTS idx_level     ON incidents(level);
CREATE INDEX IF NOT EXISTS idx_type      ON incidents(violation_type);
CREATE INDEX IF NOT EXISTS idx_timestamp ON incidents(timestamp);
"""


class IncidentLogger:
    """
    SQLite-backed logger for PPE safety incidents.

    Features:
    - Thread-safe writes via check_same_thread=False
    - Structured metadata stored as JSON column
    - Pandas-ready export
    - Auto-purge of incidents older than retention window
    """

    def __init__(
        self,
        db_path: str = CONFIG["DB_PATH"],
        retention_hours: int = CONFIG["INCIDENT_RETENTION_HOURS"],
    ):
        self.db_path         = db_path
        self.retention_hours = retention_hours
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else ".", exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    # ── Write ────────────────────────────────────────────────────────────────
    def log_incident(
        self,
        alert:      dict,
        detections: dict,
        zone:       str  = "Zone A",
        camera_id:  str  = "CAM-01",
    ) -> int:
        """
        Persist an incident to the database.

        Returns the new row ID.
        """
        persons    = detections.get("persons",    [])
        violations = detections.get("violations", [])
        compliant  = len(persons) - len(violations)
        rate       = (compliant / len(persons) * 100) if persons else 100.0

        meta = {
            "consecutive_count": alert.get("consecutive_count", 1),
            "persons_in_frame":  len(persons),
            "violation_types":   alert.get("violation_types", [alert["violation_type"]]),
        }

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO incidents
                    (timestamp, level, violation_type, message,
                     persons_detected, violations_detected, compliance_rate,
                     zone, camera_id, acknowledged, meta_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    alert["level"],
                    alert["violation_type"],
                    alert["message"],
                    len(persons),
                    len(violations),
                    round(rate, 1),
                    zone,
                    camera_id,
                    0,
                    json.dumps(meta),
                ),
            )
            return cur.lastrowid

    # ── Read ─────────────────────────────────────────────────────────────────
    def get_incidents(
        self,
        level:          Optional[str] = None,
        violation_type: Optional[str] = None,
        limit:          int           = 500,
        since_hours:    int           = 24,
    ) -> List[Dict]:
        """Return incidents as a list of dicts (most recent first)."""
        query  = "SELECT * FROM incidents WHERE 1=1"
        params = []

        if level:
            query  += " AND level = ?"
            params.append(level)
        if violation_type:
            query  += " AND violation_type = ?"
            params.append(violation_type)

        query += f" ORDER BY id DESC LIMIT {int(limit)}"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_incidents_df(self, **kwargs) -> pd.DataFrame:
        """Return incidents as a Pandas DataFrame."""
        rows = self.get_incidents(**kwargs)
        if not rows:
            return pd.DataFrame(columns=[
                "timestamp", "level", "violation_type", "message",
                "persons_detected", "violations_detected",
                "compliance_rate", "zone", "camera_id", "acknowledged",
            ])
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        return df[[
            "timestamp", "level", "violation_type", "message",
            "persons_detected", "violations_detected",
            "compliance_rate", "zone", "camera_id", "acknowledged",
        ]]

    def get_stats(self) -> dict:
        """Aggregate statistics for the current session."""
        with self._connect() as conn:
            total     = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
            critical  = conn.execute(
                "SELECT COUNT(*) FROM incidents WHERE level='CRITICAL'"
            ).fetchone()[0]
            avg_comp  = conn.execute(
                "SELECT AVG(compliance_rate) FROM incidents"
            ).fetchone()[0] or 100.0
            top_type  = conn.execute(
                "SELECT violation_type, COUNT(*) c FROM incidents "
                "GROUP BY violation_type ORDER BY c DESC LIMIT 1"
            ).fetchone()

        return {
            "total":           total,
            "critical":        critical,
            "avg_compliance":  round(avg_comp, 1),
            "top_violation":   top_type[0] if top_type else "—",
        }

    # ── Acknowledge ──────────────────────────────────────────────────────────
    def acknowledge(self, incident_id: int) -> bool:
        with self._connect() as conn:
            conn.execute(
                "UPDATE incidents SET acknowledged=1 WHERE id=?", (incident_id,)
            )
        return True

    # ── Purge / Clear ────────────────────────────────────────────────────────
    def purge_old(self):
        """Delete incidents older than retention window."""
        cutoff = (datetime.now() - pd.Timedelta(hours=self.retention_hours)).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM incidents WHERE timestamp < ?", (cutoff,))

    def clear(self):
        """Delete ALL incidents (for session reset)."""
        with self._connect() as conn:
            conn.execute("DELETE FROM incidents")

    # ── Export ───────────────────────────────────────────────────────────────
    def export_csv(self, path: str):
        df = self.get_incidents_df()
        df.to_csv(path, index=False)
        return path

    def export_json(self, path: str):
        rows = self.get_incidents()
        with open(path, "w") as f:
            json.dump(rows, f, indent=2, default=str)
        return path
