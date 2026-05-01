from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2


class LocalIncidentLogger:
    """Small SQLite-backed incident logger for local demos and offline runs."""

    def __init__(self, db_path: str | None = None, evidence_dir: str = "evidence"):
        self.db_path = Path(db_path or os.getenv("SECUREVISTA_DB", "securevista.db"))
        self.evidence_dir = Path(evidence_dir)
        self.lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self.lock:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS incidents (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        camera_id TEXT NOT NULL,
                        incident_type TEXT NOT NULL,
                        tier INTEGER NOT NULL,
                        track_id TEXT,
                        confidence REAL,
                        details TEXT,
                        snapshot_path TEXT,
                        evidence_hash TEXT,
                        acknowledged INTEGER DEFAULT 0,
                        acknowledged_at TEXT,
                        acknowledged_by TEXT
                    );

                    CREATE TABLE IF NOT EXISTS sos_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        camera_id TEXT NOT NULL,
                        track_id TEXT,
                        snapshot_path TEXT,
                        evidence_hash TEXT,
                        resolved INTEGER DEFAULT 0
                    );

                    CREATE TABLE IF NOT EXISTS cameras (
                        id TEXT PRIMARY KEY,
                        name TEXT,
                        source TEXT,
                        status TEXT DEFAULT 'active',
                        last_seen TEXT
                    );

                    CREATE TABLE IF NOT EXISTS system_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        module TEXT NOT NULL,
                        message TEXT NOT NULL
                    );
                    """
                )

    def log_sos(
        self,
        camera_id: str,
        frame=None,
        track_id: int | str | None = None,
    ) -> int:
        snapshot_path, evidence_hash = self._save_snapshot(camera_id, frame, "SILENT_SOS")
        with self.lock:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO sos_events (
                        created_at, camera_id, track_id, snapshot_path, evidence_hash
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        datetime.now().isoformat(timespec="seconds"),
                        camera_id,
                        None if track_id is None else str(track_id),
                        snapshot_path,
                        evidence_hash,
                    ),
                )
                return int(cursor.lastrowid)

    def _save_snapshot(self, camera_id: str, frame, incident_type: str) -> tuple[str | None, str | None]:
        if frame is None:
            return None, None

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        target_dir = self.evidence_dir / camera_id
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"{stamp}_{incident_type}.jpg"

        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            return None, None

        data = buffer.tobytes()
        path.write_bytes(data)
        return str(path), hashlib.sha256(data).hexdigest()

    def log_incident(
        self,
        camera_id: str,
        incident_type: str,
        tier: int,
        frame=None,
        track_id: int | str | None = None,
        confidence: float | None = None,
        details: str | None = None,
    ) -> int:
        snapshot_path, evidence_hash = self._save_snapshot(camera_id, frame, incident_type)
        with self.lock:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO incidents (
                        created_at, camera_id, incident_type, tier, track_id,
                        confidence, details, snapshot_path, evidence_hash
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        datetime.now().isoformat(timespec="seconds"),
                        camera_id,
                        incident_type,
                        tier,
                        None if track_id is None else str(track_id),
                        confidence,
                        details,
                        snapshot_path,
                        evidence_hash,
                    ),
                )
                return int(cursor.lastrowid)

    def acknowledge(self, incident_id: int, guard_name: str = "guard") -> None:
        with self.lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE incidents
                    SET acknowledged=1, acknowledged_at=?, acknowledged_by=?
                    WHERE id=?
                    """,
                    (datetime.now().isoformat(timespec="seconds"), guard_name, incident_id),
                )

    def recent_incidents(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM incidents ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    def system_log(self, module: str, message: str) -> None:
        with self.lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO system_log (created_at, module, message) VALUES (?, ?, ?)",
                    (datetime.now().isoformat(timespec="seconds"), module, message),
                )
