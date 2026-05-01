import json
import sqlite3
from pathlib import Path


def get_connection(db_path):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path):
    conn = get_connection(db_path)
    schema_path = Path(__file__).with_name("schema.sql")
    with schema_path.open("r", encoding="utf-8") as handle:
        conn.executescript(handle.read())
    conn.commit()
    return conn


def row_to_dict(row):
    return dict(row) if row is not None else None


def insert_alert(conn, alert):
    payload = json.dumps(alert.get("payload") or {}, default=str)
    cursor = conn.execute(
        """
        INSERT INTO alerts (
            tier, alert_type, camera_id, track_id, description,
            evidence_path, evidence_hash, tx_hash, polygonscan_url, payload_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            alert["tier"],
            alert["alert_type"],
            alert.get("camera_id", "CAM-01"),
            alert.get("track_id"),
            alert.get("description"),
            alert.get("evidence_path"),
            alert.get("evidence_hash"),
            alert.get("tx_hash"),
            alert.get("polygonscan_url"),
            payload,
        ),
    )
    conn.commit()
    return cursor.lastrowid


def list_alerts(conn, limit=50):
    rows = conn.execute(
        "SELECT * FROM alerts ORDER BY id DESC LIMIT ?",
        (int(limit),),
    ).fetchall()
    return [row_to_dict(row) for row in rows]


def upsert_person(conn, track_id, camera_id="CAM-01", risk_score="LOW", entry_count=0, exit_count=0):
    conn.execute(
        """
        INSERT INTO persons (track_id, camera_id, last_seen, risk_score, entry_count, exit_count)
        VALUES (?, ?, CURRENT_TIMESTAMP, ?, ?, ?)
        ON CONFLICT(track_id, camera_id) DO UPDATE SET
            last_seen = CURRENT_TIMESTAMP,
            risk_score = excluded.risk_score,
            entry_count = excluded.entry_count,
            exit_count = excluded.exit_count
        """,
        (track_id, camera_id, risk_score, entry_count, exit_count),
    )
    conn.commit()


def upsert_risk_score(conn, track_id, camera_id, score, tier, trend="stable"):
    conn.execute(
        """
        INSERT INTO risk_scores (track_id, camera_id, score, tier, trend, updated_at)
        VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(track_id, camera_id) DO UPDATE SET
            score = excluded.score,
            tier = excluded.tier,
            trend = excluded.trend,
            updated_at = CURRENT_TIMESTAMP
        """,
        (track_id, camera_id, int(score), tier, trend),
    )
    conn.commit()


def list_risk_scores(conn):
    rows = conn.execute("SELECT * FROM risk_scores ORDER BY score DESC").fetchall()
    return [row_to_dict(row) for row in rows]


def save_control(conn, key, value):
    conn.execute(
        """
        INSERT INTO controls (key, value_json, updated_at)
        VALUES (?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(key) DO UPDATE SET
            value_json = excluded.value_json,
            updated_at = CURRENT_TIMESTAMP
        """,
        (key, json.dumps(value)),
    )
    conn.commit()
