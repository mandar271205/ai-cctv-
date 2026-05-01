CREATE TABLE IF NOT EXISTS persons (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id    INTEGER NOT NULL,
    camera_id   TEXT DEFAULT 'CAM-01',
    first_seen  DATETIME DEFAULT CURRENT_TIMESTAMP,
    last_seen   DATETIME,
    risk_score  TEXT DEFAULT 'LOW',
    entry_count INTEGER DEFAULT 0,
    exit_count  INTEGER DEFAULT 0,
    UNIQUE(track_id, camera_id)
);

CREATE TABLE IF NOT EXISTS alerts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       DATETIME DEFAULT CURRENT_TIMESTAMP,
    tier            INTEGER NOT NULL,
    alert_type      TEXT NOT NULL,
    camera_id       TEXT DEFAULT 'CAM-01',
    track_id        INTEGER,
    description     TEXT,
    evidence_path   TEXT,
    evidence_hash   TEXT,
    tx_hash         TEXT,
    polygonscan_url TEXT,
    payload_json    TEXT
);

CREATE TABLE IF NOT EXISTS risk_scores (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id    INTEGER NOT NULL,
    camera_id   TEXT DEFAULT 'CAM-01',
    score       INTEGER DEFAULT 0,
    tier        TEXT DEFAULT 'LOW',
    trend       TEXT DEFAULT 'stable',
    updated_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(track_id, camera_id)
);

CREATE TABLE IF NOT EXISTS camera_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   DATETIME DEFAULT CURRENT_TIMESTAMP,
    camera_id   TEXT DEFAULT 'CAM-01',
    event_type  TEXT NOT NULL,
    payload_json TEXT
);

CREATE TABLE IF NOT EXISTS controls (
    key        TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
);
