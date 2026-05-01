# SecureVista NOVA

Unified backend for SecureVista.

## Run

```powershell
python app_nova.py
```

Open:

```text
http://127.0.0.1:7861
```

Use `NOVA_PORT` to run on another port.

## Folder Structure

```text
securevista_nova/
├── app_nova.py              # Flask APIs + dashboard shell
├── config.py                # Config loader
├── blockchain/              # Offline-safe blockchain/evidence hooks
├── db/                      # SQLite schema + queries
├── detectors/               # Person, weapon, pose, fire, smoke, etc.
├── docs/                    # Notes/PRDs
├── evidence/                # Runtime alert snapshots
├── nightwatch/              # Night/IR/shadow motion
└── pipeline/
    ├── alert_bus.py         # Alert tiers, evidence, DB, WhatsApp
    ├── frame_router.py      # Single-frame orchestrator
    ├── model_registry.py    # Lazy model load/unload manager
    ├── risk_engine.py       # Risk scoring
    └── whatsapp_alerts.py   # Async pywhatkit sender
```

## Model Registry

Models load only when needed:

- `person`: required, lazy-loaded on pipeline start
- `pose`: `CODEX/yolov8n-pose.pt`
- `weapon`: auto-detected from `CODEX/models/weapon-yolov8n-v2.pt`
- `fire_*`: local `weights/` fire models
- `smoke_*`: local `weights/` smoke model

APIs:

- `GET /api/models`
- `POST /api/models` with `{"slot":"weapon","enabled":true}`
- `POST /api/models` with `{"slot":"weapon","enabled":false}`

## WhatsApp

WhatsApp sends Tier 1 and Tier 2 alerts when:

- `features.whatsapp_alerts` is true
- `alerts.whatsapp.enabled` is true
- `pywhatkit` is installed
- WhatsApp Web is logged in on the machine

Manual test:

```text
POST /api/whatsapp/test
```
