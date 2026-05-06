import copy
import os
from pathlib import Path


DEFAULT_CONFIG = {
    "server": {"host": "0.0.0.0", "port": 7860, "debug": False},
    "camera": {
        "mode": "test",
        "source": "test5.mp4",
        "test_source": "test5.mp4",
        "camera_source": 0,
        "fps_limit": 15,
        "resolution": [640, 360],
    },
    "db": {"path": "securevista_nova/securevista.db"},
    "evidence": {"dir": "securevista_nova/evidence", "hash_algo": "sha256"},
    "models": {
        "person": "CODEX/yolov8n.pt",
        "pose": "CODEX/yolov8n-pose.pt",
        "weapon": "CODEX/models/weapon-yolov8n-v2.pt",
        "fire": [
            "weights/fire_best_V1.0_greyscaled.pt",
            "weights/trained_fire_dataset_V2.1.pt",
            "weights/trained_fire_dataset_V2.1_S.pt",
        ],
        "smoke": ["weights/[25_epochs]trained_smoke_V1.1.pt"],
        "tracker": "bytetrack.yaml",
    },
    "features": {
        "loitering": True,
        "pose_detection": True,
        "weapon_detection": True,
        "silent_sos": True,
        "abandoned_object": True,
        "exam_signals": False,
        "night_vision": True,
        "shadow_motion": True,
        "fire_detection": True,
        "smoke_detection": True,
        "whatsapp_alerts": True,
        "entry_exit": True,
        "crowd_detection": True,
        "heatmap": True,
        "face_blur": True,
        "blockchain": False,
    },
    "thresholds": {
        "loitering_seconds": 30,
        "loitering_movement_px": 15,
        "crowd_count": 5,
        "weapon_confidence": 0.55,
        "weapon_confirm_frames": 3,
        "abandoned_seconds": 60,
        "owner_radius_px": 120,
        "night_brightness": 60,
        "shadow_min_area": 2000,
        "fall_confidence": 0.72,
    },
    "performance": {
        "yolo_imgsz": 320,
        "person_every_n_frames": 1,
        "secondary_model_every_n_frames": 15,
        "jpeg_quality": 60,
    },
    "blockchain": {
        "rpc_url": "https://rpc-amoy.polygon.technology",
        "contract_address": "${CONTRACT_ADDRESS}",
        "private_key": "${PRIVATE_KEY}",
        "chain_id": 80002,
        "log_tiers": [1, 2],
    },
    "alerts": {
        "whatsapp": {
            "enabled": True,
            "phone_number": "+918169803818",
            "cooldown_seconds": 120,
            "tiers": [1, 2],
        }
    },
    "nightwatch": {
        "enabled": True,
        "thermal_overlay": True,
        "human_shadow_detection": True,
        "silhouette_detection": True,
        "low_light_boost": True,
        "darkness_threshold": 0.35,
        "human_shadow_conf": 0.45,
        "dark_intrusion_conf": 0.50,
        "thermal_style": "adaptive",
    },
    "whatsapp_alerts": {
        "provider": "pywhatkit",
        "send_images": False,
        "send_all_alerts": False,
        "cooldown_seconds": 15,
        "retry_attempts": 3,
        "queue_failed_alerts": True,
    },
}


def _deep_update(base, override):
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def _expand_env(value):
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
        return os.getenv(value[2:-1], "")
    return value


def load_config(path=None):
    config = copy.deepcopy(DEFAULT_CONFIG)
    root = Path(__file__).resolve().parents[1]
    config_path = Path(path) if path else root / "config.yaml"

    if config_path.exists():
        try:
            import yaml

            with config_path.open("r", encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle) or {}
            _deep_update(config, loaded)
        except Exception as exc:
            print(f"NOVA config warning: using defaults because config load failed: {exc}")

    return _expand_env(config)
