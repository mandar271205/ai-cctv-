from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover - dependency guard for minimal installs
    yaml = None


DEFAULT_CONFIG: dict[str, Any] = {
    "camera": {"id": "CAM-01", "source": "0"},
    "models": {
        "person": "yolov8s.pt",
        "pose": "yolov8s-pose.pt",
        "tracker": "botsort.yaml",
        "weapon": "models/weapon-yolov8n-v2.pt",
        "hand_sos": "models/hand_landmarker.task",
        "night_person": "",
    },
    "features": {
        "loitering": True,
        "pose": True,
        "weapon": True,
        "hand_sos": True,
        "abandoned": True,
        "exam_cheating": True,
        "night_vision": True,
        "shadow_detection": True,
    },
    "thresholds": {
        "loitering_seconds": 10,
        "loiter_realert_seconds": 60,
        "weapon_confidence": 0.65,
        "weapon_confirm_frames": 2,
        "abandon_seconds": 20,
        "owner_radius_px": 200,
        "pose_alert_cooldown_seconds": 30,
        "arms_raised_seconds": 2.0,
        "face_covering_seconds": 1.5,
        "cowering_seconds": 2.0,
        "silent_sos_seconds": 1.5,
        "head_turn_seconds": 3.0,
        "fall_consecutive_frames": 3,
        "night_dark_brightness": 82,
    },
    "performance": {
        "inference_size": 512,
        "night_interval": 1,
        "pose_interval": 2,
        "weapon_interval": 8,
        "hand_interval": 10,
        "object_interval": 6,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str = "config.yaml") -> dict[str, Any]:
    """Load SecureVista YAML config with sane defaults."""
    config_path = Path(path)
    if not config_path.exists() or yaml is None:
        return DEFAULT_CONFIG

    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        return DEFAULT_CONFIG
    return _deep_merge(DEFAULT_CONFIG, loaded)
