import gc
from pathlib import Path


class ModelRegistry:
    """Lazy model loader/unloader for NOVA.

    Optional models are loaded only when their feature/model toggle is on. When
    a toggle is turned off, the model reference is released and CUDA cache is
    cleared when available.
    """

    def __init__(self, config, root_dir=None):
        self.config = config
        self.root_dir = Path(root_dir or Path(__file__).resolve().parents[2])
        self.slots = self._build_slots()
        self.loaded = {}
        self.disabled_slots = set()

    def _build_slots(self):
        models = self.config.get("models", {})
        slots = {
            "person": {
                "type": "yolo",
                "path": self._resolve(models.get("person", "yolov8n.pt")),
                "required": True,
                "feature": None,
                "desc": "Person detection + tracking",
            },
            "pose": {
                "type": "yolo",
                "path": self._resolve(models.get("pose") or self._find_first(["CODEX/yolov8n-pose.pt", "CODEX/yolov8s-pose.pt"])),
                "required": False,
                "feature": "pose_detection",
                "desc": "YOLO pose skeleton model",
            },
            "weapon": {
                "type": "yolo",
                "path": self._resolve(models.get("weapon")) or self._find_weapon_model(),
                "required": False,
                "feature": "weapon_detection",
                "desc": "Weapon detection from CODEX model",
            },
        }

        for index, raw_path in enumerate(self._as_list(models.get("fire", [])), start=1):
            path = self._resolve(raw_path)
            slots[f"fire_{index}"] = {
                "type": "yolo",
                "path": path,
                "required": False,
                "feature": "fire_detection",
                "desc": f"Fire model {index}",
            }

        for index, raw_path in enumerate(self._as_list(models.get("smoke", [])), start=1):
            path = self._resolve(raw_path)
            slots[f"smoke_{index}"] = {
                "type": "yolo",
                "path": path,
                "required": False,
                "feature": "smoke_detection",
                "desc": f"Smoke model {index}",
            }

        slots["mediapipe_hands"] = {
            "type": "mediapipe",
            "path": None,
            "required": False,
            "feature": "silent_sos",
            "desc": "Silent SOS hand gesture",
        }
        slots["mediapipe_pose"] = {
            "type": "mediapipe",
            "path": None,
            "required": False,
            "feature": "pose_detection",
            "desc": "MediaPipe pose fallback",
        }
        return slots

    def get_yolo(self, slot_name):
        slot = self.slots.get(slot_name)
        if not slot or slot.get("type") != "yolo":
            return None
        if not self._slot_enabled(slot_name):
            self.unload(slot_name)
            return None
        return self.load(slot_name)

    def load(self, slot_name):
        if slot_name in self.loaded:
            return self.loaded[slot_name]["model"]

        slot = self.slots.get(slot_name)
        if not slot:
            return None
        path = slot.get("path")
        if not path or not Path(path).exists():
            return None

        try:
            from ultralytics import YOLO

            model = YOLO(str(path))
            self.loaded[slot_name] = {
                "model": model,
                "names": getattr(model, "names", {}) or {},
            }
            print(f"NOVA model loaded [{slot_name}]: {path}")
            return model
        except Exception as exc:
            print(f"NOVA warning: could not load model [{slot_name}] {path}: {exc}")
            return None

    def unload(self, slot_name):
        if slot_name not in self.loaded:
            return False
        del self.loaded[slot_name]
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print(f"NOVA model unloaded [{slot_name}]")
        return True

    def sync_features(self, features):
        self.config.setdefault("features", {}).update(features or {})
        for slot_name, slot in self.slots.items():
            if slot.get("required"):
                continue
            feature = slot.get("feature")
            if feature and not self.config.get("features", {}).get(feature, False):
                self.unload(slot_name)

    def set_slot_enabled(self, slot_name, enabled):
        slot = self.slots.get(slot_name)
        if not slot:
            raise ValueError(f"Unknown model slot: {slot_name}")
        if slot.get("required") and not enabled:
            raise ValueError(f"Required model cannot be disabled: {slot_name}")
        if enabled:
            self.disabled_slots.discard(slot_name)
            return self.load(slot_name) is not None if slot.get("type") == "yolo" else True
        self.disabled_slots.add(slot_name)
        self.unload(slot_name)
        return True

    def names(self, slot_name):
        item = self.loaded.get(slot_name)
        if not item:
            return {}
        model = item.get("model")
        item["names"] = getattr(model, "names", item.get("names", {})) or item.get("names", {})
        return item["names"]

    def slots_for_feature(self, feature):
        return [name for name, slot in self.slots.items() if slot.get("feature") == feature]

    def status(self):
        features = self.config.get("features", {})
        return {
            name: {
                "type": slot.get("type"),
                "path": slot.get("path"),
                "exists": bool(slot.get("path") and Path(slot["path"]).exists()),
                "required": bool(slot.get("required")),
                "feature": slot.get("feature"),
                "enabled": (
                    True
                    if slot.get("required")
                    else bool(features.get(slot.get("feature"), False)) and name not in self.disabled_slots
                ),
                "loaded": name in self.loaded,
                "desc": slot.get("desc"),
            }
            for name, slot in self.slots.items()
        }

    def _slot_enabled(self, slot_name):
        slot = self.slots.get(slot_name, {})
        if slot.get("required"):
            return True
        if slot_name in self.disabled_slots:
            return False
        feature = slot.get("feature")
        return bool(self.config.get("features", {}).get(feature, False))

    def _resolve(self, raw_path):
        if not raw_path:
            return None
        path = Path(str(raw_path))
        if path.is_absolute():
            return str(path)
        candidate = self.root_dir / path
        if candidate.exists():
            return str(candidate)
        return str(candidate)

    def _find_weapon_model(self):
        candidates = []
        for pattern in ("CODEX/**/*weapon*.pt", "CODEX/**/best.pt", "CODEX/**/*.pt", "codex/**/*.pt"):
            candidates.extend(self.root_dir.glob(pattern))
        candidates = [path for path in candidates if path.is_file()]
        if not candidates:
            return None
        candidates.sort(key=lambda path: (("weapon" not in path.name.lower()), -path.stat().st_size))
        return str(candidates[0])

    def _find_first(self, relative_paths):
        for relative_path in relative_paths:
            path = self.root_dir / relative_path
            if path.exists():
                return str(path)
        return None

    def _as_list(self, value):
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return list(value)
        return [value]
