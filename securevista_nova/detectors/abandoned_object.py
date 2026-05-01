import math
import time


class AbandonedObjectDetector:
    WATCH_CLASSES = {"backpack", "handbag", "suitcase", "bottle", "chair", "cell phone", "laptop"}

    def __init__(self, config):
        thresholds = config.get("thresholds", {})
        self.seconds = float(thresholds.get("abandoned_seconds", 60))
        self.owner_radius_px = float(thresholds.get("owner_radius_px", 120))
        self.objects = {}

    def process(self, detections, tracks):
        now = time.time()
        alerts = []
        track_points = [tuple(info["centroid"]) for info in tracks.values()]
        current_keys = set()

        for detection in detections:
            class_name = str(detection.get("class_name", "")).lower()
            if class_name not in self.WATCH_CLASSES:
                continue

            x1, y1, x2, y2 = detection["bbox"]
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            key = f"{class_name}:{round(center[0] / 40)}:{round(center[1] / 40)}"
            current_keys.add(key)
            owner_near = any(math.dist(center, tuple(point)) <= self.owner_radius_px for point in track_points)

            state = self.objects.setdefault(
                key,
                {"first_seen": now, "class_name": class_name, "center": center, "alerted": False},
            )
            state["center"] = center
            if owner_near:
                state.update({"first_seen": now, "alerted": False})
                continue

            duration = now - state["first_seen"]
            if duration >= self.seconds and not state["alerted"]:
                state["alerted"] = True
                alerts.append(
                    {
                        "alert_type": "ABANDONED_OBJECT",
                        "tier": 2,
                        "description": f"Unattended {class_name} for {duration:.1f}s",
                        "payload": {"duration_seconds": duration, "center": center, "class_name": class_name},
                    }
                )

        for stale_key in list(self.objects):
            if stale_key not in current_keys:
                self.objects.pop(stale_key, None)

        return alerts
