import math
import time


class LoiteringDetector:
    def __init__(self, config):
        thresholds = config.get("thresholds", {})
        self.seconds = float(thresholds.get("loitering_seconds", 30))
        self.movement_px = float(thresholds.get("loitering_movement_px", 15))
        self.track_state = {}

    def process(self, tracks):
        alerts = []
        now = time.time()
        active_ids = set()

        for track_id_str, info in tracks.items():
            track_id = int(track_id_str)
            active_ids.add(track_id)
            centroid = tuple(float(v) for v in info["centroid"])
            state = self.track_state.setdefault(
                track_id,
                {"first_seen": now, "anchor": centroid, "last": centroid, "alerted": False},
            )

            movement = math.dist(state["anchor"], centroid)
            if movement > self.movement_px:
                state.update({"first_seen": now, "anchor": centroid, "alerted": False})
                continue

            duration = now - state["first_seen"]
            state["last"] = centroid
            if duration >= self.seconds and not state["alerted"]:
                state["alerted"] = True
                alerts.append(
                    {
                        "alert_type": "LOITERING",
                        "tier": 2,
                        "track_id": track_id,
                        "description": f"Person ID {track_id} stationary for {duration:.1f}s",
                        "payload": {"duration_seconds": duration, "movement_px": movement},
                    }
                )

        for stale_id in list(self.track_state):
            if stale_id not in active_ids:
                self.track_state.pop(stale_id, None)

        return alerts
