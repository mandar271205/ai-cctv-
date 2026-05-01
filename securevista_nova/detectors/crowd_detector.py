class CrowdDetector:
    def __init__(self, config):
        self.threshold = int(config.get("thresholds", {}).get("crowd_count", 5))

    def process(self, tracks):
        count = len(tracks)
        if count >= self.threshold:
            return [
                {
                    "alert_type": "CROWD",
                    "tier": 3,
                    "description": f"Crowd threshold reached: {count} people",
                    "payload": {"people_count": count, "threshold": self.threshold},
                }
            ]
        return []
