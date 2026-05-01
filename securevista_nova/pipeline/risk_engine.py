class RiskScoreEngine:
    """Small merged risk engine for NOVA alert tiers."""

    WEIGHTS = {
        "WEAPON": 90,
        "FALL": 85,
        "SOS": 90,
        "LOITERING": 35,
        "ABANDONED_OBJECT": 40,
        "GROUP_THREAT": 45,
        "SHADOW_MOTION": 15,
        "EXAM_SIGNAL": 15,
        "PHONE_USE": 15,
        "CROWD": 20,
    }

    def __init__(self):
        self.scores = {}

    def update_from_alert(self, alert):
        track_id = alert.get("track_id")
        if track_id is None:
            return None

        alert_type = str(alert.get("alert_type", "")).upper()
        previous = self.scores.get(track_id, 0)
        score = min(100, previous + self.WEIGHTS.get(alert_type, 5))
        self.scores[track_id] = score
        return {"track_id": track_id, "score": score, "tier": self.score_tier(score)}

    def score_tier(self, score):
        if score >= 80:
            return "CRITICAL"
        if score >= 55:
            return "HIGH"
        if score >= 30:
            return "MEDIUM"
        return "LOW"

    def snapshot(self):
        return {
            str(track_id): {"score": score, "tier": self.score_tier(score)}
            for track_id, score in self.scores.items()
        }
