"""
risk_engine.py — SecureVista Advanced Upgrade
Human-priority risk scoring with full dark-scene alert weights.
"""


class RiskScoreEngine:
    """Risk score engine — human threats prioritized over generic motion."""

    WEIGHTS = {
        # ── Tier 1: Immediate physical threats ──────────────────────────
        "ARMED_ASSAULT_RISK":   100,
        "PHYSICAL_ASSAULT_RISK": 95,
        "WEAPON":               90,
        "WEAPON_RAISED":        95,
        "AGGRESSIVE_APPROACH":  88,
        "FALL":                 85,
        "SOS":                  90,
        "DISTRESS":             85,
        "DISTRESS_DARK":        88,

        # ── Tier 2: Human in darkness / shadow threats ───────────────────
        "HUMAN_IN_DARK":        70,
        "DARK_ZONE_INTRUSION":  65,
        "LOW_LIGHT_THREAT":     60,
        "HUMAN_HIDDEN_IN_SHADOW": 70,
        "SHADOW_HUMAN_MOVEMENT": 55,
        "CROUCHING_IN_DARK":    50,
        "SUSPICIOUS_SILHOUETTE": 45,

        # ── Tier 2-3: Behavioural threats ───────────────────────────────
        "LOITERING":            35,
        "ABANDONED_OBJECT":     40,
        "PERSON_SURROUNDED_GROUP": 60,
        "GROUP_THREAT":         45,
        "CROWD":                20,

        # ── Tier 3-4: Low priority / informational ───────────────────────
        "SHADOW_MOTION":        12,   # non-human shadow — downgraded
        "EXAM_SIGNAL":          15,
        "PHONE_USE":            15,
        "FIRE":                 60,
        "SMOKE":                45,
        "NIGHT_MODE":            0,   # informational only
    }

    # Human-priority order: human threats always beat object alerts
    HUMAN_PRIORITY_TYPES = {
        "ARMED_ASSAULT_RISK", "PHYSICAL_ASSAULT_RISK", "PERSON_SURROUNDED_GROUP",
        "WEAPON", "WEAPON_RAISED", "AGGRESSIVE_APPROACH",
        "FALL", "SOS", "DISTRESS", "DISTRESS_DARK",
        "HUMAN_IN_DARK", "DARK_ZONE_INTRUSION", "LOW_LIGHT_THREAT",
        "HUMAN_HIDDEN_IN_SHADOW", "SHADOW_HUMAN_MOVEMENT",
        "CROUCHING_IN_DARK", "SUSPICIOUS_SILHOUETTE",
        "LOITERING", "GROUP_THREAT",
    }

    def __init__(self):
        self.scores = {}

    def update_from_alert(self, alert):
        track_id = alert.get("track_id")
        if track_id is None:
            return None

        alert_type = str(alert.get("alert_type", "")).upper()
        previous   = self.scores.get(track_id, 0)
        weight     = self.WEIGHTS.get(alert_type, 5)
        score      = min(100, previous + weight)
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

    def is_human_priority(self, alert_type):
        return str(alert_type).upper() in self.HUMAN_PRIORITY_TYPES

    def snapshot(self):
        return {
            str(tid): {"score": score, "tier": self.score_tier(score)}
            for tid, score in self.scores.items()
        }
