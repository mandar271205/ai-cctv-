class ExamSignalDetector:
    def __init__(self, config):
        self.enabled = bool(config.get("features", {}).get("exam_signals", False))

    def process(self, frame, tracks, postures=None):
        return {"frame": frame, "alerts": [], "enabled": self.enabled}
