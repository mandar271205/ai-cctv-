class SOSDetector:
    """Silent SOS detector placeholder.

    The interface is live so the pipeline and controls are unified. A full hand
    gesture model can be dropped in here without changing app_nova.py.
    """

    def __init__(self, config):
        self.enabled = bool(config.get("features", {}).get("silent_sos", True))

    def process(self, frame):
        return {"frame": frame, "alerts": [], "enabled": self.enabled}
