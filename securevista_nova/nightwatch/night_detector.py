import cv2

from .ir_enhancer import IREnhancer
from .shadow_detector import ShadowDetector


class NightWatch:
    def __init__(self, config):
        self.config = config
        self.brightness_threshold = float(config.get("thresholds", {}).get("night_brightness", 60))
        self.ir = IREnhancer()
        self.shadow = ShadowDetector(config)
        self.night_mode = False

    def process(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        self.night_mode = brightness < self.brightness_threshold

        if self.night_mode and self.config.get("features", {}).get("night_vision", True):
            frame = self.ir.enhance(frame)
            cv2.putText(frame, "NIGHTWATCH ON", (16, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 255, 80), 2)

        motion = {"motion_boxes": []}
        if self.config.get("features", {}).get("shadow_motion", True):
            motion = self.shadow.process(frame)
            frame = motion["frame"]

        return {"frame": frame, "night_mode": self.night_mode, "brightness": brightness, **motion}
