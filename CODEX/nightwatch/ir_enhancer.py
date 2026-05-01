from __future__ import annotations

import cv2
import numpy as np


class IREnhancer:
    """Software night-vision enhancement for normal RGB CCTV frames."""

    def __init__(self, dark_threshold: float = 82.0, gamma: float = 1.65):
        self.dark_threshold = dark_threshold
        self.gamma = gamma
        self.clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))

    @staticmethod
    def brightness(frame) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))

    def is_dark(self, frame) -> bool:
        return self.brightness(frame) < self.dark_threshold

    def enhance(self, frame):
        """Return an enhanced BGR frame and metadata."""
        brightness = self.brightness(frame)
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)
        y = self.clahe.apply(y)

        inv_gamma = 1.0 / max(0.1, self.gamma)
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)], dtype="uint8")
        y = cv2.LUT(y, table)

        enhanced = cv2.merge((y, cr, cb))
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_YCrCb2BGR)
        return enhanced, {"brightness": round(brightness, 1), "dark": brightness < self.dark_threshold}

    @staticmethod
    def green_overlay(frame, alpha: float = 0.20):
        green = np.zeros_like(frame)
        green[:, :, 1] = 255
        return cv2.addWeighted(frame, 1.0 - alpha, green, alpha, 0)
