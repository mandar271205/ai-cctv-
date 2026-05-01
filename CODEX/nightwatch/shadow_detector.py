from __future__ import annotations

import cv2
import numpy as np


class ShadowDetector:
    """Moving shadow detector using OpenCV MOG2 shadow masks."""

    def __init__(
        self,
        history: int = 450,
        var_threshold: int = 36,
        min_area: int = 550,
        shadow_value: int = 127,
    ):
        self.min_area = min_area
        self.shadow_value = shadow_value
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=True,
        )
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def update(self, frame) -> list[dict]:
        mask = self.mog2.apply(frame)
        shadow_mask = cv2.inRange(mask, self.shadow_value, self.shadow_value)
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_OPEN, self.kernel)
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_DILATE, self.kernel)

        contours, _ = cv2.findContours(shadow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if w < 18 or h < 18:
                continue
            detections.append(
                {
                    "bbox": np.array([x, y, x + w, y + h], dtype=float),
                    "area": area,
                    "label": "moving shadow",
                    "confidence": min(0.90, 0.35 + area / 8000.0),
                }
            )
        return detections
