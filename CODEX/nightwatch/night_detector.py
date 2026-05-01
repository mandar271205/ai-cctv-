from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

from nightwatch.ir_enhancer import IREnhancer
from nightwatch.shadow_detector import ShadowDetector


class NightWatchProcessor:
    """Combines low-light enhancement, optional IR model, and shadow motion cues."""

    def __init__(
        self,
        enabled: bool = True,
        shadow_enabled: bool = True,
        night_model_path: str | None = None,
        dark_threshold: float = 82.0,
    ):
        self.enabled = enabled
        self.shadow_enabled = shadow_enabled
        self.enhancer = IREnhancer(dark_threshold=dark_threshold)
        self.shadow_detector = ShadowDetector() if shadow_enabled else None
        self.night_model = YOLO(night_model_path) if night_model_path and Path(night_model_path).exists() else None
        self.last_meta: dict[str, Any] = {"brightness": 0.0, "dark": False}
        self.last_shadows: list[dict[str, Any]] = []
        self.last_night_people: list[dict[str, Any]] = []

    def prepare_frame(self, frame):
        if not self.enabled:
            self.last_meta = {"brightness": self.enhancer.brightness(frame), "dark": False}
            self.last_shadows = []
            self.last_night_people = []
            return frame

        enhanced, meta = self.enhancer.enhance(frame)
        self.last_meta = meta
        if self.shadow_detector is not None:
            self.last_shadows = self.shadow_detector.update(enhanced if meta["dark"] else frame)
        else:
            self.last_shadows = []
        return enhanced if meta["dark"] else frame

    def detect_people(self, frame, conf: float = 0.35, imgsz: int = 512) -> list[dict[str, Any]]:
        if self.night_model is None:
            self.last_night_people = []
            return []

        results = self.night_model.predict(source=frame, classes=[0], conf=conf, imgsz=imgsz, verbose=False)
        detections = []
        result = results[0]
        if result.boxes is not None and result.boxes.xyxy is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            for box, confidence in zip(boxes, confidences):
                detections.append(
                    {
                        "bbox": box,
                        "confidence": float(confidence),
                        "label": "night person",
                    }
                )
        self.last_night_people = detections
        return detections

    def render(self, frame) -> None:
        if not self.enabled:
            return

        if self.last_meta.get("dark"):
            overlay = self.enhancer.green_overlay(frame, alpha=0.18)
            frame[:] = overlay
            cv2.putText(
                frame,
                f"NIGHT VISION | brightness {self.last_meta.get('brightness', 0):.0f}",
                (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (80, 255, 80),
                2,
            )

        for shadow in self.last_shadows:
            x1, y1, x2, y2 = [int(v) for v in shadow["bbox"]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(
                frame,
                "SHADOW MOTION",
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )

        for person in self.last_night_people:
            x1, y1, x2, y2 = [int(v) for v in person["bbox"]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 255, 80), 2)
            cv2.putText(
                frame,
                f"IR PERSON {person['confidence']:.2f}",
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (80, 255, 80),
                2,
            )
