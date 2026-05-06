"""
person_tracker.py — SecureVista Advanced Upgrade
YOLOv8 person detector + centroid tracker with:
  - Color-coded bounding boxes by person state
  - Dark-mode lower confidence threshold
  - Shadow/darkness region flag per track
"""

import cv2
import numpy as np

from modules.centroid_tracker import CentroidTracker
from modules.face_processor import FaceProcessor


# BBox color per person state (BGR)
_STATE_COLORS = {
    "normal":    (0,   210, 80),   # Green
    "dark":      (220, 220, 0),    # Cyan
    "suspicious":(0,   140, 255),  # Orange
    "threat":    (0,   0,   220),  # Red
    "loitering": (0,   140, 255),  # Orange (same as suspicious)
}


class PersonTracker:
    """YOLOv8 person detector plus the existing SecureVista centroid tracker."""

    def __init__(self, config, model_registry=None):
        self.config         = config
        self.names          = {}
        self.model_registry = model_registry
        self.tracker        = CentroidTracker(max_disappeared=80, max_distance=120)
        self.face_processor = FaceProcessor()
        self.confidence     = 0.50
        self.dark_confidence = 0.30   # lower threshold for dark scenes
        self.imgsz = int(config.get("performance", {}).get("yolo_imgsz", 416))

        # Risk state per track_id: "normal"|"suspicious"|"threat"|"loitering"|"dark"
        self.track_states: dict[str, str] = {}

    # ------------------------------------------------------------------
    def process(self, frame, night_mode=False, light_mode="bright"):
        """
        Parameters
        ----------
        frame      : BGR frame
        night_mode : bool
        light_mode : str

        Returns
        -------
        dict: frame, tracks, person_boxes, all_detections
        """
        all_detections = []
        person_boxes   = []
        model = self.model_registry.get_yolo("person") if self.model_registry else None

        # Adapt confidence for lighting
        conf_threshold = (
            self.dark_confidence
            if light_mode in ("medium_dark", "extreme_dark")
            else self.confidence
        )

        if model is not None:
            try:
                result = model(frame, verbose=False, imgsz=self.imgsz)[0]
                self.names = getattr(result, "names", self.names) or self.names
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    conf   = float(box.conf[0])
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    name = self.names.get(cls_id, str(cls_id))
                    detection = {
                        "bbox":       [x1, y1, x2, y2],
                        "class_id":   cls_id,
                        "class_name": name,
                        "confidence": conf,
                    }
                    all_detections.append(detection)
                    if cls_id == 0 and conf >= conf_threshold:
                        person_boxes.append([x1, y1, x2, y2])
            except Exception as exc:
                print(f"NOVA warning: person inference failed: {exc}")

        tracks = self.tracker.update(person_boxes)

        if self.config.get("features", {}).get("face_blur", True):
            frame, _ = self.face_processor.process_faces(frame, blur_faces=True)

        # Draw tracks with state-based color coding
        for track_id, info in tracks.items():
            x1, y1, x2, y2 = [int(v) for v in info["bbox"]]
            centroid        = [int(v) for v in info["centroid"]]

            # Determine color by state
            state = self.track_states.get(track_id, "normal")

            # Auto-elevate to "dark" if night mode
            if night_mode and state == "normal":
                state = "dark"

            # Also check if centroid is in a dark region
            if info.get("is_in_shadow", False) and state == "normal":
                state = "dark"

            color = _STATE_COLORS.get(state, _STATE_COLORS["normal"])

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, tuple(centroid), 4, color, -1)

            # Label with mode indicator
            label = f"ID {track_id}"
            if state == "dark":
                label += " [DARK]"
            elif state in ("suspicious", "loitering"):
                label += " [!]"
            elif state == "threat":
                label += " [THREAT]"

            cv2.putText(
                frame, label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
            )

        return {
            "frame":          frame,
            "tracks":         tracks,
            "person_boxes":   person_boxes,
            "all_detections": all_detections,
        }

    # ------------------------------------------------------------------
    def set_track_state(self, track_id, state):
        """Update the display state for a tracked person."""
        if state in _STATE_COLORS:
            self.track_states[str(track_id)] = state

    def model_available(self):
        status = self.model_registry.status().get("person", {}) if self.model_registry else {}
        return bool(status.get("loaded") or status.get("exists"))
