from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np


TRACKABLE_CLASSES = {
    24: "Backpack",
    25: "Umbrella",
    26: "Handbag",
    28: "Suitcase",
}

STATE_COLORS = {
    "OWNED": (34, 197, 94),
    "UNATTENDED": (36, 191, 251),
    "ABANDONED": (68, 68, 239),
    "SAFE": (166, 184, 20),
    "INSPECTING": (246, 92, 139),
}


class AbandonedObjectTracker:
    def __init__(
        self,
        yolo_model,
        abandon_threshold: int = 30,
        owner_radius: int = 200,
        proximity_px: int = 150,
        grace_period: int = 5,
        object_interval: int = 3,
        inference_size: int = 512,
        alert_callback=None,
        safe_callback=None,
    ):
        self.model = yolo_model
        self.abandon_threshold = abandon_threshold
        self.owner_radius = owner_radius
        self.proximity_px = proximity_px
        self.grace_period = grace_period
        self.object_interval = max(1, object_interval)
        self.inference_size = inference_size
        self.alert_callback = alert_callback
        self.safe_callback = safe_callback

        self.object_tracks: dict[int, dict[str, Any]] = {}
        self.next_obj_id = 1000
        self.frame_count = 0

    @staticmethod
    def _centroid(box):
        x1, y1, x2, y2 = box
        return int((x1 + x2) / 2), int((y1 + y2) / 2)

    @staticmethod
    def _iou(box_a, box_b) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union else 0.0

    def _find_owner(self, cx: int, cy: int, persons: dict[int, tuple[int, int]]):
        best_id = None
        best_distance = float("inf")
        for person_id, (px, py) in persons.items():
            distance = float(np.hypot(cx - px, cy - py))
            if distance < self.proximity_px and distance < best_distance:
                best_id = person_id
                best_distance = distance
        return best_id

    def _match_to_existing(self, box):
        best_id = None
        best_iou = 0.0
        for obj_id, obj in self.object_tracks.items():
            if obj["state"] in {"SAFE", "INSPECTING"}:
                continue
            overlap = self._iou(box, obj["box"])
            if overlap > 0.4 and overlap > best_iou:
                best_id = obj_id
                best_iou = overlap
        return best_id

    def update(
        self,
        detection_frame,
        draw_frame,
        tracked_persons: dict[int, tuple[int, int]],
    ):
        self.frame_count += 1
        now = time.time()

        if self.frame_count % self.object_interval == 0:
            self._detect_and_update(detection_frame, tracked_persons, now)
            self._cleanup_stale(now)

        self._refresh_ownership_without_detection(tracked_persons, now)
        return self._draw(draw_frame)

    def _detect_and_update(self, frame, tracked_persons, now: float) -> None:
        results = self.model.predict(
            source=frame,
            classes=list(TRACKABLE_CLASSES.keys()),
            conf=0.40,
            imgsz=self.inference_size,
            verbose=False,
        )[0]

        seen_ids = set()
        if results.boxes is None:
            return

        for box in results.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            if confidence < 0.40:
                continue

            coords = [int(v) for v in box.xyxy[0].tolist()]
            cx, cy = self._centroid(coords)
            obj_id = self._match_to_existing(coords)

            if obj_id is None:
                obj_id = self.next_obj_id
                self.next_obj_id += 1
                owner_id = self._find_owner(cx, cy, tracked_persons)
                self.object_tracks[obj_id] = {
                    "box": coords,
                    "class_name": TRACKABLE_CLASSES[class_id],
                    "owner_id": owner_id,
                    "state": "OWNED" if owner_id else "UNATTENDED",
                    "absent_since": None if owner_id else now,
                    "first_seen": now,
                    "last_seen": now,
                    "countdown": self.abandon_threshold,
                    "alerted": False,
                    "confidence": confidence,
                }
            else:
                obj = self.object_tracks[obj_id]
                obj["box"] = coords
                obj["last_seen"] = now
                obj["confidence"] = confidence

            seen_ids.add(obj_id)
            self._check_ownership(obj_id, tracked_persons, now, frame)

        for obj_id, obj in self.object_tracks.items():
            if obj_id not in seen_ids and obj["state"] not in {"SAFE", "INSPECTING"}:
                self._check_ownership(obj_id, tracked_persons, now, frame)

    def _refresh_ownership_without_detection(self, tracked_persons, now: float) -> None:
        for obj_id, obj in list(self.object_tracks.items()):
            if obj["state"] in {"SAFE", "INSPECTING"}:
                continue
            self._check_ownership(obj_id, tracked_persons, now, None)

    def _check_ownership(self, obj_id: int, persons, now: float, frame) -> None:
        obj = self.object_tracks[obj_id]
        if obj["state"] in {"SAFE", "INSPECTING"}:
            return

        cx, cy = self._centroid(obj["box"])
        owner_id = obj.get("owner_id")
        owner_nearby = False

        if owner_id in persons:
            px, py = persons[owner_id]
            owner_nearby = float(np.hypot(cx - px, cy - py)) <= self.owner_radius

        if owner_nearby:
            if obj["state"] == "ABANDONED" and self.safe_callback:
                self.safe_callback(obj_id, obj)
            obj["state"] = "OWNED"
            obj["absent_since"] = None
            obj["countdown"] = self.abandon_threshold
            return

        if obj["absent_since"] is None:
            obj["absent_since"] = now

        absent = now - obj["absent_since"]
        if absent < self.grace_period:
            return

        if absent < self.abandon_threshold:
            obj["state"] = "UNATTENDED"
            obj["countdown"] = max(0, self.abandon_threshold - absent)
            return

        if obj["state"] != "ABANDONED":
            obj["state"] = "ABANDONED"
            obj["countdown"] = 0
            if not obj.get("alerted") and self.alert_callback and frame is not None:
                obj["alerted"] = True
                self.alert_callback(obj_id, obj, frame)

    def _cleanup_stale(self, now: float) -> None:
        stale = [
            obj_id
            for obj_id, obj in self.object_tracks.items()
            if obj["state"] not in {"ABANDONED", "INSPECTING"}
            and now - obj.get("last_seen", obj["first_seen"]) > 10
        ]
        for obj_id in stale:
            del self.object_tracks[obj_id]

    def active_threats(self) -> list[dict[str, Any]]:
        threats = []
        for obj_id, obj in self.object_tracks.items():
            if obj["state"] == "ABANDONED":
                threats.append(
                    {
                        "tier": 2,
                        "type": "ABANDONED_OBJECT",
                        "track_ids": [obj_id],
                        "label": f"ABANDONED:{obj['class_name']}",
                    }
                )
        return threats

    def objects_for_alerts(self) -> dict[int, dict[str, Any]]:
        return {
            obj_id: {
                "bbox": obj["box"],
                "posture": obj["state"],
                "motion": "object",
                "nearby_weapons": [],
            }
            for obj_id, obj in self.object_tracks.items()
        }

    def manual_clear(self, obj_id: int) -> None:
        if obj_id in self.object_tracks:
            self.object_tracks[obj_id]["state"] = "INSPECTING"

    def _draw(self, frame):
        for obj_id, obj in self.object_tracks.items():
            x1, y1, x2, y2 = obj["box"]
            state = obj["state"]
            color = STATE_COLORS.get(state, (128, 128, 128))
            class_name = obj["class_name"]

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            if state == "UNATTENDED":
                label = f"OBJ:{obj_id} {class_name} | UNATTENDED {int(obj['countdown'])}s"
            elif state == "ABANDONED":
                label = f"OBJ:{obj_id} {class_name} | ABANDONED"
            elif state == "SAFE":
                label = f"OBJ:{obj_id} {class_name} | SAFE"
            elif state == "INSPECTING":
                label = f"OBJ:{obj_id} {class_name} | INSPECTING"
            else:
                owner = obj.get("owner_id")
                label = f"OBJ:{obj_id} {class_name} | Owner:P{owner}" if owner else f"OBJ:{obj_id} {class_name}"

            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            top = max(0, y1 - th - baseline - 8)
            cv2.rectangle(frame, (x1, top), (x1 + tw + 8, y1), color, -1)
            cv2.putText(
                frame,
                label,
                (x1 + 4, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )

            if state == "ABANDONED" and int(time.time() * 2) % 2 == 0:
                cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), color, 3)

        return frame
