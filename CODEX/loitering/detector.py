from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from typing import Any
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from loitering.abandoned_tracker import AbandonedObjectTracker
from nightwatch.night_detector import NightWatchProcessor


AlertCallback = Callable[..., None]

SHARP_OBJECT_CLASSES = {
    43: "knife",
    76: "scissors",
}

WEAPON_KEYWORDS = (
    "gun",
    "pistol",
    "rifle",
    "weapon",
    "knife",
    "blade",
    "sword",
    "dagger",
    "sharp",
    "scissor",
    "grenade",
    "explosion",
)

POSE_CONNECTIONS = (
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

POSE_SIGNAL_SETTINGS = {
    "FALL_DETECTED": {"tier": 1, "seconds": 0.0, "frames": 3, "cooldown": 30},
    "DISTRESS_ARMS_RAISED": {"tier": 2, "seconds": 2.0, "frames": 1, "cooldown": 30},
    "DISTRESS_FACE_COVERING": {"tier": 2, "seconds": 1.5, "frames": 1, "cooldown": 30},
    "DISTRESS_COWERING": {"tier": 2, "seconds": 2.0, "frames": 1, "cooldown": 30},
    "SILENT_SOS": {"tier": 1, "seconds": 1.5, "frames": 1, "cooldown": 30},
    "SUSPICIOUS_HEAD_TURN": {"tier": 3, "seconds": 3.0, "frames": 1, "cooldown": 30},
    "PHONE_USAGE": {"tier": 3, "seconds": 2.0, "frames": 1, "cooldown": 30},
}


class LoiteringDetector:
    def __init__(
        self,
        model_path: str = "yolov8s.pt",
        pose_model_path: str = "yolov8s-pose.pt",
        tracker_config: str = "botsort.yaml",
        threshold_secs: int = 30,
        enable_loitering: bool = True,
        enable_pose: bool = True,
        pose_interval: int = 1,
        enable_weapon_detection: bool = True,
        weapon_model_path: str = "models/weapon-yolov8n-v2.pt",
        weapon_interval: int = 6,
        weapon_confidence: float = 0.65,
        enable_coco_sharp_fallback: bool = False,
        weapon_confirm_frames: int = 2,
        enable_hand_sos: bool = True,
        hand_model_path: str = "models/hand_landmarker.task",
        hand_interval: int = 6,
        enable_abandoned: bool = True,
        abandon_threshold: int = 30,
        owner_radius: int = 200,
        object_interval: int = 3,
        inference_size: int = 512,
        zone_points: list[tuple[int, int]] | None = None,
        loiter_realert_secs: int = 60,
        pose_alert_cooldown_secs: int = 30,
        enable_exam_cheating: bool = True,
        enable_night_vision: bool = True,
        enable_shadow_detection: bool = True,
        night_model_path: str | None = None,
        night_dark_brightness: float = 82.0,
        night_interval: int = 1,
    ):
        print("Loading YOLOv8 tracking model. First run may download the model file.")
        try:
            if model_path != "yolov8n.pt" and not Path(model_path).exists():
                raise FileNotFoundError(f"{model_path} is not downloaded yet")
            self.model = YOLO(model_path)
        except Exception as exc:
            fallback_model = "yolov8n.pt"
            print(f"Detector model load failed for {model_path}: {exc}")
            print(f"Falling back to {fallback_model}")
            self.model = YOLO(fallback_model)
        self.pose_model = None
        if enable_pose:
            try:
                if pose_model_path != "yolov8n-pose.pt" and not Path(pose_model_path).exists():
                    raise FileNotFoundError(f"{pose_model_path} is not downloaded yet")
                self.pose_model = YOLO(pose_model_path)
            except Exception as exc:
                fallback_pose = "yolov8n-pose.pt"
                print(f"Pose model load failed for {pose_model_path}: {exc}")
                print(f"Falling back to {fallback_pose}")
                self.pose_model = YOLO(fallback_pose)
        self.tracker_config = tracker_config
        self.weapon_model = None
        if enable_weapon_detection and weapon_model_path and Path(weapon_model_path).exists():
            print(f"Loading weapon model: {weapon_model_path}")
            self.weapon_model = YOLO(weapon_model_path)
        self.hand_landmarker = None
        self.mp_image = None
        self.mp_image_format = None
        if enable_hand_sos and hand_model_path and Path(hand_model_path).exists():
            try:
                import mediapipe as mp
                from mediapipe.tasks.python import vision
                from mediapipe.tasks.python.core.base_options import BaseOptions

                options = vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=hand_model_path),
                    running_mode=vision.RunningMode.IMAGE,
                    num_hands=4,
                )
                self.hand_landmarker = vision.HandLandmarker.create_from_options(options)
                self.mp_image = mp.Image
                self.mp_image_format = mp.ImageFormat.SRGB
                print(f"Loading MediaPipe hand SOS model: {hand_model_path}")
            except Exception as exc:
                print(f"Hand SOS disabled: {exc}")
        self.threshold = threshold_secs
        self.inference_size = max(320, int(inference_size))
        self.loiter_realert_secs = loiter_realert_secs
        self.pose_alert_cooldown_secs = pose_alert_cooldown_secs
        self.enable_loitering = enable_loitering
        self.zone_points = zone_points
        self.pose_interval = max(1, pose_interval)
        self.enable_weapon_detection = enable_weapon_detection
        self.weapon_interval = max(1, weapon_interval)
        self.weapon_confidence = weapon_confidence
        self.enable_coco_sharp_fallback = enable_coco_sharp_fallback
        self.weapon_confirm_frames = max(1, weapon_confirm_frames)
        self.hand_interval = max(1, hand_interval)
        self.frame_index = 0
        self.first_seen: dict[int, float] = {}
        self.stationary_since: dict[int, float] = {}
        self.stationary_duration: dict[int, float] = {}
        self.alerted: set[int] = set()
        self.last_postures: dict[int, dict[str, Any]] = {}
        self.last_pose_matches: dict[int, dict[str, Any]] = {}
        self.last_weapons: list[dict[str, Any]] = []
        self.weapon_candidates: dict[str, dict[str, Any]] = {}
        self.last_phones: list[dict[str, Any]] = []
        self.last_hand_alerts: list[dict[str, Any]] = []
        self.open_palm_seen_until = 0.0
        self.pose_signal_state: dict[int, dict[str, dict[str, Any]]] = {}
        self.center_history: dict[int, deque[tuple[float, float, float]]] = {}
        self.last_motion: dict[int, dict[str, Any]] = {}
        self.current_threats: list[dict[str, Any]] = []
        self.current_people: dict[int, dict[str, Any]] = {}
        self.enable_exam_cheating = enable_exam_cheating
        self.night_interval = max(1, int(night_interval))
        self.nightwatch = NightWatchProcessor(
            enabled=enable_night_vision,
            shadow_enabled=enable_shadow_detection,
            night_model_path=night_model_path,
            dark_threshold=night_dark_brightness,
        )
        self.abandoned_tracker = None
        if enable_abandoned:
            self.abandoned_tracker = AbandonedObjectTracker(
                yolo_model=self.model,
                abandon_threshold=abandon_threshold,
                owner_radius=owner_radius,
                object_interval=object_interval,
                inference_size=self.inference_size,
                alert_callback=self._on_object_abandoned,
                safe_callback=self._on_object_safe,
            )
        self._callbacks: list[AlertCallback] = []
        pose_status = "enabled" if enable_pose else "disabled"
        if self.weapon_model and self.enable_coco_sharp_fallback:
            weapon_status = "custom+COCO fallback"
        elif self.weapon_model:
            weapon_status = "custom model"
        else:
            weapon_status = "COCO fallback" if self.enable_coco_sharp_fallback else "disabled"
        if not enable_weapon_detection:
            weapon_status = "disabled"
        hand_status = "enabled" if self.hand_landmarker else "disabled"
        abandoned_status = "enabled" if self.abandoned_tracker else "disabled"
        night_status = "enabled" if enable_night_vision else "disabled"
        print(
            "LoiteringDetector ready | "
            f"threshold={threshold_secs}s | "
            f"loitering={'enabled' if enable_loitering else 'disabled'} | "
            f"tracker={tracker_config} | "
            f"pose={pose_status} | "
            f"sharp_objects={weapon_status} | "
            f"hand_sos={hand_status} | "
            f"abandoned={abandoned_status} | "
            f"nightwatch={night_status}"
        )

    def on_alert(self, fn: AlertCallback) -> AlertCallback:
        self._callbacks.append(fn)
        return fn

    def set_threshold(self, seconds: int) -> None:
        self.threshold = max(1, int(seconds))

    def set_zone(self, polygon_points: list[tuple[int, int]] | None) -> None:
        self.zone_points = polygon_points

    def start(self, camera_url=0):
        """Compatibility generator for streaming annotated frames from a camera."""
        capture = cv2.VideoCapture(camera_url)
        try:
            while capture.isOpened():
                ok, frame = capture.read()
                if not ok:
                    break
                annotated, _ = self.process_frame(frame)
                yield annotated
        finally:
            capture.release()

    def stop(self) -> None:
        """Detector is stateless for camera ownership; callers stop their capture loop."""
        return None

    def _fire(
        self,
        track_id: int,
        duration: float,
        bbox: Any,
        frame: Any,
        posture: dict[str, Any] | None = None,
        nearby_weapons: list[dict[str, Any]] | None = None,
    ) -> None:
        for callback in self._callbacks:
            callback(
                track_id=track_id,
                duration=duration,
                bbox=bbox,
                frame=frame,
                posture=posture or {"label": "unknown", "confidence": 0.0},
                nearby_weapons=nearby_weapons or [],
            )

    def _on_object_abandoned(self, obj_id: int, obj: dict[str, Any], frame) -> None:
        print(f"\nABANDONED OBJECT ALERT | obj_id={obj_id} | class={obj['class_name']}", flush=True)

    def _on_object_safe(self, obj_id: int, obj: dict[str, Any]) -> None:
        print(f"\nABANDONED OBJECT RESOLVED | obj_id={obj_id} | class={obj['class_name']}", flush=True)

    @staticmethod
    def _iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter_area = max(0, ix2 - ix1) * max(0, iy2 - iy1)

        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter_area
        return float(inter_area / union) if union else 0.0

    @staticmethod
    def _midpoint(keypoints: np.ndarray, confidences: np.ndarray | None, indexes: tuple[int, int]):
        points = []
        for index in indexes:
            if index >= len(keypoints):
                continue
            point = keypoints[index]
            confidence = 1.0 if confidences is None else confidences[index]
            if confidence >= 0.25 and point[0] > 0 and point[1] > 0:
                points.append(point)

        if not points:
            return None
        return np.mean(points, axis=0)

    def _classify_posture(
        self,
        bbox: np.ndarray,
        keypoints: np.ndarray,
        confidences: np.ndarray | None,
    ) -> dict[str, Any]:
        x1, y1, x2, y2 = bbox
        box_width = max(1, x2 - x1)
        box_height = max(1, y2 - y1)

        shoulder = self._midpoint(keypoints, confidences, (5, 6))
        hip = self._midpoint(keypoints, confidences, (11, 12))
        knee = self._midpoint(keypoints, confidences, (13, 14))
        ankle = self._midpoint(keypoints, confidences, (15, 16))

        visible_groups = sum(point is not None for point in (shoulder, hip, knee, ankle))
        if visible_groups < 2:
            if box_width > box_height * 1.15:
                return {"label": "lying/fallen", "confidence": 0.45}
            if box_height > box_width * 1.35:
                return {"label": "standing/upright", "confidence": 0.45}
            return {"label": "unknown", "confidence": 0.2}

        torso_angle = 0.0
        if shoulder is not None and hip is not None:
            dx = float(hip[0] - shoulder[0])
            dy = float(hip[1] - shoulder[1])
            torso_angle = float(np.degrees(np.arctan2(abs(dx), max(abs(dy), 1e-6))))

        if box_width > box_height * 1.15 and torso_angle > 55:
            return {"label": "lying/fallen", "confidence": 0.78}

        if shoulder is not None and hip is not None and torso_angle > 38:
            return {"label": "bending/leaning", "confidence": 0.72}

        if hip is not None and knee is not None:
            hip_to_knee = float(knee[1] - hip[1])
            if hip_to_knee < box_height * 0.22:
                return {"label": "sitting/crouching", "confidence": 0.70}

        if shoulder is not None and hip is not None and ankle is not None and torso_angle <= 30:
            leg_length = float(np.linalg.norm(ankle - hip))
            if leg_length >= box_height * 0.35:
                return {"label": "standing", "confidence": 0.75}

        return {"label": "unknown", "confidence": 0.35}

    def _estimate_poses(self, frame):
        if self.pose_model is None:
            return []

        results = self.pose_model.predict(source=frame, imgsz=self.inference_size, verbose=False)
        result = results[0]
        if result.boxes is None or result.keypoints is None or result.boxes.xyxy is None:
            return []

        boxes = result.boxes.xyxy.cpu().numpy()
        keypoints = result.keypoints.xy.cpu().numpy()
        confidences = None
        if result.keypoints.conf is not None:
            confidences = result.keypoints.conf.cpu().numpy()

        estimates = []
        for index, pose_box in enumerate(boxes):
            pose_confidences = None if confidences is None else confidences[index]
            posture = self._classify_posture(pose_box, keypoints[index], pose_confidences)
            estimates.append(
                {
                    "bbox": pose_box,
                    "posture": posture,
                    "keypoints": keypoints[index],
                    "confidences": pose_confidences,
                }
            )
        return estimates

    def _detect_sharp_objects(self, frame):
        if not self.enable_weapon_detection:
            return []

        detections = []
        if self.weapon_model is not None:
            weapon_results = self.weapon_model.predict(
                source=frame,
                conf=self.weapon_confidence,
                imgsz=self.inference_size,
                verbose=False,
            )
            weapon_result = weapon_results[0]
            if weapon_result.boxes is not None and weapon_result.boxes.xyxy is not None:
                boxes = weapon_result.boxes.xyxy.cpu().numpy()
                classes = weapon_result.boxes.cls.cpu().numpy().astype(int)
                confidences = weapon_result.boxes.conf.cpu().numpy()
                names = weapon_result.names

                for box, class_id, confidence in zip(boxes, classes, confidences):
                    label = str(names.get(int(class_id), f"class_{class_id}"))
                    if any(keyword in label.lower() for keyword in WEAPON_KEYWORDS):
                        detections.append(
                            {
                                "bbox": box,
                                "label": label,
                                "confidence": float(confidence),
                                "source": "weapon-model",
                            }
                        )

        if not self.enable_coco_sharp_fallback:
            return self._confirmed_weapon_detections(detections)

        results = self.model.predict(
            source=frame,
            classes=list(SHARP_OBJECT_CLASSES.keys()),
            conf=self.weapon_confidence,
            imgsz=self.inference_size,
            verbose=False,
        )
        result = results[0]
        if result.boxes is None or result.boxes.xyxy is None:
            return detections

        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()

        for box, class_id, confidence in zip(boxes, classes, confidences):
            label = SHARP_OBJECT_CLASSES.get(class_id, f"class_{class_id}")
            duplicate = any(self._iou(box, item["bbox"]) >= 0.45 for item in detections)
            if not duplicate:
                detections.append(
                    {
                        "bbox": box,
                        "label": label,
                        "confidence": float(confidence),
                        "source": "coco-sharp",
                    }
                )
        return self._confirmed_weapon_detections(detections)

    def _detect_cell_phones(self, frame):
        if not self.enable_exam_cheating:
            return []

        results = self.model.predict(
            source=frame,
            classes=[67],
            conf=0.35,
            imgsz=self.inference_size,
            verbose=False,
        )
        result = results[0]
        if result.boxes is None or result.boxes.xyxy is None:
            return []

        detections = []
        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        for box, confidence in zip(boxes, confidences):
            detections.append(
                {
                    "bbox": box,
                    "label": "cell phone",
                    "confidence": float(confidence),
                }
            )
        return detections

    @staticmethod
    def _weapon_candidate_key(detection: dict[str, Any]) -> str:
        x1, y1, x2, y2 = detection["bbox"]
        center_x = int(((x1 + x2) / 2) // 80)
        center_y = int(((y1 + y2) / 2) // 80)
        return f"{detection['label'].lower()}:{center_x}:{center_y}"

    def _confirmed_weapon_detections(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen_keys = set()
        confirmed = []

        for detection in detections:
            key = self._weapon_candidate_key(detection)
            seen_keys.add(key)
            previous = self.weapon_candidates.get(key, {"count": 0})
            count = previous["count"] + 1
            detection["stable_count"] = count
            self.weapon_candidates[key] = {"count": count, "detection": detection}

            if count >= self.weapon_confirm_frames:
                confirmed.append(detection)

        for key in list(self.weapon_candidates):
            if key not in seen_keys:
                self.weapon_candidates[key]["count"] -= 1
                if self.weapon_candidates[key]["count"] <= 0:
                    del self.weapon_candidates[key]

        return confirmed

    def _nearby_weapons(self, person_bbox: np.ndarray) -> list[dict[str, Any]]:
        nearby = []
        x1, y1, x2, y2 = person_bbox
        width = x2 - x1
        height = y2 - y1
        expanded = np.array(
            [
                max(0, x1 - width * 0.20),
                max(0, y1 - height * 0.20),
                x2 + width * 0.20,
                y2 + height * 0.20,
            ],
            dtype=float,
        )

        for weapon in self.last_weapons:
            if self._iou(expanded, weapon["bbox"]) > 0:
                nearby.append(
                    {
                        "label": weapon["label"],
                        "confidence": weapon["confidence"],
                        "bbox": weapon["bbox"].tolist(),
                    }
                )
        return nearby

    def _nearby_phones(self, person_bbox: np.ndarray) -> list[dict[str, Any]]:
        nearby = []
        for phone in self.last_phones:
            if self._iou(person_bbox, phone["bbox"]) > 0:
                nearby.append(
                    {
                        "label": phone["label"],
                        "confidence": phone["confidence"],
                        "bbox": phone["bbox"].tolist(),
                    }
                )
        return nearby

    @staticmethod
    def _draw_label(image, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
        x, y = origin
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thickness = 2
        (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
        y = max(height + baseline + 4, y)
        cv2.rectangle(
            image,
            (x, y - height - baseline - 6),
            (x + width + 8, y + baseline + 4),
            color,
            -1,
        )
        cv2.putText(image, text, (x + 4, y), font, scale, (255, 255, 255), thickness)

    def _update_motion(self, track_id: int, bbox: np.ndarray, now: float) -> dict[str, Any]:
        x1, y1, x2, y2 = bbox
        center_x = float((x1 + x2) / 2)
        center_y = float((y1 + y2) / 2)
        diagonal = float(max(1.0, np.hypot(x2 - x1, y2 - y1)))

        history = self.center_history.setdefault(track_id, deque(maxlen=45))
        history.append((now, center_x, center_y))

        if len(history) < 8:
            motion = {"label": "tracking", "score": 0.0}
            self.last_motion[track_id] = motion
            return motion

        _, first_x, first_y = history[0]
        displacement = float(np.hypot(center_x - first_x, center_y - first_y))
        normalized = displacement / diagonal

        if normalized <= 0.08:
            label = "stationary"
        elif normalized <= 0.22:
            label = "slow-moving"
        else:
            label = "moving"

        motion = {"label": label, "score": round(normalized, 3)}
        self.last_motion[track_id] = motion
        return motion

    @staticmethod
    def _pose_point(pose: dict[str, Any] | None, index: int, min_confidence: float = 0.25):
        if not pose or index >= len(pose["keypoints"]):
            return None
        confidences = pose.get("confidences")
        confidence = 1.0 if confidences is None else float(confidences[index])
        point = pose["keypoints"][index]
        if confidence < min_confidence or point[0] <= 0 or point[1] <= 0:
            return None
        return point

    def _detect_distress_signals(
        self,
        track_id: int,
        bbox: np.ndarray,
        posture: dict[str, Any],
        now: float | None = None,
        nearby_phones: list[dict[str, Any]] | None = None,
        frame_shape: tuple[int, int, int] | None = None,
    ) -> list[dict[str, Any]]:
        now = now or time.time()
        pose = self.last_pose_matches.get(track_id)
        raw_signals = []
        nose = self._pose_point(pose, 0)
        left_eye = self._pose_point(pose, 1)
        right_eye = self._pose_point(pose, 2)
        left_wrist = self._pose_point(pose, 9)
        right_wrist = self._pose_point(pose, 10)
        left_shoulder = self._pose_point(pose, 5)
        right_shoulder = self._pose_point(pose, 6)
        hip = self._midpoint(pose["keypoints"], pose.get("confidences"), (11, 12)) if pose else None
        shoulder = self._midpoint(
            pose["keypoints"],
            pose.get("confidences"),
            (5, 6),
        ) if pose else None

        if left_shoulder is not None and right_shoulder is not None and left_wrist is not None and right_wrist is not None:
            if left_wrist[1] < left_shoulder[1] and right_wrist[1] < right_shoulder[1]:
                raw_signals.append({"type": "DISTRESS_ARMS_RAISED", "tier": 2, "confidence": 0.72})

        if nose is not None and left_wrist is not None and right_wrist is not None:
            face_radius = max(28.0, float((bbox[2] - bbox[0]) * 0.18))
            if (
                np.linalg.norm(left_wrist - nose) < face_radius
                and np.linalg.norm(right_wrist - nose) < face_radius
            ):
                raw_signals.append({"type": "DISTRESS_FACE_COVERING", "tier": 2, "confidence": 0.68})

        if posture["label"] in {"sitting/crouching", "bending/leaning", "lying/fallen"}:
            raw_signals.append({"type": "DISTRESS_COWERING", "tier": 2, "confidence": posture["confidence"]})

        frame_height = frame_shape[0] if frame_shape is not None else None
        box_width = float(bbox[2] - bbox[0])
        box_height = float(bbox[3] - bbox[1])
        near_ground = frame_height is not None and (
            (hip is not None and hip[1] > frame_height * 0.70)
            or bbox[3] > frame_height * 0.88
        )
        horizontal_body = box_width > box_height * 1.05
        if posture["label"] == "lying/fallen" and near_ground and horizontal_body:
            raw_signals.append({"type": "FALL_DETECTED", "tier": 1, "confidence": max(0.80, posture["confidence"])})

        if self.enable_exam_cheating and pose is not None and nose is not None:
            x1, _, x2, y2 = bbox
            box_center_x = (x1 + x2) / 2
            nose_deviation = abs(float(nose[0] - box_center_x)) / max(1.0, float(x2 - x1))
            if nose_deviation > 0.18 or (
                left_eye is not None and right_eye is not None and abs(left_eye[1] - right_eye[1]) > (y2 - bbox[1]) * 0.04
            ):
                raw_signals.append({"type": "SUSPICIOUS_HEAD_TURN", "tier": 3, "confidence": min(0.90, 0.45 + nose_deviation)})

            if nearby_phones and shoulder is not None:
                looking_down = nose[1] > shoulder[1] + (bbox[3] - bbox[1]) * 0.08
                wrist_low = any(
                    wrist is not None and wrist[1] > shoulder[1] + (bbox[3] - bbox[1]) * 0.20
                    for wrist in (left_wrist, right_wrist)
                )
                if looking_down and wrist_low:
                    raw_signals.append({"type": "PHONE_USAGE", "tier": 3, "confidence": nearby_phones[0]["confidence"]})

        return self._update_pose_signal_state(track_id, raw_signals, now)

    def _update_pose_signal_state(
        self,
        track_id: int,
        raw_signals: list[dict[str, Any]],
        now: float,
    ) -> list[dict[str, Any]]:
        confirmed = []
        active = {signal["type"]: signal for signal in raw_signals}
        state = self.pose_signal_state.setdefault(track_id, {})

        for signal_type, signal in active.items():
            settings = POSE_SIGNAL_SETTINGS.get(signal_type, {"tier": signal["tier"], "seconds": 1.0, "frames": 1, "cooldown": self.pose_alert_cooldown_secs})
            item = state.setdefault(
                signal_type,
                {
                    "started_at": now,
                    "frames": 0,
                    "last_seen": now,
                    "last_alert": 0.0,
                },
            )
            item["frames"] += 1
            item["last_seen"] = now

            sustained = now - item["started_at"]
            enough_time = sustained >= float(settings.get("seconds", 0.0))
            enough_frames = item["frames"] >= int(settings.get("frames", 1))
            cooldown = float(settings.get("cooldown", self.pose_alert_cooldown_secs))
            if enough_time and enough_frames and now - item["last_alert"] >= cooldown:
                item["last_alert"] = now
                confirmed.append(
                    {
                        "type": signal_type,
                        "tier": int(settings.get("tier", signal["tier"])),
                        "confidence": signal.get("confidence", 0.65),
                        "duration": round(sustained, 1),
                    }
                )

        for signal_type in list(state):
            if signal_type not in active and now - state[signal_type].get("last_seen", 0.0) > 0.8:
                del state[signal_type]

        return confirmed

    @staticmethod
    def _classify_hand_signal(points: np.ndarray) -> str | None:
        finger_pairs = ((8, 6), (12, 10), (16, 14), (20, 18))
        fingers_closed = all(points[tip][1] > points[pip][1] for tip, pip in finger_pairs)
        fingers_open = sum(points[tip][1] < points[pip][1] for tip, pip in finger_pairs)

        palm_points = points[[0, 5, 9, 13, 17]]
        palm_min = palm_points.min(axis=0)
        palm_max = palm_points.max(axis=0)
        thumb_tip = points[4]
        palm_width = max(1.0, palm_max[0] - palm_min[0])
        palm_height = max(1.0, palm_max[1] - palm_min[1])
        thumb_inside_palm = (
            palm_min[0] - palm_width * 0.25 <= thumb_tip[0] <= palm_max[0] + palm_width * 0.25
            and palm_min[1] - palm_height * 0.25 <= thumb_tip[1] <= palm_max[1] + palm_height * 0.45
        )

        if fingers_open >= 3:
            return "OPEN_PALM"
        if fingers_closed and thumb_inside_palm:
            return "THUMB_TUCKED_FIST"
        return None

    def _estimate_hand_alerts(self, frame, now: float) -> list[dict[str, Any]]:
        if self.hand_landmarker is None or self.mp_image is None or self.mp_image_format is None:
            return []

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self.mp_image(image_format=self.mp_image_format, data=np.ascontiguousarray(rgb))
        result = self.hand_landmarker.detect(image)

        height, width = frame.shape[:2]
        alerts = []
        for hand_landmarks in result.hand_landmarks:
            points = np.array([[lm.x * width, lm.y * height] for lm in hand_landmarks], dtype=float)
            signal = self._classify_hand_signal(points)
            if signal == "OPEN_PALM":
                self.open_palm_seen_until = now + 4.0
            elif signal == "THUMB_TUCKED_FIST" and now <= self.open_palm_seen_until:
                x1, y1 = points.min(axis=0)
                x2, y2 = points.max(axis=0)
                alerts.append(
                    {
                        "type": "SILENT_SOS",
                        "tier": 1,
                        "confidence": 0.82,
                        "bbox": np.array([x1, y1, x2, y2], dtype=float),
                    }
                )
        return alerts

    @staticmethod
    def _centroid_inside_zone(bbox: np.ndarray, zone_points: list[tuple[int, int]] | None) -> bool:
        if not zone_points:
            return True
        x1, y1, x2, y2 = bbox
        centroid = (float((x1 + x2) / 2), float((y1 + y2) / 2))
        polygon = np.array(zone_points, dtype=np.int32)
        return cv2.pointPolygonTest(polygon, centroid, False) >= 0

    def _draw_zone(self, frame) -> None:
        if not self.zone_points:
            return
        polygon = np.array(self.zone_points, dtype=np.int32)
        cv2.polylines(frame, [polygon], isClosed=True, color=(255, 180, 30), thickness=2)
        self._draw_label(frame, "MONITORED ZONE", tuple(polygon[0]), (255, 180, 30))

    def _draw_pose_skeleton(self, frame, pose: dict[str, Any] | None, color: tuple[int, int, int]) -> None:
        if not pose:
            return
        keypoints = pose["keypoints"]
        confidences = pose.get("confidences")
        for start, end in POSE_CONNECTIONS:
            p1 = self._pose_point(pose, start, 0.30)
            p2 = self._pose_point(pose, end, 0.30)
            if p1 is not None and p2 is not None:
                cv2.line(frame, tuple(p1.astype(int)), tuple(p2.astype(int)), color, 2)
        for index, point in enumerate(keypoints):
            confidence = 1.0 if confidences is None else float(confidences[index])
            if confidence >= 0.30 and point[0] > 0 and point[1] > 0:
                cv2.circle(frame, tuple(point.astype(int)), 3, color, -1)

    @staticmethod
    def _center_and_diag(bbox: np.ndarray):
        x1, y1, x2, y2 = bbox
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=float)
        diag = float(max(1.0, np.hypot(x2 - x1, y2 - y1)))
        return center, diag

    def _people_close(self, bbox_a: np.ndarray, bbox_b: np.ndarray) -> bool:
        center_a, diag_a = self._center_and_diag(bbox_a)
        center_b, diag_b = self._center_and_diag(bbox_b)
        distance = float(np.linalg.norm(center_a - center_b))
        return distance < max(diag_a, diag_b) * 0.85 or self._iou(bbox_a, bbox_b) > 0.02

    def _arm_reaches_toward(self, track_id: int, target_bbox: np.ndarray) -> bool:
        pose = self.last_pose_matches.get(track_id)
        left_wrist = self._pose_point(pose, 9)
        right_wrist = self._pose_point(pose, 10)
        target_center, target_diag = self._center_and_diag(target_bbox)
        for wrist in (left_wrist, right_wrist):
            if wrist is not None and np.linalg.norm(wrist - target_center) < target_diag * 0.45:
                return True
        return False

    def _analyze_threats(self, people: list[dict[str, Any]]) -> list[dict[str, Any]]:
        threats = []
        for person in people:
            if person["nearby_weapons"]:
                weapon_names = ",".join(item["label"] for item in person["nearby_weapons"])
                threats.append(
                    {
                        "tier": 1,
                        "type": "WEAPON_PROXIMITY",
                        "track_ids": [person["id"]],
                        "label": f"CRITICAL WEAPON:{weapon_names}",
                    }
                )

            for signal in person["distress_signals"]:
                threats.append(
                    {
                        "tier": signal["tier"],
                        "type": signal["type"],
                        "track_ids": [person["id"]],
                        "label": signal["type"].replace("_", " "),
                    }
                )

            for hand_alert in person["hand_alerts"]:
                threats.append(
                    {
                        "tier": hand_alert["tier"],
                        "type": hand_alert["type"],
                        "track_ids": [person["id"]],
                        "label": hand_alert["type"].replace("_", " "),
                    }
                )

        for index, person_a in enumerate(people):
            close_neighbors = []
            for person_b in people:
                if person_a["id"] == person_b["id"]:
                    continue
                if self._people_close(person_a["bbox"], person_b["bbox"]):
                    close_neighbors.append(person_b["id"])

            if len(close_neighbors) >= 3:
                threats.append(
                    {
                        "tier": 2,
                        "type": "PERSON_SURROUNDED_GROUP",
                        "track_ids": [person_a["id"], *close_neighbors],
                        "label": f"HIGH SURROUNDED BY {len(close_neighbors)}",
                    }
                )

            for person_b in people[index + 1:]:
                if not self._people_close(person_a["bbox"], person_b["bbox"]):
                    continue

                weapon_involved = bool(person_a["nearby_weapons"] or person_b["nearby_weapons"])
                fast_contact = (
                    person_a["motion"]["label"] in {"moving", "slow-moving"}
                    or person_b["motion"]["label"] in {"moving", "slow-moving"}
                )
                reaching = (
                    self._arm_reaches_toward(person_a["id"], person_b["bbox"])
                    or self._arm_reaches_toward(person_b["id"], person_a["bbox"])
                )

                if weapon_involved:
                    threats.append(
                        {
                            "tier": 1,
                            "type": "ARMED_ASSAULT_RISK",
                            "track_ids": [person_a["id"], person_b["id"]],
                            "label": "CRITICAL ARMED ASSAULT RISK",
                        }
                    )
                elif fast_contact and reaching:
                    threats.append(
                        {
                            "tier": 2,
                            "type": "PHYSICAL_ASSAULT_RISK",
                            "track_ids": [person_a["id"], person_b["id"]],
                            "label": "HIGH PHYSICAL ASSAULT RISK",
                        }
                    )

        unique = {}
        for threat in threats:
            key = (threat["type"], tuple(sorted(threat["track_ids"])))
            unique[key] = threat
        return list(unique.values())

    def process_frame(self, frame):
        detection_frame = frame
        if self.frame_index % self.night_interval == 0:
            detection_frame = self.nightwatch.prepare_frame(frame)
            self.nightwatch.detect_people(
                detection_frame,
                conf=0.35,
                imgsz=self.inference_size,
            )

        results = self.model.track(
            source=detection_frame,
            persist=True,
            classes=[0],
            tracker=self.tracker_config,
            imgsz=self.inference_size,
            verbose=False,
        )

        now = time.time()
        self.frame_index += 1
        loiterers = []
        people = []
        self.current_threats = []
        self.current_people = {}
        result = results[0]
        pose_estimates = []
        if self.pose_model is not None and self.frame_index % self.pose_interval == 0:
            pose_estimates = self._estimate_poses(detection_frame)
        if self.enable_weapon_detection and self.frame_index % self.weapon_interval == 0:
            self.last_weapons = self._detect_sharp_objects(detection_frame)
        if self.enable_exam_cheating and self.frame_index % self.weapon_interval == 0:
            self.last_phones = self._detect_cell_phones(detection_frame)
        if self.hand_landmarker is not None and self.frame_index % self.hand_interval == 0:
            self.last_hand_alerts = self._estimate_hand_alerts(frame, now)

        if result.boxes.id is not None:
            boxes = result.boxes
            track_ids = boxes.id.cpu().numpy()

            for index, raw_track_id in enumerate(track_ids):
                track_id = int(raw_track_id)
                bbox = boxes.xyxy[index].cpu().numpy()
                if pose_estimates:
                    best_pose = max(
                        pose_estimates,
                        key=lambda item: self._iou(bbox, item["bbox"]),
                        default=None,
                    )
                    if best_pose is not None and self._iou(bbox, best_pose["bbox"]) >= 0.20:
                        self.last_postures[track_id] = best_pose["posture"]
                        self.last_pose_matches[track_id] = best_pose

                posture = self.last_postures.get(
                    track_id,
                    {"label": "unknown", "confidence": 0.0},
                )
                motion = self._update_motion(track_id, bbox, now)
                inside_zone = self._centroid_inside_zone(bbox, self.zone_points)
                nearby_weapons = self._nearby_weapons(bbox)
                nearby_phones = self._nearby_phones(bbox)
                hand_alerts = [
                    alert for alert in self.last_hand_alerts if self._iou(bbox, alert["bbox"]) > 0
                ]
                raw_hand_signal = [
                    {"type": "SILENT_SOS", "tier": 1, "confidence": alert["confidence"]}
                    for alert in hand_alerts
                ]
                distress_signals = self._detect_distress_signals(
                    track_id,
                    bbox,
                    posture,
                    now,
                    nearby_phones,
                    frame.shape,
                )
                if raw_hand_signal:
                    distress_signals.extend(self._update_pose_signal_state(track_id, raw_hand_signal, now))

                if track_id not in self.first_seen:
                    self.first_seen[track_id] = now

                if inside_zone and motion["label"] == "stationary":
                    if track_id not in self.stationary_since:
                        self.stationary_since[track_id] = now
                    duration = now - self.stationary_since[track_id]
                else:
                    self.stationary_since.pop(track_id, None)
                    self.alerted.discard(track_id)
                    duration = 0.0

                self.stationary_duration[track_id] = duration
                people.append(
                    {
                        "id": track_id,
                        "bbox": bbox,
                        "posture": posture,
                        "motion": motion,
                        "inside_zone": inside_zone,
                        "nearby_weapons": nearby_weapons,
                        "nearby_phones": nearby_phones,
                        "distress_signals": distress_signals,
                        "hand_alerts": [],
                    }
                )
                self.current_people[track_id] = {
                    "bbox": bbox.tolist(),
                    "posture": posture["label"],
                    "motion": motion["label"],
                    "inside_zone": inside_zone,
                    "nearby_weapons": nearby_weapons,
                    "nearby_phones": nearby_phones,
                    "distress_signals": distress_signals,
                }

                if self.enable_loitering and inside_zone and duration >= self.threshold:
                    loiterer = {
                        "id": track_id,
                        "duration": round(duration, 1),
                        "bbox": bbox.tolist(),
                        "posture": posture["label"],
                        "posture_confidence": posture["confidence"],
                        "motion": motion["label"],
                        "motion_score": motion["score"],
                        "nearby_weapons": nearby_weapons,
                        "distress_signals": distress_signals,
                        "inside_zone": inside_zone,
                    }
                    loiterers.append(loiterer)

                    if track_id not in self.alerted:
                        self.alerted.add(track_id)
                        self._fire(track_id, duration, bbox, frame, posture, nearby_weapons)

            self.current_threats = self._analyze_threats(people)
            for index, shadow in enumerate(self.nightwatch.last_shadows[:3]):
                shadow_id = 9000 + index
                self.current_threats.append(
                    {
                        "tier": 3,
                        "type": "SHADOW_MOTION",
                        "track_ids": [shadow_id],
                        "label": f"SHADOW MOTION area={int(shadow['area'])}",
                    }
                )
                self.current_people[shadow_id] = {
                    "bbox": shadow["bbox"].tolist(),
                    "posture": "shadow",
                    "motion": "moving-shadow",
                    "nearby_weapons": [],
                }

        annotated = result.plot()
        self.nightwatch.render(annotated)
        self._draw_zone(annotated)

        if result.boxes.id is not None:
            boxes = result.boxes
            track_ids = boxes.id.cpu().numpy()
            for index, raw_track_id in enumerate(track_ids):
                track_id = int(raw_track_id)
                bbox = boxes.xyxy[index].cpu().numpy()
                x1, y1, x2, y2 = [int(value) for value in bbox]
                duration = self.stationary_duration.get(track_id, 0.0)
                posture = self.last_postures.get(
                    track_id,
                    {"label": "unknown", "confidence": 0.0},
                )
                motion = self.last_motion.get(track_id, {"label": "tracking", "score": 0.0})
                nearby_weapons = self._nearby_weapons(bbox)
                inside_zone = self._centroid_inside_zone(bbox, self.zone_points)
                distress_signals = self.current_people.get(track_id, {}).get("distress_signals", [])
                person_threats = [
                    threat
                    for threat in self.current_threats
                    if track_id in threat["track_ids"]
                ]
                is_loitering = duration >= self.threshold and inside_zone
                is_loitering = self.enable_loitering and is_loitering
                critical = any(threat["tier"] == 1 for threat in person_threats)
                high = any(threat["tier"] == 2 for threat in person_threats) or distress_signals
                color = (0, 0, 255) if critical or is_loitering or nearby_weapons else (0, 165, 255) if high else (0, 170, 0)
                status = "LOITERING" if is_loitering else "watching" if inside_zone else "outside-zone"
                weapon_label = ""
                if nearby_weapons:
                    weapon_names = ",".join(item["label"] for item in nearby_weapons)
                    weapon_label = f" | WEAPON:{weapon_names}"
                threat_label = ""
                if person_threats:
                    threat_label = " | " + person_threats[0]["label"]
                elif distress_signals:
                    threat_label = " | " + distress_signals[0]["type"].replace("_", " ")

                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                self._draw_pose_skeleton(annotated, self.last_pose_matches.get(track_id), color)
                self._draw_label(
                    annotated,
                    (
                        f"ID:{track_id} | {duration:.0f}s | {posture['label']} | "
                        f"{motion['label']} | {status}{weapon_label}{threat_label}"
                    ),
                    (x1, y1 - 10),
                    color,
                )

        if self.abandoned_tracker is not None:
            tracked_persons = {}
            for track_id, person in self.current_people.items():
                x1, y1, x2, y2 = [int(value) for value in person["bbox"]]
                tracked_persons[track_id] = (int((x1 + x2) / 2), int((y1 + y2) / 2))

            annotated = self.abandoned_tracker.update(frame, annotated, tracked_persons)
            self.current_threats.extend(self.abandoned_tracker.active_threats())
            self.current_people.update(self.abandoned_tracker.objects_for_alerts())

        for weapon in self.last_weapons:
            x1, y1, x2, y2 = [int(value) for value in weapon["bbox"]]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
            self._draw_label(
                annotated,
                f"SHARP OBJECT: {weapon['label']} {weapon['confidence']:.2f}",
                (x1, y1 - 8),
                (0, 0, 255),
            )

        for phone in self.last_phones:
            x1, y1, x2, y2 = [int(value) for value in phone["bbox"]]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 165, 255), 2)
            self._draw_label(
                annotated,
                f"PHONE {phone['confidence']:.2f}",
                (x1, y1 - 8),
                (0, 165, 255),
            )

        return annotated, loiterers

    def reset_track(self, track_id: int) -> None:
        self.first_seen.pop(track_id, None)
        self.stationary_since.pop(track_id, None)
        self.stationary_duration.pop(track_id, None)
        self.alerted.discard(track_id)
