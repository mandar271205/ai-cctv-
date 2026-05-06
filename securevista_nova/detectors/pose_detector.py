"""
pose_detector.py — SecureVista Advanced Upgrade
Upgraded pose detection with dark-mode awareness, crouching/distress alerts,
and keypoint-based hand-raise detection.
"""

import cv2

try:
    from modules.posture_classifier import PostureClassifier
except Exception:
    PostureClassifier = None


# Postures that warrant alerts and their alert types
_ALERT_POSTURES = {
    "Fallen":                ("FALL",            1),
    "Raised Arms / Distress": ("DISTRESS",        1),
}

_DARK_ALERT_POSTURES = {
    "Crouching":             ("CROUCHING_IN_DARK", 2),
    "Fallen":                ("FALL",              1),
    "Raised Arms / Distress": ("DISTRESS_DARK",    1),
}

# Color per posture label (BGR)
_POSTURE_COLORS = {
    "Standing":               (0,   255, 255),
    "Crouching":              (0,   165, 255),
    "Fallen":                 (0,   0,   255),
    "Sitting":                (200, 200, 0),
    "Running":                (0,   255, 128),
    "Raised Arms / Distress": (0,   0,   255),
    "Analyzing...":           (180, 180, 180),
    "Pose unavailable":       (100, 100, 100),
}


class PoseDetector:
    def __init__(self, config, model_registry=None):
        self.config         = config
        self.model_registry = model_registry
        self.classifier     = PostureClassifier() if PostureClassifier is not None else None
        self.fall_aspect_ratio = 1.5
        self.imgsz    = int(config.get("performance", {}).get("yolo_imgsz", 416))
        self.interval = max(1, int(config.get("performance", {}).get("secondary_model_every_n_frames", 10)))
        self.dark_conf_threshold = 0.28   # lower confidence for dark-mode YOLO pose
        self.normal_conf_threshold = 0.35
        self.cached_pose_boxes = []

    # ------------------------------------------------------------------
    def process(self, frame, tracks, frame_index=0, night_mode=False, light_mode="bright"):
        """
        Process pose detection for all tracked persons.

        Parameters
        ----------
        frame       : BGR frame
        tracks      : dict of track_id -> track_info from PersonTracker
        frame_index : int
        night_mode  : bool — triggers dark-mode alert types
        light_mode  : str — "bright" | "medium_dark" | "extreme_dark"
        """
        alerts   = []
        postures = {}

        # Use lower confidence in dark scenes for better recall
        conf_threshold = (
            self.dark_conf_threshold if light_mode in ("medium_dark", "extreme_dark")
            else self.normal_conf_threshold
        )

        yolo_pose = self.model_registry.get_yolo("pose") if self.model_registry else None
        if yolo_pose is not None:
            result = self._process_yolo_pose(
                frame, yolo_pose, frame_index, night_mode, light_mode, conf_threshold
            )
            return result

        # --- MediaPipe / bbox fallback path ---
        for track_id_str, info in tracks.items():
            track_id = int(track_id_str)
            bbox     = [int(v) for v in info["bbox"]]
            x1, y1, x2, y2 = bbox

            if self.classifier is not None:
                posture, _ = self.classifier.classify_posture(frame, bbox)
            else:
                posture = self._aspect_fallback(bbox)

            postures[track_id_str] = posture
            color = _POSTURE_COLORS.get(posture, (0, 255, 255))

            cv2.putText(
                frame, posture,
                (x1, min(frame.shape[0] - 8, y2 + 22)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )

            # Emit alerts based on posture + context
            alert_map = _DARK_ALERT_POSTURES if night_mode else _ALERT_POSTURES
            if posture in alert_map:
                alert_type, tier = alert_map[posture]
                alerts.append({
                    "alert_type":  alert_type,
                    "tier":        tier,
                    "track_id":    track_id,
                    "description": f"{posture} detected for person ID {track_id}" + (
                        " (dark scene)" if night_mode else ""
                    ),
                    "payload":     {"posture": posture, "bbox": bbox, "night_mode": night_mode},
                })

            # Bbox aspect-ratio fall check (fast, no model needed)
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            if (w / h) >= self.fall_aspect_ratio and posture not in ("Fallen",):
                alerts.append({
                    "alert_type":  "FALL",
                    "tier":        1,
                    "track_id":    track_id,
                    "description": f"Possible fall detected for person ID {track_id}",
                    "payload":     {"aspect_ratio": round(w / h, 2), "bbox": bbox},
                })

        return {"frame": frame, "postures": postures, "alerts": alerts}

    # ------------------------------------------------------------------
    def _process_yolo_pose(self, frame, model, frame_index, night_mode, light_mode, conf_threshold):
        alerts   = []
        postures = {}

        if frame_index % self.interval == 0:
            self.cached_pose_boxes = []
            try:
                result = model(frame, verbose=False, imgsz=self.imgsz, conf=conf_threshold)[0]
                for index, box in enumerate(result.boxes):
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    conf = float(box.conf[0])
                    keypoints = []
                    if getattr(result, "keypoints", None) is not None and result.keypoints.xy is not None:
                        try:
                            keypoints = result.keypoints.xy[index].cpu().numpy().astype(int).tolist()
                        except Exception:
                            keypoints = []
                    self.cached_pose_boxes.append({
                        "bbox":       [x1, y1, x2, y2],
                        "confidence": conf,
                        "keypoints":  keypoints,
                    })
            except Exception as exc:
                print(f"NOVA warning: pose inference failed: {exc}")

        for index, pose in enumerate(self.cached_pose_boxes):
            x1, y1, x2, y2 = pose["bbox"]
            kpts = pose.get("keypoints", [])
            posture_label = self._classify_from_keypoints(kpts, pose["bbox"])
            postures[str(index)] = posture_label

            color = _POSTURE_COLORS.get(posture_label, (255, 200, 0))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{posture_label} {pose['confidence']:.2f}",
                (x1, min(frame.shape[0] - 8, y2 + 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
            )
            for point in kpts:
                if len(point) >= 2 and point[0] > 0 and point[1] > 0:
                    cv2.circle(frame, (point[0], point[1]), 2, color, -1)

            # Alerts
            alert_map = _DARK_ALERT_POSTURES if night_mode else _ALERT_POSTURES
            if posture_label in alert_map:
                alert_type, tier = alert_map[posture_label]
                alerts.append({
                    "alert_type":  alert_type,
                    "tier":        tier,
                    "track_id":    index,
                    "description": f"{posture_label} detected by YOLO-pose (body {index})" + (
                        " [dark scene]" if night_mode else ""
                    ),
                    "payload":     {"posture": posture_label, "confidence": pose["confidence"], "night_mode": night_mode},
                })

            # Bbox aspect check
            w = max(1, x2 - x1)
            h = max(1, y2 - y1)
            if (w / h) >= self.fall_aspect_ratio:
                alerts.append({
                    "alert_type":  "FALL",
                    "tier":        1,
                    "track_id":    index,
                    "description": f"Possible fall detected by YOLO-pose for body {index}",
                    "payload":     {"aspect_ratio": round(w / h, 2), "pose_confidence": pose["confidence"]},
                })

        return {"frame": frame, "postures": postures, "alerts": alerts}

    # ------------------------------------------------------------------
    def _classify_from_keypoints(self, keypoints, bbox):
        """
        Classify posture from YOLO-pose keypoints array.
        Keypoints order (COCO): 0=nose, 5=L_shoulder, 6=R_shoulder,
        11=L_hip, 12=R_hip, 13=L_knee, 14=R_knee, 15=L_ankle, 16=R_ankle,
        9=L_wrist, 10=R_wrist
        """
        if not keypoints or len(keypoints) < 17:
            return self._aspect_fallback(bbox)

        def kp(idx):
            return keypoints[idx] if idx < len(keypoints) else [0, 0]

        nose       = kp(0)
        l_shoulder = kp(5);  r_shoulder = kp(6)
        l_hip      = kp(11); r_hip      = kp(12)
        l_knee     = kp(13); r_knee     = kp(14)
        l_ankle    = kp(15); r_ankle    = kp(16)
        l_wrist    = kp(9);  r_wrist    = kp(10)

        def y(p): return p[1] if p[1] > 0 else None
        def x(p): return p[0] if p[0] > 0 else None

        sh_y = (y(l_shoulder) or 0 + y(r_shoulder) or 0) / 2
        hp_y = (y(l_hip)      or 0 + y(r_hip)      or 0) / 2
        kn_y = (y(l_knee)     or 0 + y(r_knee)     or 0) / 2
        an_y = (y(l_ankle)    or 0 + y(r_ankle)    or 0) / 2
        wr_y = (y(l_wrist)    or 0 + y(r_wrist)    or 0) / 2

        # Distress: wrists above shoulders
        if wr_y > 0 and sh_y > 0 and wr_y < sh_y - 10:
            return "Raised Arms / Distress"

        # Fallen: shoulders ≈ hips vertically
        if sh_y > 0 and hp_y > 0 and abs(sh_y - hp_y) < 30:
            return "Fallen"

        # Crouching: knees near hips
        if kn_y > 0 and hp_y > 0 and abs(kn_y - hp_y) < 40:
            return "Crouching"

        return "Standing"

    # ------------------------------------------------------------------
    def _aspect_fallback(self, bbox):
        x1, y1, x2, y2 = bbox
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        if w / h > 1.5:
            return "Fallen"
        elif w / h > 0.85:
            return "Crouching"
        return "Standing"
