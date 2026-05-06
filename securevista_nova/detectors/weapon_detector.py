"""
weapon_detector.py — SecureVista Advanced Upgrade
Upgraded weapon detector with:
  - Dark-mode lower confidence threshold
  - Human-weapon association (IoU-based)
  - Threat context: WEAPON_RAISED, AGGRESSIVE_APPROACH
  - Reduced false positives for non-threatening rod/stick shapes
"""

import cv2
import numpy as np


# Classes considered lower-threat (still flagged but at tier 2 not 1)
_LOW_TIER_CLASSES = {"stick", "rod", "pipe", "umbrella", "cane"}

# Classes considered high-threat regardless
_HIGH_TIER_CLASSES = {"gun", "pistol", "rifle", "knife", "blade", "sword", "machete"}


class WeaponDetector:
    def __init__(self, config, model_registry=None):
        self.config         = config
        self.model_registry = model_registry
        thr = config.get("thresholds", {})
        self.confidence        = float(thr.get("weapon_confidence", 0.55))
        self.dark_confidence   = max(0.35, self.confidence - 0.12)  # lower in dark mode
        self.confirm_frames    = int(thr.get("weapon_confirm_frames", 3))
        self.imgsz             = int(config.get("performance", {}).get("yolo_imgsz", 416))
        self.seen_frames       = 0
        self.names             = {}
        # Centroid history for aggressive-approach detection
        self._weapon_centroids: list[tuple[int, int]] = []

    # ------------------------------------------------------------------
    def process(self, frame, night_mode=False, light_mode="bright", person_tracks=None):
        """
        Parameters
        ----------
        frame         : BGR frame
        night_mode    : bool
        light_mode    : str
        person_tracks : dict of track_id -> track_info (for human-weapon association)

        Returns
        -------
        dict with frame, detections, alerts, enabled
        """
        alerts     = []
        detections = []
        model = self.model_registry.get_yolo("weapon") if self.model_registry else None
        if model is None:
            return {"frame": frame, "detections": detections, "alerts": alerts, "enabled": False}

        # Lower threshold in dark/medium-dark scene
        conf_threshold = (
            self.dark_confidence
            if light_mode in ("medium_dark", "extreme_dark")
            else self.confidence
        )

        try:
            result = model(frame, verbose=False, imgsz=self.imgsz)[0]
        except Exception as exc:
            print(f"NOVA warning: weapon inference failed: {exc}")
            return {"frame": frame, "detections": detections, "alerts": alerts, "enabled": True}

        self.names = getattr(result, "names", self.names) or self.names

        frame_h, frame_w = frame.shape[:2]

        for box in result.boxes:
            conf   = float(box.conf[0])
            cls_id = int(box.cls[0])
            name   = str(self.names.get(cls_id, cls_id)).lower()

            if conf < conf_threshold:
                continue

            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Determine threat tier based on class name
            if any(h in name for h in _HIGH_TIER_CLASSES):
                tier = 1
            elif any(l in name for l in _LOW_TIER_CLASSES):
                tier = 2
            else:
                tier = 1   # unknown weapon class → high priority

            det = {
                "bbox":        [x1, y1, x2, y2],
                "centroid":    (cx, cy),
                "class_name":  name,
                "confidence":  conf,
                "tier":        tier,
            }

            # Human-weapon association
            associated_person = self._find_associated_person(det, person_tracks)
            det["person_id"] = associated_person

            # Check if weapon is raised (upper third of frame or upper half of person)
            weapon_raised = False
            if associated_person and person_tracks:
                p_info = person_tracks.get(str(associated_person))
                if p_info:
                    px1, py1, px2, py2 = [int(v) for v in p_info["bbox"]]
                    person_h = max(1, py2 - py1)
                    if cy < py1 + person_h * 0.4:
                        weapon_raised = True
            elif cy < frame_h * 0.35:
                weapon_raised = True

            det["raised"] = weapon_raised

            detections.append(det)

            # Draw
            color = (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            label_parts = [f"WEAPON:{name} {conf:.2f}"]
            if weapon_raised:
                label_parts.append("RAISED!")
            cv2.putText(frame, " ".join(label_parts),
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        # Centroid history for approach detection
        current_centroids = [d["centroid"] for d in detections]
        is_approaching    = self._check_aggressive_approach(current_centroids, frame_w, frame_h)
        self._weapon_centroids = current_centroids

        # Frame confirmation counter
        self.seen_frames = self.seen_frames + 1 if detections else 0

        if self.seen_frames >= self.confirm_frames:
            base_alert = {
                "alert_type":  "WEAPON",
                "tier":        1,
                "description": (
                    f"Weapon confirmed across {self.confirm_frames} frames"
                    + (" (dark scene)" if night_mode else "")
                ),
                "payload":     {
                    "detections":   detections,
                    "night_mode":   night_mode,
                    "light_mode":   light_mode,
                },
            }
            # Associate track_id if single person linked
            person_ids = [d["person_id"] for d in detections if d["person_id"] is not None]
            if len(set(person_ids)) == 1:
                base_alert["track_id"] = person_ids[0]

            alerts.append(base_alert)

            # Weapon-raised sub-alert
            raised = [d for d in detections if d.get("raised")]
            if raised:
                alerts.append({
                    "alert_type":  "WEAPON_RAISED",
                    "tier":        1,
                    "description": "Weapon raised — high threat posture detected",
                    "payload":     {"raised_detections": raised},
                    "track_id":    raised[0].get("person_id"),
                })

            # Aggressive approach sub-alert
            if is_approaching:
                alerts.append({
                    "alert_type":  "AGGRESSIVE_APPROACH",
                    "tier":        1,
                    "description": "Armed person approaching camera (aggressive approach behavior)",
                    "payload":     {"centroids": current_centroids},
                })

        return {"frame": frame, "detections": detections, "alerts": alerts, "enabled": True}

    # ------------------------------------------------------------------
    def _find_associated_person(self, det, person_tracks):
        """Return track_id of person whose bbox overlaps with weapon bbox (IoU > 0.05)."""
        if not person_tracks:
            return None
        wx1, wy1, wx2, wy2 = det["bbox"]
        best_id  = None
        best_iou = 0.05   # minimum IoU to associate

        for tid_str, info in person_tracks.items():
            px1, py1, px2, py2 = [int(v) for v in info["bbox"]]
            ix1 = max(wx1, px1); iy1 = max(wy1, py1)
            ix2 = min(wx2, px2); iy2 = min(wy2, py2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter == 0:
                continue
            w_area = max(1, (wx2 - wx1) * (wy2 - wy1))
            iou    = inter / w_area
            if iou > best_iou:
                best_iou = iou
                best_id  = int(tid_str)

        return best_id

    # ------------------------------------------------------------------
    def _check_aggressive_approach(self, current_centroids, frame_w, frame_h):
        """
        Detect if a weapon is moving toward the frame center
        (centroid moving closer to center = aggressive approach).
        """
        if not self._weapon_centroids or not current_centroids:
            return False
        cx_frame = frame_w // 2
        cy_frame = frame_h // 2
        for prev in self._weapon_centroids:
            for curr in current_centroids:
                prev_dist = ((prev[0] - cx_frame) ** 2 + (prev[1] - cy_frame) ** 2) ** 0.5
                curr_dist = ((curr[0] - cx_frame) ** 2 + (curr[1] - cy_frame) ** 2) ** 0.5
                if curr_dist < prev_dist - 15:   # moved at least 15px closer
                    return True
        return False
