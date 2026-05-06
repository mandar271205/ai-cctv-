"""
shadow_detector.py — SecureVista NightWatch 2.0
Advanced Human Shadow Detection Engine.

Multi-layer motion analysis:
  1. MOG2 background subtraction (retained + improved)
  2. Dense optical flow (Farneback) for motion direction
  3. Human silhouette extraction (aspect ratio + head-shoulder)
  4. Shadow classification: human / object / vehicle / env_flicker
  5. Temporal centroid tracking for stable IDs across frames

Alert types emitted:
  HUMAN_IN_DARK          — human-shaped silhouette in night-mode scene
  SHADOW_HUMAN_MOVEMENT  — moving human shadow with optical flow confirmation
  DARK_ZONE_INTRUSION    — human entering or present in dark corner
  SUSPICIOUS_SILHOUETTE  — low-confidence human outline
"""

import cv2
import numpy as np
from collections import deque

from .human_silhouette import HumanSilhouetteDetector


class ShadowDetector:
    """Human-centric shadow + motion detector for dark-scene surveillance."""

    def __init__(self, config=None):
        config = config or {}
        thr    = config.get("thresholds", {})
        nw_cfg = config.get("nightwatch", {})

        self.min_area          = int(thr.get("shadow_min_area", 1200))
        self.human_shadow_conf = float(nw_cfg.get("human_shadow_conf", 0.45))
        self.dark_intrusion_conf = float(nw_cfg.get("dark_intrusion_conf", 0.50))
        self.human_shadow_det  = bool(nw_cfg.get("human_shadow_detection", True))
        self.silhouette_det    = bool(nw_cfg.get("silhouette_detection", True))

        # Background subtractor — increased history for better dark adaptation
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=400,
            varThreshold=20,
            detectShadows=True,
        )

        # Silhouette extractor
        self.silhouette_detector = HumanSilhouetteDetector(config)

        # Optical flow previous frame
        self._prev_gray = None

        # Temporal centroid tracking: track_id -> deque of (cx, cy)
        self._shadow_tracks: dict[int, deque] = {}
        self._next_id = 0
        self._max_track_dist = 80  # px — max jump between frames for same ID
        self._max_lost_frames = 10
        self._lost_counters: dict[int, int] = {}

    # ------------------------------------------------------------------
    def process(self, frame, night_mode=False):
        """
        Process a frame for human shadow/motion detection.

        Returns
        -------
        dict with keys:
          frame         — annotated BGR frame
          motion_boxes  — legacy list of [x1, y1, x2, y2, area]
          alerts        — list of structured alert dicts
          silhouettes   — list of silhouette detection dicts
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # --- 1. Background subtraction ---
        mask = self.subtractor.apply(frame)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        # --- 2. Optical flow (motion vectors) ---
        flow_magnitude = None
        if self._prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                self._prev_gray, gray,
                None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            flow_magnitude = mag  # shape HxW, float
        self._prev_gray = gray.copy()

        # --- 3. Silhouette extraction from mask ---
        silhouettes = []
        alerts      = []
        motion_boxes = []

        if self.human_shadow_det or self.silhouette_det:
            silhouettes = self.silhouette_detector.detect(mask, frame)

        # --- 4. Classify each silhouette and emit alerts ---
        confirmed_humans = []
        for s in silhouettes:
            x1, y1, x2, y2 = s["bbox"]
            cx, cy = s["centroid"]
            conf   = s["confidence"]
            label  = s["label"]

            # Check if this region has significant optical flow
            has_motion = False
            if flow_magnitude is not None:
                roi_flow = flow_magnitude[
                    max(0, y1):min(flow_magnitude.shape[0], y2),
                    max(0, x1):min(flow_magnitude.shape[1], x2),
                ]
                if roi_flow.size > 0 and float(roi_flow.mean()) > 1.5:
                    has_motion = True

            # Determine alert type
            if label == "HUMAN_SILHOUETTE" and conf >= self.human_shadow_conf:
                confirmed_humans.append(s)
                motion_boxes.append([x1, y1, x2, y2, s["area"]])

                if night_mode:
                    if has_motion:
                        alerts.append({
                            "alert_type":  "SHADOW_HUMAN_MOVEMENT",
                            "tier":        2,
                            "description": f"Human shadow moving in dark scene (conf={conf:.0%})",
                            "payload":     {"bbox": s["bbox"], "confidence": conf, "has_flow": True},
                        })
                    if conf >= self.dark_intrusion_conf:
                        alerts.append({
                            "alert_type":  "DARK_ZONE_INTRUSION",
                            "tier":        2,
                            "description": f"Human detected in dark zone (conf={conf:.0%})",
                            "payload":     {"bbox": s["bbox"], "confidence": conf},
                        })
                    else:
                        alerts.append({
                            "alert_type":  "HUMAN_IN_DARK",
                            "tier":        2,
                            "description": f"Human silhouette detected in low-light area (conf={conf:.0%})",
                            "payload":     {"bbox": s["bbox"], "confidence": conf},
                        })

            elif label == "SUSPICIOUS_SILHOUETTE":
                motion_boxes.append([x1, y1, x2, y2, s["area"]])
                if night_mode:
                    alerts.append({
                        "alert_type":  "SUSPICIOUS_SILHOUETTE",
                        "tier":        3,
                        "description": f"Possible human shape in shadow (conf={conf:.0%})",
                        "payload":     {"bbox": s["bbox"], "confidence": conf},
                    })

        # --- 5. Fallback: generic motion blobs (non-human shapes) ---
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            aspect = h / max(1, w)
            # Only add if not already captured by silhouette detector
            bbox_candidate = [x, y, x + w, y + h, int(area)]
            if aspect < 1.4 or not self.human_shadow_det:
                # Non-human shape — draw with legacy color
                cv2.rectangle(frame, (x, y), (x + w, y + h), (140, 80, 255), 1)
                cv2.putText(frame, "MOTION", (x, max(20, y - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (140, 80, 255), 1)
                if bbox_candidate not in motion_boxes:
                    motion_boxes.append(bbox_candidate)

        # --- 6. Draw silhouette annotations ---
        frame = self._draw_silhouettes(frame, silhouettes)

        # --- 7. Update temporal tracks ---
        self._update_tracks(confirmed_humans)

        return {
            "frame":        frame,
            "motion_boxes": motion_boxes,
            "alerts":       alerts,
            "silhouettes":  silhouettes,
        }

    # ------------------------------------------------------------------
    def _draw_silhouettes(self, frame, silhouettes):
        for s in silhouettes:
            x1, y1, x2, y2 = s["bbox"]
            conf  = s["confidence"]
            label = s["label"]

            if label == "HUMAN_SILHOUETTE":
                color     = (220, 220, 0)   # Cyan (BGR)
                box_label = f"HUMAN SHADOW {conf:.0%}"
            else:
                color     = (200, 0, 200)   # Purple
                box_label = f"SUSPICIOUS {conf:.0%}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, box_label, (x1, max(16, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

        return frame

    # ------------------------------------------------------------------
    def _update_tracks(self, silhouettes):
        """Maintain temporal centroid tracks for confirmed human silhouettes."""
        if not silhouettes:
            # Increment lost counters
            for tid in list(self._lost_counters):
                self._lost_counters[tid] = self._lost_counters.get(tid, 0) + 1
                if self._lost_counters[tid] > self._max_lost_frames:
                    self._shadow_tracks.pop(tid, None)
                    self._lost_counters.pop(tid, None)
            return

        centroids = [s["centroid"] for s in silhouettes]
        matched_tids = set()

        for cx, cy in centroids:
            best_tid  = None
            best_dist = self._max_track_dist

            for tid, history in self._shadow_tracks.items():
                if not history:
                    continue
                lx, ly = history[-1]
                dist   = ((cx - lx) ** 2 + (cy - ly) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_tid  = tid

            if best_tid is not None:
                self._shadow_tracks[best_tid].append((cx, cy))
                self._lost_counters[best_tid] = 0
                matched_tids.add(best_tid)
            else:
                # New track
                tid = self._next_id
                self._next_id += 1
                self._shadow_tracks[tid] = deque([(cx, cy)], maxlen=30)
                self._lost_counters[tid] = 0
                matched_tids.add(tid)

        # Increment lost for unmatched tracks
        for tid in list(self._shadow_tracks):
            if tid not in matched_tids:
                self._lost_counters[tid] = self._lost_counters.get(tid, 0) + 1
                if self._lost_counters[tid] > self._max_lost_frames:
                    self._shadow_tracks.pop(tid, None)
                    self._lost_counters.pop(tid, None)
