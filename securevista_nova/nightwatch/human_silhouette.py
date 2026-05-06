"""
human_silhouette.py — SecureVista NightWatch 2.0
Human silhouette extractor for dark-scene threat detection.

Extracts human-shaped blobs from motion masks using:
  - Aspect ratio filtering (human body proportions)
  - Head-shoulder gradient validation
  - Crouched / side-view / back-facing support
  - Returns confidence-scored silhouette detections
"""

import cv2
import numpy as np


# Human body aspect ratio range: height/width (portrait orientation)
_MIN_ASPECT = 1.4   # minimum height-to-width (crouched figure)
_MAX_ASPECT = 6.5   # maximum height-to-width (standing very slim silhouette)
_MIN_AREA   = 800   # px² — ignore tiny blobs
_MAX_AREA   = 120_000  # px² — ignore full-frame blobs (noise)


class HumanSilhouetteDetector:
    """
    Extracts human silhouettes from a binary foreground mask.

    Usage::

        detector = HumanSilhouetteDetector(config)
        silhouettes = detector.detect(mask, frame)

    Each silhouette dict::

        {
            "bbox":       [x1, y1, x2, y2],
            "centroid":   (cx, cy),
            "confidence": 0.0..1.0,
            "label":      "HUMAN_SILHOUETTE" | "SUSPICIOUS_SILHOUETTE",
            "area":       int,
            "aspect":     float,
        }
    """

    def __init__(self, config=None):
        cfg = (config or {}).get("nightwatch", {})
        self.min_area          = int((config or {}).get("thresholds", {}).get("shadow_min_area", 1200))
        self.human_shadow_conf = float(cfg.get("human_shadow_conf", 0.45))

    # ------------------------------------------------------------------
    def detect(self, mask, frame):
        """
        Parameters
        ----------
        mask  : uint8 binary image (foreground = 255)
        frame : BGR frame (used for gradient head-shoulder check)

        Returns
        -------
        list of silhouette dicts
        """
        silhouettes = []

        # Clean the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean  = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        clean  = cv2.morphologyEx(clean, cv2.MORPH_OPEN,  kernel, iterations=1)

        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area or area > _MAX_AREA:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            if w == 0 or h == 0:
                continue

            aspect = h / w   # portrait aspect ratio

            # Skip non-human shapes
            if aspect < _MIN_ASPECT or aspect > _MAX_ASPECT:
                continue

            confidence = self._compute_confidence(frame, x, y, w, h, area, aspect, contour)
            label = "HUMAN_SILHOUETTE" if confidence >= self.human_shadow_conf else "SUSPICIOUS_SILHOUETTE"

            silhouettes.append({
                "bbox":       [x, y, x + w, y + h],
                "centroid":   (x + w // 2, y + h // 2),
                "confidence": round(confidence, 3),
                "label":      label,
                "area":       int(area),
                "aspect":     round(aspect, 2),
            })

        # Sort by confidence descending
        silhouettes.sort(key=lambda s: s["confidence"], reverse=True)
        return silhouettes

    # ------------------------------------------------------------------
    def _compute_confidence(self, frame, x, y, w, h, area, aspect, contour):
        """
        Compute a 0–1 confidence that this contour is a human silhouette.
        Combines aspect ratio score, head-shoulder check, and fill density.
        """
        score = 0.0

        # 1. Aspect ratio score — peak around 2.0–3.5 (standing person)
        ideal_aspect = 2.8
        aspect_score = max(0.0, 1.0 - abs(aspect - ideal_aspect) / 3.0)
        score += aspect_score * 0.35

        # 2. Fill ratio — human silhouette should fill ~40–75% of bounding box
        fill = area / (w * h)
        if 0.35 <= fill <= 0.80:
            score += 0.20
        elif 0.25 <= fill < 0.35 or 0.80 < fill <= 0.90:
            score += 0.10

        # 3. Head-shoulder check — top 25% of bbox should have local narrowing
        #    This detects the head narrower than shoulder region
        score += self._head_shoulder_score(frame, x, y, w, h) * 0.25

        # 4. Solidity (area / convex hull area) — humans are mostly convex
        hull   = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area > 0:
            solidity = area / hull_area
            if 0.55 <= solidity <= 0.95:
                score += 0.10
            elif solidity > 0.95:
                score += 0.05  # too convex = likely object

        # 5. Minimum height bonus (tall enough for human)
        if h >= 60:
            score += 0.10

        return min(1.0, score)

    # ------------------------------------------------------------------
    def _head_shoulder_score(self, frame, x, y, w, h):
        """
        Check whether the top region of the bbox has a narrower bright area
        (head) compared to the mid-region (shoulders/chest).
        Uses vertical gradient analysis on grayscale ROI.
        """
        try:
            # Clamp to frame
            fh, fw = frame.shape[:2]
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(fw, x + w)
            y2 = min(fh, y + h)

            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                return 0.0

            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
            # Resize to fixed width for consistent analysis
            gray = cv2.resize(gray, (32, max(1, int(32 * h / max(1, w)))))

            roi_h, roi_w = gray.shape

            # Head region = top 25%, shoulder = 25-50%
            head_end     = max(1, roi_h // 4)
            shoulder_end = max(2, roi_h // 2)

            head_row     = gray[:head_end, :]
            shoulder_row = gray[head_end:shoulder_end, :]

            if head_row.size == 0 or shoulder_row.size == 0:
                return 0.0

            # Mean pixel width (non-zero columns per row)
            head_width     = np.mean(np.sum(head_row > 20, axis=1))
            shoulder_width = np.mean(np.sum(shoulder_row > 20, axis=1))

            # Head should be narrower than shoulders for standing human
            if shoulder_width > 0 and head_width < shoulder_width * 0.85:
                return 1.0
            elif shoulder_width > 0 and head_width < shoulder_width:
                return 0.5
            return 0.0

        except Exception:
            return 0.0
