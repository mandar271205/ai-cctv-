"""
thermal_visualizer.py — SecureVista NightWatch 2.0
Pseudo-thermal and heatmap visualization for dark-scene surveillance.

Inspired by military night-vision / search-and-rescue thermal cameras.
No actual thermal sensor required — simulates using image processing.
"""

import cv2
import numpy as np


_STYLE_MAP = {
    "inferno":  cv2.COLORMAP_INFERNO,
    "hot":      cv2.COLORMAP_HOT,
    "jet":      cv2.COLORMAP_JET,
    "bone":     cv2.COLORMAP_BONE,
    "winter":   cv2.COLORMAP_WINTER,
    "ocean":    cv2.COLORMAP_OCEAN,
}


class ThermalVisualizer:
    """
    Provides thermal-style frame overlays and evidence snapshots.

    Usage::

        viz = ThermalVisualizer(config)

        # In extreme dark mode — apply thermal coloring to full frame
        thermal_frame = viz.apply_thermal(frame)

        # Highlight known human regions
        frame = viz.highlight_human_regions(frame, silhouettes)

        # Get a saved-to-disk thermal image (evidence)
        thermal_img = viz.get_thermal_snapshot(frame)
    """

    def __init__(self, config=None):
        cfg   = (config or {}).get("nightwatch", {})
        style = str(cfg.get("thermal_style", "adaptive")).lower()
        self.style   = style
        self.enabled = bool(cfg.get("thermal_overlay", True))

    # ------------------------------------------------------------------
    def apply_thermal(self, frame, brightness=None):
        """
        Apply pseudo-thermal colormap to frame.

        Parameters
        ----------
        frame      : BGR frame
        brightness : float — current scene brightness (0–255).
                     Used in 'adaptive' mode to pick the best colormap.

        Returns
        -------
        BGR frame with thermal coloring blended in
        """
        if not self.enabled:
            return frame

        colormap = self._pick_colormap(brightness)

        # Convert to grayscale, apply CLAHE to boost faint details
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray  = clahe.apply(gray)

        # Sharpen to emphasize edges (human outlines)
        kernel  = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        gray    = cv2.filter2D(gray, -1, kernel)
        gray    = np.clip(gray, 0, 255).astype(np.uint8)

        # Apply colormap
        thermal = cv2.applyColorMap(gray, colormap)

        # Blend: thermal at 55%, original at 45%
        return cv2.addWeighted(thermal, 0.55, frame, 0.45, 0)

    # ------------------------------------------------------------------
    def highlight_human_regions(self, frame, silhouettes, draw_label=True):
        """
        Draw bright cyan bounding boxes + glow effect around detected
        human silhouettes in dark scenes.

        Parameters
        ----------
        frame       : BGR frame to draw on (modified in-place)
        silhouettes : list of silhouette dicts from HumanSilhouetteDetector
        draw_label  : bool — draw confidence label

        Returns
        -------
        Annotated frame
        """
        for s in silhouettes:
            x1, y1, x2, y2 = s["bbox"]
            conf  = s["confidence"]
            label = s["label"]

            if label == "HUMAN_SILHOUETTE":
                color = (220, 220, 0)   # Cyan-ish (BGR)
                thickness = 2
            else:
                color = (180, 0, 220)   # Purple
                thickness = 1

            # Glow effect — draw outer box slightly larger
            cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2),
                          tuple(c // 3 for c in color), thickness + 2)
            # Main box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

            if draw_label:
                text = f"{label.replace('_', ' ')} {conf:.0%}"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                # Background pill for readability
                cv2.rectangle(frame, (x1, max(0, y1 - th - 8)),
                              (x1 + tw + 6, y1), color, -1)
                cv2.putText(frame, text, (x1 + 3, max(th, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

        return frame

    # ------------------------------------------------------------------
    def get_thermal_snapshot(self, frame, brightness=None):
        """
        Return a thermal-colored copy of the frame for evidence archiving.
        Does NOT modify the original frame.
        """
        return self.apply_thermal(frame.copy(), brightness)

    # ------------------------------------------------------------------
    def get_enhanced_snapshot(self, frame):
        """
        Return a CLAHE-enhanced copy of the frame for evidence archiving.
        """
        lab = cv2.cvtColor(frame.copy(), cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
        l     = clahe.apply(l)
        enhanced = cv2.merge((l, a, b))
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    # ------------------------------------------------------------------
    def _pick_colormap(self, brightness):
        if self.style == "adaptive":
            if brightness is None or brightness > 50:
                return cv2.COLORMAP_INFERNO
            elif brightness > 25:
                return cv2.COLORMAP_HOT
            else:
                return cv2.COLORMAP_BONE   # best for near-pitch-black
        return _STYLE_MAP.get(self.style, cv2.COLORMAP_INFERNO)
