"""
ir_enhancer.py — SecureVista NightWatch 2.0
Multi-stage adaptive low-light enhancement pipeline.

Three modes based on scene brightness:
  bright      (> 60)  : pass-through — no processing overhead
  medium_dark (25–60) : CLAHE + gamma correction + mild denoising + green tint
  extreme_dark (< 25) : Thermal-style rendering (COLORMAP_INFERNO) + full enhancement
"""

import cv2
import numpy as np


class IREnhancer:
    """CLAHE-based adaptive low-light enhancer with thermal-style overlay."""

    # Brightness thresholds
    BRIGHT_THRESHOLD       = 60
    EXTREME_DARK_THRESHOLD = 25

    def enhance(self, frame, brightness=None):
        """
        Enhance a frame based on its brightness level.

        Parameters
        ----------
        frame      : BGR frame (NumPy array)
        brightness : float | None  — pre-computed mean brightness.
                     If None it is computed from `frame`.

        Returns
        -------
        (enhanced_frame, mode_str)
          mode_str: "bright" | "medium_dark" | "extreme_dark"
        """
        if brightness is None:
            gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = float(gray.mean())

        if brightness >= self.BRIGHT_THRESHOLD:
            return frame, "bright"
        elif brightness >= self.EXTREME_DARK_THRESHOLD:
            return self._medium_dark(frame), "medium_dark"
        else:
            return self._extreme_dark(frame), "extreme_dark"

    # ------------------------------------------------------------------
    def _medium_dark(self, frame):
        """CLAHE + gamma correction + denoising + subtle green IR tint."""
        # 1. CLAHE on L-channel
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l     = clahe.apply(l)
        frame = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

        # 2. Gamma correction (brighten shadows)
        frame = self._apply_gamma(frame, gamma=1.6)

        # 3. Mild denoising
        frame = cv2.fastNlMeansDenoisingColored(frame, None, 5, 5, 7, 21)

        # 4. Subtle green IR tint
        green = np.zeros_like(frame)
        green[:, :, 1] = frame[:, :, 1]
        return cv2.addWeighted(frame, 0.80, green, 0.20, 0)

    # ------------------------------------------------------------------
    def _extreme_dark(self, frame):
        """Full-pipeline: CLAHE + gamma + denoising + contrast boost + thermal tint."""
        # 1. Aggressive CLAHE
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 4))
        l     = clahe.apply(l)
        frame = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

        # 2. Strong gamma correction
        frame = self._apply_gamma(frame, gamma=2.2)

        # 3. Denoising
        frame = cv2.fastNlMeansDenoisingColored(frame, None, 8, 8, 7, 21)

        # 4. Contrast boost
        frame = cv2.convertScaleAbs(frame, alpha=1.4, beta=15)

        # 5. Thermal-style infrared tint (warm glow on bright regions)
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thermal = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
        return cv2.addWeighted(frame, 0.55, thermal, 0.45, 0)

    # ------------------------------------------------------------------
    @staticmethod
    def _apply_gamma(frame, gamma=1.6):
        """Apply gamma correction using a lookup table (fast)."""
        inv_gamma = 1.0 / gamma
        table     = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
            dtype=np.uint8,
        )
        return cv2.LUT(frame, table)
