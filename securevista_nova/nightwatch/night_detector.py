"""
night_detector.py — SecureVista NightWatch 2.0
Orchestrates low-light enhancement, human shadow detection,
thermal visualization, and silhouette extraction.

Light-level modes (auto-detected):
  bright       (brightness >= 60)  : standard pipeline
  medium_dark  (25 <= b < 60)      : CLAHE + green IR tint
  extreme_dark (brightness < 25)   : full thermal rendering + silhouette overlay

Alert types emitted:
  NIGHT_MODE             — night mode activated (tier 4, informational)
  HUMAN_IN_DARK          — human silhouette in dark scene (tier 2)
  SHADOW_HUMAN_MOVEMENT  — moving human shadow (tier 2)
  DARK_ZONE_INTRUSION    — human in dark corner (tier 2)
  SUSPICIOUS_SILHOUETTE  — low-conf human outline (tier 3)
  LOW_LIGHT_THREAT       — extreme darkness + confirmed human (tier 2)
"""

import cv2

from .ir_enhancer import IREnhancer
from .shadow_detector import ShadowDetector
from .thermal_visualizer import ThermalVisualizer


class NightWatch:
    """NightWatch 2.0 — Human-Centric Dark Scene Intelligence."""

    def __init__(self, config=None):
        config = config or {}
        self.config = config
        nw_cfg = config.get("nightwatch", {})

        self.brightness_threshold  = float(
            config.get("thresholds", {}).get("night_brightness", 60)
        )
        self.extreme_dark_threshold = float(nw_cfg.get("darkness_threshold", 0.35)) * 100
        # 0.35 * 100 = 35 → maps fraction to 0–255 scale ~35/255 ≈ brightness 35

        self.enabled              = bool(nw_cfg.get("enabled", True))
        self.thermal_overlay_on   = bool(nw_cfg.get("thermal_overlay", True))
        self.human_shadow_on      = bool(nw_cfg.get("human_shadow_detection", True))
        self.silhouette_on        = bool(nw_cfg.get("silhouette_detection", True))

        self.ir         = IREnhancer()
        self.shadow     = ShadowDetector(config)
        self.thermal    = ThermalVisualizer(config)

        self.night_mode       = False
        self.light_mode       = "bright"   # bright | medium_dark | extreme_dark

    # ------------------------------------------------------------------
    def process(self, frame):
        """
        Process a frame through the full NightWatch pipeline.

        Returns
        -------
        dict:
          frame         — annotated + enhanced BGR frame
          night_mode    — bool
          light_mode    — "bright" | "medium_dark" | "extreme_dark"
          brightness    — float (0–255)
          motion_boxes  — list of legacy [x1, y1, x2, y2, area]
          silhouettes   — list of silhouette dicts
          alerts        — list of structured alert dicts (for frame_router)
        """
        import numpy as np

        gray       = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())

        # Determine light level
        if brightness >= self.brightness_threshold:
            light_mode  = "bright"
            night_mode  = False
        elif brightness >= self.extreme_dark_threshold:
            light_mode  = "medium_dark"
            night_mode  = True
        else:
            light_mode  = "extreme_dark"
            night_mode  = True

        self.night_mode  = night_mode
        self.light_mode  = light_mode

        alerts = []

        # --- Enhancement ---
        if self.enabled and night_mode:
            if config_feat := self.config.get("features", {}).get("night_vision", True):
                frame, _ = self.ir.enhance(frame, brightness)

        # --- Thermal overlay in extreme dark ---
        if self.enabled and light_mode == "extreme_dark" and self.thermal_overlay_on:
            frame = self.thermal.apply_thermal(frame, brightness)
            # Overlay label
            cv2.putText(frame, "THERMAL MODE", (16, 54),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 255), 2)

        # --- NightWatch ON label ---
        if night_mode and self.enabled:
            label_color = (0, 160, 255) if light_mode == "extreme_dark" else (80, 255, 80)
            cv2.putText(frame, f"NIGHTWATCH 2.0 [{light_mode.upper()}]",
                        (16, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.55, label_color, 2)

        # --- Shadow / human silhouette detection ---
        motion_boxes = []
        silhouettes  = []

        if self.config.get("features", {}).get("shadow_motion", True):
            shadow_result = self.shadow.process(frame, night_mode=night_mode)
            frame         = shadow_result["frame"]
            motion_boxes  = shadow_result["motion_boxes"]
            silhouettes   = shadow_result.get("silhouettes", [])
            alerts.extend(shadow_result.get("alerts", []))

        # --- Thermal silhouette highlight overlay ---
        if night_mode and silhouettes and self.thermal_overlay_on:
            frame = self.thermal.highlight_human_regions(frame, silhouettes)

        # --- LOW_LIGHT_THREAT — extreme dark + confirmed human ---
        confirmed = [s for s in silhouettes if s["label"] == "HUMAN_SILHOUETTE"]
        if light_mode == "extreme_dark" and confirmed:
            alerts.append({
                "alert_type":  "LOW_LIGHT_THREAT",
                "tier":        2,
                "description": (
                    f"Human confirmed in extreme darkness "
                    f"({len(confirmed)} silhouette(s) detected)"
                ),
                "payload": {
                    "brightness":    brightness,
                    "silhouette_count": len(confirmed),
                },
            })

        return {
            "frame":        frame,
            "night_mode":   night_mode,
            "light_mode":   light_mode,
            "brightness":   brightness,
            "motion_boxes": motion_boxes,
            "silhouettes":  silhouettes,
            "alerts":       alerts,
        }
