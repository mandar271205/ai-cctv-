"""
posture_classifier.py — SecureVista Advanced Upgrade
Full human pose classification using MediaPipe landmarks.

Supported postures:
  Standing, Crouching, Fallen, Sitting, Running, Raised Arms, Distress, Analyzing...

Works in dark/noisy scenes — no brightness dependency.
"""

import cv2
import logging

logger = logging.getLogger(__name__)

try:
    from mediapipe.python.solutions import pose as mp_pose_module
    MEDIAPIPE_API = "old"
except ImportError:
    try:
        from mediapipe.tasks.python.vision import PoseLandmarker
        MEDIAPIPE_API = "new"
    except ImportError:
        MEDIAPIPE_API = None


class PostureClassifier:
    """Accurate posture classification using MediaPipe pose landmarks."""

    def __init__(self):
        self.pose   = None
        self._ready = False
        self._init_pose()

    def _init_pose(self):
        if MEDIAPIPE_API == "old":
            try:
                self.pose = mp_pose_module.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    enable_segmentation=False,
                    min_detection_confidence=0.55,   # lowered for dark scenes
                    min_tracking_confidence=0.45,
                )
                self._ready = True
                logger.info("PostureClassifier: MediaPipe old API initialized")
            except Exception as e:
                logger.warning(f"PostureClassifier: old API failed: {e}")
        elif MEDIAPIPE_API is None:
            logger.warning("PostureClassifier: MediaPipe not available — using fallback")

    # ------------------------------------------------------------------
    def classify_posture(self, image, bbox=None):
        """
        Classify posture from an image region.

        Parameters
        ----------
        image : BGR frame
        bbox  : optional [x1, y1, x2, y2] to crop person region

        Returns
        -------
        (posture_str, landmarks | None)
        """
        try:
            if not self._ready or self.pose is None:
                return self._bbox_fallback(image, bbox), None

            if bbox is not None:
                x1, y1, x2, y2 = bbox
                pad = 20
                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(image.shape[1], x2 + pad)
                y2 = min(image.shape[0], y2 + pad)
                roi = image[y1:y2, x1:x2]
            else:
                roi = image

            if roi.size == 0:
                return "Unknown", None

            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb)

            if results.pose_landmarks:
                lm      = results.pose_landmarks.landmark
                posture = self._classify_landmarks(lm)
                return posture, results.pose_landmarks
            else:
                return self._bbox_fallback(image, bbox), None

        except Exception as e:
            logger.debug(f"PostureClassifier error: {e}")
            return "Standing", None

    # ------------------------------------------------------------------
    def _classify_landmarks(self, lm):
        """
        Classify posture from MediaPipe landmark positions.

        Landmark indices (MediaPipe):
          0=nose, 11=L_shoulder, 12=R_shoulder,
          23=L_hip, 24=R_hip, 25=L_knee, 26=R_knee,
          27=L_ankle, 28=R_ankle, 15=L_wrist, 16=R_wrist
        """
        try:
            nose         = lm[0]
            l_shoulder   = lm[11]
            r_shoulder   = lm[12]
            l_hip        = lm[23]
            r_hip        = lm[24]
            l_knee       = lm[25]
            r_knee       = lm[26]
            l_ankle      = lm[27]
            r_ankle      = lm[28]
            l_wrist      = lm[15]
            r_wrist      = lm[16]

            shoulder_y  = (l_shoulder.y + r_shoulder.y) / 2
            hip_y       = (l_hip.y + r_hip.y) / 2
            knee_y      = (l_knee.y + r_knee.y) / 2
            ankle_y     = (l_ankle.y + r_ankle.y) / 2
            wrist_y     = (l_wrist.y + r_wrist.y) / 2

            shoulder_x_span = abs(l_shoulder.x - r_shoulder.x)
            hip_x_span      = abs(l_hip.x - r_hip.x)

            # -------- Fallen: body nearly horizontal --------
            torso_height = abs(shoulder_y - hip_y)
            torso_width  = shoulder_x_span
            if torso_height < 0.08 and torso_width > 0.15:
                return "Fallen"

            # -------- Distress: both wrists raised above shoulders --------
            if l_wrist.y < l_shoulder.y - 0.05 and r_wrist.y < r_shoulder.y - 0.05:
                return "Raised Arms / Distress"

            # -------- Crouching: knees significantly above ankle level --------
            knee_ankle_gap = ankle_y - knee_y
            hip_knee_gap   = knee_y - hip_y
            if knee_ankle_gap < 0.10 and hip_knee_gap < 0.10:
                return "Crouching"

            # -------- Sitting: hips and knees at similar y-level --------
            if abs(hip_y - knee_y) < 0.08 and ankle_y > knee_y:
                return "Sitting"

            # -------- Running: large lateral spread between ankles --------
            ankle_x_spread = abs(l_ankle.x - r_ankle.x)
            if ankle_x_spread > 0.18 and knee_ankle_gap > 0.15:
                return "Running"

            # -------- Standing: default upright posture --------
            if ankle_y > knee_y > hip_y > shoulder_y:
                return "Standing"

            return "Analyzing..."

        except Exception as e:
            logger.debug(f"Landmark classification error: {e}")
            return "Analyzing..."

    # ------------------------------------------------------------------
    def _bbox_fallback(self, image, bbox):
        """
        Fallback posture estimation using bounding box aspect ratio only.
        Used when MediaPipe is unavailable or fails.
        """
        if bbox is None:
            return "Standing"
        x1, y1, x2, y2 = bbox
        w = max(1, x2 - x1)
        h = max(1, y2 - y1)
        aspect = w / h   # width/height ratio
        if aspect > 1.5:
            return "Fallen"
        elif aspect > 0.85:
            return "Crouching"
        return "Standing"