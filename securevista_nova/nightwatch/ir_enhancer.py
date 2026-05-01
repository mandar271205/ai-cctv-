import cv2
import numpy as np


class IREnhancer:
    """CLAHE-based low-light enhancer with a subtle green IR-style overlay."""

    def enhance(self, frame):
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_l = clahe.apply(l_channel)
        enhanced = cv2.merge((enhanced_l, a_channel, b_channel))
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        green = np.zeros_like(enhanced)
        green[:, :, 1] = enhanced[:, :, 1]
        return cv2.addWeighted(enhanced, 0.75, green, 0.25, 0)
