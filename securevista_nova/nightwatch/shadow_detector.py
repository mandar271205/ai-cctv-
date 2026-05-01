import cv2


class ShadowDetector:
    def __init__(self, config):
        self.min_area = int(config.get("thresholds", {}).get("shadow_min_area", 2000))
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=25,
            detectShadows=True,
        )

    def process(self, frame):
        mask = self.subtractor.apply(frame)
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        motion_boxes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            motion_boxes.append([x, y, x + w, y + h, area])
            cv2.rectangle(frame, (x, y), (x + w, y + h), (140, 80, 255), 2)
            cv2.putText(frame, "SHADOW/MOTION", (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 80, 255), 2)
        return {"frame": frame, "motion_boxes": motion_boxes}
