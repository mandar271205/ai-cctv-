import cv2


class WeaponDetector:
    def __init__(self, config, model_registry=None):
        self.config = config
        self.model_registry = model_registry
        thresholds = config.get("thresholds", {})
        self.confidence = float(thresholds.get("weapon_confidence", 0.55))
        self.confirm_frames = int(thresholds.get("weapon_confirm_frames", 3))
        self.imgsz = int(config.get("performance", {}).get("yolo_imgsz", 416))
        self.seen_frames = 0
        self.names = {}

    def process(self, frame):
        alerts = []
        detections = []
        model = self.model_registry.get_yolo("weapon") if self.model_registry else None
        if model is None:
            return {"frame": frame, "detections": detections, "alerts": alerts, "enabled": False}

        result = model(frame, verbose=False, imgsz=self.imgsz)[0]
        self.names = getattr(result, "names", self.names) or self.names
        for box in result.boxes:
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            name = str(self.names.get(cls_id, cls_id)).lower()
            if conf < self.confidence:
                continue
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            detections.append({"bbox": [x1, y1, x2, y2], "class_name": name, "confidence": conf})
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(frame, f"WEAPON {conf:.2f}", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        self.seen_frames = self.seen_frames + 1 if detections else 0
        if self.seen_frames >= self.confirm_frames:
            alerts.append(
                {
                    "alert_type": "WEAPON",
                    "tier": 1,
                    "description": "Weapon detected and confirmed across frames",
                    "payload": {"detections": detections},
                }
            )

        return {"frame": frame, "detections": detections, "alerts": alerts, "enabled": True}
