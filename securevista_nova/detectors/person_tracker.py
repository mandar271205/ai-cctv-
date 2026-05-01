import cv2

from modules.centroid_tracker import CentroidTracker
from modules.face_processor import FaceProcessor


class PersonTracker:
    """YOLOv8 person detector plus the existing SecureVista centroid tracker."""

    def __init__(self, config, model_registry=None):
        self.config = config
        self.names = {}
        self.model_registry = model_registry
        self.tracker = CentroidTracker(max_disappeared=50, max_distance=120)
        self.face_processor = FaceProcessor()
        self.confidence = 0.5
        self.imgsz = int(config.get("performance", {}).get("yolo_imgsz", 416))

    def process(self, frame):
        all_detections = []
        person_boxes = []
        model = self.model_registry.get_yolo("person") if self.model_registry else None

        if model is not None:
            try:
                result = model(frame, verbose=False, imgsz=self.imgsz)[0]
                self.names = getattr(result, "names", self.names) or self.names
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    name = self.names.get(cls_id, str(cls_id))
                    detection = {
                        "bbox": [x1, y1, x2, y2],
                        "class_id": cls_id,
                        "class_name": name,
                        "confidence": conf,
                    }
                    all_detections.append(detection)
                    if cls_id == 0 and conf >= self.confidence:
                        person_boxes.append([x1, y1, x2, y2])
            except Exception as exc:
                print(f"NOVA warning: person inference failed: {exc}")

        tracks = self.tracker.update(person_boxes)

        if self.config.get("features", {}).get("face_blur", True):
            frame, _ = self.face_processor.process_faces(frame, blur_faces=True)

        for track_id, info in tracks.items():
            x1, y1, x2, y2 = [int(v) for v in info["bbox"]]
            centroid = [int(v) for v in info["centroid"]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 210, 80), 2)
            cv2.circle(frame, tuple(centroid), 4, (0, 210, 80), -1)
            cv2.putText(
                frame,
                f"ID {track_id}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 210, 80),
                2,
            )

        return {
            "frame": frame,
            "tracks": tracks,
            "person_boxes": person_boxes,
            "all_detections": all_detections,
        }

    def model_available(self):
        status = self.model_registry.status().get("person", {}) if self.model_registry else {}
        return bool(status.get("loaded") or status.get("exists"))
