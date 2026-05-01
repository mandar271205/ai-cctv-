import cv2

try:
    from modules.posture_classifier import PostureClassifier
except Exception:
    PostureClassifier = None


class PoseDetector:
    def __init__(self, config, model_registry=None):
        self.config = config
        self.model_registry = model_registry
        self.classifier = PostureClassifier() if PostureClassifier is not None else None
        self.fall_aspect_ratio = 1.5
        self.imgsz = int(config.get("performance", {}).get("yolo_imgsz", 416))
        self.interval = max(1, int(config.get("performance", {}).get("secondary_model_every_n_frames", 10)))
        self.cached_pose_boxes = []

    def process(self, frame, tracks, frame_index=0):
        alerts = []
        postures = {}
        yolo_pose = self.model_registry.get_yolo("pose") if self.model_registry else None
        if yolo_pose is not None:
            return self._process_yolo_pose(frame, yolo_pose, frame_index)

        for track_id_str, info in tracks.items():
            track_id = int(track_id_str)
            bbox = [int(v) for v in info["bbox"]]
            x1, y1, x2, y2 = bbox
            if self.classifier is not None:
                posture, _ = self.classifier.classify_posture(frame, bbox)
            else:
                posture = "Pose unavailable"
            postures[track_id_str] = posture
            cv2.putText(
                frame,
                posture,
                (x1, min(frame.shape[0] - 8, y2 + 22)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )

            width = max(1, x2 - x1)
            height = max(1, y2 - y1)
            aspect = width / height
            if aspect >= self.fall_aspect_ratio:
                alerts.append(
                    {
                        "alert_type": "FALL",
                        "tier": 1,
                        "track_id": track_id,
                        "description": f"Possible fall detected for person ID {track_id}",
                        "payload": {"aspect_ratio": aspect, "posture": posture},
                    }
                )

        return {"frame": frame, "postures": postures, "alerts": alerts}

    def _process_yolo_pose(self, frame, model, frame_index):
        alerts = []
        postures = {}
        if frame_index % self.interval == 0:
            self.cached_pose_boxes = []
            try:
                result = model(frame, verbose=False, imgsz=self.imgsz, conf=0.35)[0]
                for index, box in enumerate(result.boxes):
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    conf = float(box.conf[0])
                    keypoints = []
                    if getattr(result, "keypoints", None) is not None and result.keypoints.xy is not None:
                        try:
                            keypoints = result.keypoints.xy[index].cpu().numpy().astype(int).tolist()
                        except Exception:
                            keypoints = []
                    self.cached_pose_boxes.append(
                        {
                            "bbox": [x1, y1, x2, y2],
                            "confidence": conf,
                            "keypoints": keypoints,
                        }
                    )
            except Exception as exc:
                print(f"NOVA warning: pose inference failed: {exc}")

        for index, pose in enumerate(self.cached_pose_boxes):
            x1, y1, x2, y2 = pose["bbox"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
            cv2.putText(
                frame,
                f"POSE {pose['confidence']:.2f}",
                (x1, min(frame.shape[0] - 8, y2 + 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 200, 0),
                2,
            )
            for point in pose.get("keypoints", []):
                if len(point) >= 2 and point[0] > 0 and point[1] > 0:
                    cv2.circle(frame, (point[0], point[1]), 2, (255, 200, 0), -1)

            width = max(1, x2 - x1)
            height = max(1, y2 - y1)
            aspect = width / height
            postures[str(index)] = "YOLO Pose"
            if aspect >= self.fall_aspect_ratio:
                alerts.append(
                    {
                        "alert_type": "FALL",
                        "tier": 1,
                        "track_id": index,
                        "description": f"Possible fall detected by YOLO-pose for body {index}",
                        "payload": {"aspect_ratio": aspect, "pose_confidence": pose["confidence"]},
                    }
                )

        return {"frame": frame, "postures": postures, "alerts": alerts}
