import cv2


class FireSmokeDetector:
    """Runs all available local fire/smoke YOLO models on an interval.

    Secondary models can be expensive, so NOVA caches the last results and
    redraws them between inference frames. This keeps the camera stream usable.
    """

    def __init__(self, config, model_registry=None):
        self.config = config
        self.model_registry = model_registry
        self.imgsz = int(config.get("performance", {}).get("yolo_imgsz", 416))
        self.interval = max(1, int(config.get("performance", {}).get("secondary_model_every_n_frames", 10)))
        self.last_detections_by_model = {}
        self.next_model_index = 0

    def process(self, frame, frame_index):
        alerts = []
        slots = self._active_slots()
        if not slots:
            return {"frame": frame, "detections": [], "alerts": alerts, "models": []}

        if frame_index % self.interval == 0:
            self._run_next_model(frame, slots)

        last_detections = [
            detection
            for detections in self.last_detections_by_model.values()
            for detection in detections
        ]

        for detection in last_detections:
            x1, y1, x2, y2 = detection["bbox"]
            color = (0, 80, 255) if detection["kind"] == "fire" else (180, 180, 180)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"{detection['kind'].upper()} {detection['confidence']:.2f}",
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        fire_hits = [d for d in last_detections if d["kind"] == "fire"]
        smoke_hits = [d for d in last_detections if d["kind"] == "smoke"]
        if fire_hits:
            alerts.append(
                {
                    "alert_type": "FIRE",
                    "tier": 1,
                    "description": f"Fire detected by {len(fire_hits)} model result(s)",
                    "payload": {"detections": fire_hits[:5]},
                }
            )
        if smoke_hits:
            alerts.append(
                {
                    "alert_type": "SMOKE",
                    "tier": 2,
                    "description": f"Smoke detected by {len(smoke_hits)} model result(s)",
                    "payload": {"detections": smoke_hits[:5]},
                }
            )

        return {
            "frame": frame,
            "detections": last_detections,
            "alerts": alerts,
            "models": self.model_status(),
        }

    def model_status(self):
        if not self.model_registry:
            return []
        status = self.model_registry.status()
        return [
            {"slot": name, **item}
            for name, item in status.items()
            if name.startswith("fire_") or name.startswith("smoke_")
        ]

    def _run_next_model(self, frame, slots):
        if not slots:
            return
        slot_name = slots[self.next_model_index % len(slots)]
        self.next_model_index += 1
        self.last_detections_by_model[slot_name] = self._run_inference(frame, slot_name)

    def _run_inference(self, frame, slot_name):
        detections = []
        model = self.model_registry.get_yolo(slot_name) if self.model_registry else None
        if model is None:
            return detections
        status = self.model_registry.status().get(slot_name, {})
        kind = "smoke" if slot_name.startswith("smoke_") else "fire"
        try:
            result = model(frame, verbose=False, imgsz=self.imgsz, conf=0.35)[0]
            names = getattr(result, "names", {}) or self.model_registry.names(slot_name)
            for box in result.boxes:
                conf = float(box.conf[0])
                if conf < 0.35:
                    continue
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                detections.append(
                        {
                            "kind": kind,
                            "model_path": status.get("path"),
                            "slot": slot_name,
                            "bbox": [x1, y1, x2, y2],
                            "class_id": cls_id,
                            "class_name": str(names.get(cls_id, cls_id)),
                            "confidence": conf,
                        }
                    )
        except Exception as exc:
            print(f"NOVA warning: {slot_name} inference failed: {exc}")
        return detections

    def _active_slots(self):
        if not self.model_registry:
            return []
        status = self.model_registry.status()
        return [
            name
            for name, item in status.items()
            if (name.startswith("fire_") or name.startswith("smoke_"))
            and item.get("enabled")
            and item.get("exists")
        ]
