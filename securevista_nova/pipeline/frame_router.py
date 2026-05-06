import threading
import time
from pathlib import Path
from collections import deque

import cv2
import numpy as np

from securevista_nova.db import queries
from securevista_nova.detectors import (
    AbandonedObjectDetector,
    CrowdDetector,
    EntryExitCounter,
    ExamSignalDetector,
    FireSmokeDetector,
    HeatmapEngine,
    LoiteringDetector,
    PersonTracker,
    PoseDetector,
    SOSDetector,
    WeaponDetector,
    ThreatAnalyzer,
)
from securevista_nova.nightwatch import NightWatch
from securevista_nova.pipeline.model_registry import ModelRegistry
from securevista_nova.pipeline.risk_engine import RiskScoreEngine


class FrameRouter:
    """Single-frame NOVA inference orchestrator.

    One captured frame enters here and each enabled detector enriches the same
    frame/context, avoiding duplicate person detection.
    """

    def __init__(self, config, alert_bus, conn):
        self.config = config
        self.alert_bus = alert_bus
        self.conn = conn
        camera_cfg = config.get("camera", {})
        self.width, self.height = [int(v) for v in camera_cfg.get("resolution", [1280, 720])]
        self.fps_limit = float(camera_cfg.get("fps_limit", 15))
        self.camera_id = camera_cfg.get("camera_id", "CAM-01")
        self.source_mode = camera_cfg.get("mode", "test")
        self.source_label = str(camera_cfg.get("source", camera_cfg.get("test_source", "test5.mp4")))
        self.jpeg_quality = int(config.get("performance", {}).get("jpeg_quality", 68))

        self.capture = None
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_jpeg = None
        self.last_night_mode = False
        self.frame_index = 0
        self.frame_times = deque(maxlen=60)

        self.model_registry = ModelRegistry(config)
        self.model_registry.sync_features(config.get("features", {}))

        self.person_tracker = PersonTracker(config, self.model_registry)
        self.nightwatch = NightWatch(config)
        self.pose_detector = PoseDetector(config, self.model_registry)
        self.weapon_detector = WeaponDetector(config, self.model_registry)
        self.fire_smoke_detector = FireSmokeDetector(config, self.model_registry)
        self.sos_detector = SOSDetector(config)
        self.abandoned_detector = AbandonedObjectDetector(config)
        self.loitering_detector = LoiteringDetector(config)
        self.exam_detector = ExamSignalDetector(config)
        self.entry_exit = EntryExitCounter(self.width, self.height)
        self.heatmap = HeatmapEngine(self.width, self.height)
        self.crowd = CrowdDetector(config)
        self.threat_analyzer = ThreatAnalyzer(config)
        self.risk = RiskScoreEngine()

        self.analytics = self._empty_analytics("idle")

    def start(self):
        if self.running:
            return True
        source = self._resolve_source()
        if isinstance(source, int):
            self.capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        else:
            self.capture = cv2.VideoCapture(source)
        
        if not self.capture.isOpened():
            self.analytics = self._empty_analytics(f"unable to open source {source}")
            return False
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        return True

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)
        if self.capture is not None:
            self.capture.release()
        self.capture = None

    def update_controls(self, controls):
        features = self.config.setdefault("features", {})
        for key, value in controls.items():
            if key in features:
                features[key] = bool(value)
                queries.save_control(self.conn, key, bool(value))
        self.model_registry.sync_features(features)
        return features

    def get_controls(self):
        return dict(self.config.get("features", {}))

    def set_model_enabled(self, slot_name, enabled):
        return self.model_registry.set_slot_enabled(slot_name, bool(enabled))

    def get_analytics(self):
        with self.lock:
            return dict(self.analytics)

    def get_jpeg(self):
        with self.lock:
            return self.latest_jpeg

    def mjpeg_frames(self):
        self.start()
        while True:
            jpeg = self.get_jpeg() or self._blank_jpeg()
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            time.sleep(max(0.01, 1.0 / max(1.0, self.fps_limit)))

    def _loop(self):
        frame_interval = 1.0 / max(1.0, self.fps_limit)
        while self.running:
            start = time.time()
            ok, frame = self.capture.read()
            if not ok:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.05)
                continue
            frame = cv2.resize(frame, (self.width, self.height))
            processed = self.process_frame(frame)
            self.frame_times.append(time.time())
            ok, buffer = cv2.imencode(".jpg", processed, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
            if ok:
                with self.lock:
                    self.latest_frame = processed
                    self.latest_jpeg = buffer.tobytes()
            elapsed = time.time() - start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)

    def process_frame(self, frame):
        self.frame_index += 1
        features = self.config.get("features", {})
        alerts   = []

        # ── NightWatch 2.0 ────────────────────────────────────────────
        night = {}
        if features.get("night_vision", True):
            night      = self.nightwatch.process(frame)
            frame      = night["frame"]
            night_mode = night.get("night_mode", False)
            light_mode = night.get("light_mode", "bright")
            brightness = night.get("brightness", 128.0)
        else:
            night_mode = False
            light_mode = "bright"
            brightness = 255.0

        # Emit NIGHT_MODE transition alert
        if night_mode and not self.last_night_mode:
            alerts.append({
                "alert_type":  "NIGHT_MODE",
                "tier":        4,
                "description": f"NightWatch 2.0 activated — mode: {light_mode}",
                "payload":     {"brightness": brightness, "light_mode": light_mode},
            })
        self.last_night_mode = night_mode

        # Propagate dark-scene human alerts from NightWatch directly
        for nw_alert in night.get("alerts", []):
            alerts.append(nw_alert)

        # Legacy shadow_motion alert (non-human generic motion)
        non_human_boxes = [
            b for b in night.get("motion_boxes", [])
            if not any(
                b[0] >= s["bbox"][0] and b[1] >= s["bbox"][1]
                for s in night.get("silhouettes", [])
            )
        ]
        if features.get("shadow_motion", True) and non_human_boxes:
            alerts.append({
                "alert_type":  "SHADOW_MOTION",
                "tier":        3,
                "description": f"Generic shadow/motion in {len(non_human_boxes)} region(s)",
                "payload": {"motion_boxes": non_human_boxes[:5]},
            })

        # ── Person detection (light-level aware) ─────────────────────
        person = self.person_tracker.process(
            frame, night_mode=night_mode, light_mode=light_mode
        )
        frame  = person["frame"]
        tracks = person["tracks"]

        # ── Pose detection (dark-mode aware) ─────────────────────────
        postures = {}
        raw_poses = []
        if features.get("pose_detection", True):
            # Skip heavy pose in extreme dark if no persons detected (perf optimisation)
            if light_mode == "extreme_dark" and not tracks:
                pass
            else:
                pose = self.pose_detector.process(
                    frame, tracks, self.frame_index,
                    night_mode=night_mode, light_mode=light_mode
                )
                frame    = pose["frame"]
                postures = pose["postures"]
                alerts.extend(pose["alerts"])
                raw_poses = self.pose_detector.cached_pose_boxes

        # ── Weapon detection (dark-mode aware) ───────────────────────
        if features.get("weapon_detection", True):
            weapon = self.weapon_detector.process(
                frame, night_mode=night_mode, light_mode=light_mode,
                person_tracks=tracks
            )
            frame = weapon["frame"]
            alerts.extend(weapon["alerts"])

        # ── Fire / Smoke ──────────────────────────────────────────────
        if features.get("fire_detection", True) or features.get("smoke_detection", True):
            fire_smoke = self.fire_smoke_detector.process(frame, self.frame_index)
            frame      = fire_smoke["frame"]
            for alert in fire_smoke["alerts"]:
                if alert["alert_type"] == "FIRE"  and not features.get("fire_detection",  True):
                    continue
                if alert["alert_type"] == "SMOKE" and not features.get("smoke_detection", True):
                    continue
                alerts.append(alert)

        # ── SOS ───────────────────────────────────────────────────────
        if features.get("silent_sos", True):
            sos   = self.sos_detector.process(frame)
            frame = sos["frame"]
            alerts.extend(sos["alerts"])

        # ── Group Threat / Assault Analysis ───────────────────────────
        assault_threats = self.threat_analyzer.analyze(
            {t["id"]: t["bbox"] for t in tracks},
            raw_poses,
            weapon.get("detections", []) if "weapon" in locals() else []
        )
        for t in assault_threats:
            alerts.append({
                "alert_type": t["type"],
                "tier": t["tier"],
                "description": t["description"],
                "track_id": t["track_ids"][0] if t["track_ids"] else None,
                "payload": {"involved": t["track_ids"]}
            })
            for tid in t["track_ids"]:
                # Color code tracked boxes with high threat
                if tid in self.person_tracker.tracks:
                    self.person_tracker.tracks[tid]["status"] = "threat"

        # ── Publishing & Analytics ──────────────────────────────────────────
        if features.get("abandoned_object", True):
            alerts.extend(
                self.abandoned_detector.process(person["all_detections"], tracks)
            )

        # ── Loitering ─────────────────────────────────────────────────
        if features.get("loitering", True):
            alerts.extend(self.loitering_detector.process(tracks))

        # ── Exam signals (skip in extreme dark for performance) ────────
        if features.get("exam_signals", False) and light_mode != "extreme_dark":
            exam  = self.exam_detector.process(frame, tracks, postures)
            frame = exam["frame"]
            alerts.extend(exam["alerts"])

        # ── Entry / Exit ──────────────────────────────────────────────
        entry_count = exit_count = 0
        if features.get("entry_exit", True):
            entry       = self.entry_exit.process(frame, tracks)
            frame       = entry["frame"]
            entry_count = entry["entry_count"]
            exit_count  = entry["exit_count"]

        # ── Heatmap (skip in extreme dark for performance) ────────────
        zones = {}
        if features.get("heatmap", True) and light_mode != "extreme_dark":
            heat  = self.heatmap.process(frame, tracks, draw=True)
            frame = heat["frame"]
            zones = heat["zone_counts"]

        # ── Crowd ─────────────────────────────────────────────────────
        if features.get("crowd_detection", True):
            alerts.extend(self.crowd.process(tracks))

        published = self._publish_alerts(alerts, frame)
        self._write_person_rows(tracks, entry_count, exit_count)
        self._draw_overlay(frame, tracks, published, entry_count, exit_count,
                           night_mode=night_mode, light_mode=light_mode)
        self._update_analytics(tracks, zones, published, entry_count, exit_count, night)
        return frame

    def _publish_alerts(self, alerts, frame):
        published = []
        for alert in alerts:
            risk = self.risk.update_from_alert(alert)
            if risk:
                queries.upsert_risk_score(
                    self.conn,
                    risk["track_id"],
                    self.camera_id,
                    risk["score"],
                    risk["tier"],
                )
            result = self.alert_bus.publish(
                alert["alert_type"],
                alert["tier"],
                alert["description"],
                frame=frame,
                track_id=alert.get("track_id"),
                camera_id=self.camera_id,
                payload=alert.get("payload"),
                cooldown_key=f"{alert['alert_type']}:{alert.get('track_id', 'global')}",
            )
            if result:
                published.append(result)
        return published

    def _write_person_rows(self, tracks, entry_count, exit_count):
        for track_id_str in tracks:
            track_id = int(track_id_str)
            risk = self.risk.scores.get(track_id, 0)
            queries.upsert_person(
                self.conn,
                track_id,
                self.camera_id,
                self.risk.score_tier(risk),
                entry_count,
                exit_count,
            )

    def _update_analytics(self, tracks, zones, published, entry_count, exit_count, night):
        with self.lock:
            self.analytics = {
                "system":               "SecureVista NOVA",
                "status":               "active" if self.running else "inactive",
                "frame_index":          self.frame_index,
                "people_count":         len(tracks),
                "entry_count":          entry_count,
                "exit_count":           exit_count,
                "zones":                zones,
                "risk_scores":          self.risk.snapshot(),
                "night_mode":           night.get("night_mode", False),
                "light_mode":           night.get("light_mode", "bright"),
                "brightness":           night.get("brightness"),
                "silhouette_count":     len(night.get("silhouettes", [])),
                "fps":                  self._fps(),
                "recent_alerts":        self.alert_bus.recent(limit=10),
                "last_published_alerts": published,
                "whatsapp_status":      self.alert_bus.get_whatsapp_status(),
                "features":             self.get_controls(),
                "source":               self.get_source_status(),
                "models":               self.model_status(),
            }

    def _draw_overlay(self, frame, tracks, published, entry_count, exit_count,
                      night_mode=False, light_mode="bright"):
        cv2.rectangle(frame, (10, self.height - 170), (540, self.height - 10), (0, 0, 0), -1)
        cv2.putText(frame, "SecureVista NOVA 2.0",
                    (20, self.height - 140), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.putText(frame, f"People: {len(tracks)}  Entry: {entry_count}  Exit: {exit_count}",
                    (20, self.height - 108), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(frame, f"Alerts this frame: {len(published)}",
                    (20, self.height - 78), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(frame, f"Frame: {self.frame_index}",
                    (20, self.height - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 2)
        # NightWatch 2.0 status
        if night_mode:
            mode_color = (0, 100, 255) if light_mode == "extreme_dark" else (80, 220, 80)
            mode_label = f"NIGHTWATCH [{light_mode.upper()}]"
            cv2.putText(frame, mode_label,
                        (20, self.height - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, mode_color, 1)

    def _resolve_source(self):
        source = self.config.get("camera", {}).get("source", 0)
        if isinstance(source, int):
            return source
        if isinstance(source, str) and source.isdigit():
            return int(source)
        path = Path(str(source))
        if path.exists():
            return str(path)
        root = Path(__file__).resolve().parents[2]
        candidate = root / str(source)
        if candidate.exists():
            return str(candidate)
        for fallback in ("test5.mp4", "test4.mp4", "test3.mp4", "test1.mp4", "test.mp4"):
            candidate = root / fallback
            if candidate.exists():
                return str(candidate)
        return source

    def _empty_analytics(self, status):
        return {
            "system": "SecureVista NOVA",
            "status": status,
            "people_count": 0,
            "entry_count": 0,
            "exit_count": 0,
            "zones": {},
            "risk_scores": {},
            "recent_alerts": [],
            "fps": 0,
            "features": self.get_controls(),
            "source": self.get_source_status(),
            "models": self.model_status(),
        }

    def switch_source(self, mode, source=None):
        mode = str(mode or "test").lower()
        if mode not in {"test", "camera"}:
            raise ValueError("mode must be 'test' or 'camera'")

        camera_cfg = self.config.setdefault("camera", {})
        if source is not None:
            if mode == "test":
                camera_cfg["test_source"] = source
            else:
                camera_cfg["camera_source"] = int(source) if str(source).isdigit() else source

        camera_cfg["mode"] = mode
        camera_cfg["source"] = camera_cfg.get("test_source") if mode == "test" else camera_cfg.get("camera_source", 0)
        self.source_mode = mode
        self.source_label = str(camera_cfg["source"])

        was_running = self.running
        if was_running:
            self.stop()
            return self.start()
        return True

    def get_source_status(self):
        return {
            "mode": self.config.get("camera", {}).get("mode", self.source_mode),
            "source": self.config.get("camera", {}).get("source", self.source_label),
            "test_source": self.config.get("camera", {}).get("test_source", "test5.mp4"),
            "camera_source": self.config.get("camera", {}).get("camera_source", 0),
            "available_test_videos": self.available_test_videos(),
        }

    def available_test_videos(self):
        root = Path(__file__).resolve().parents[2]
        return [
            {"name": path.name, "path": str(path), "size_mb": round(path.stat().st_size / (1024 * 1024), 2)}
            for path in sorted(root.glob("test*.mp4"))
        ]

    def model_status(self):
        status = self.model_registry.status()
        status["mediapipe_pose"]["loaded"] = self.pose_detector.classifier is not None
        status["sos"] = {"loaded": False, "status": "placeholder", "feature": "silent_sos"}
        status["exam_signals"] = {
            "loaded": False,
            "status": "disabled" if not self.exam_detector.enabled else "placeholder",
            "feature": "exam_signals",
        }
        return status

    def _blank_jpeg(self):
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        cv2.putText(frame, "SecureVista NOVA starting...", (350, self.height // 2), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        ok, buffer = cv2.imencode(".jpg", frame)
        return buffer.tobytes() if ok else b""

    def _fps(self):
        if len(self.frame_times) < 2:
            return 0
        elapsed = self.frame_times[-1] - self.frame_times[0]
        if elapsed <= 0:
            return 0
        return round((len(self.frame_times) - 1) / elapsed, 2)
