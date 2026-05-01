from __future__ import annotations

import argparse
import queue
import sys
import threading
import time

import cv2

from alerts.telegram_alert import ThreatAlertBot
from core.alert_orchestrator import AlertEvent, AlertOrchestrator
from core.config import load_config
from core.local_db import LocalIncidentLogger
from loitering.detector import LoiteringDetector

APP_CONFIG = load_config()


class AsyncPipeline:
    def __init__(
        self,
        detector,
        source,
        alert_bot=None,
        alert_orchestrator: AlertOrchestrator | None = None,
        camera_id: str = "CAM-01",
        max_frames: int = 0,
        headless: bool = False,
    ):
        self.detector = detector
        self.source = source
        self.alert_bot = alert_bot
        self.alert_orchestrator = alert_orchestrator
        self.camera_id = camera_id
        self.max_frames = max_frames
        self.headless = headless
        self.frame_q = queue.Queue(maxsize=4)
        self.result_q = queue.Queue(maxsize=2)
        self.running = False
        self.frames_seen = 0
        self.last_threat_print = 0.0

    def _capture_thread(self):
        capture = cv2.VideoCapture(camera_source(self.source))
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not capture.isOpened():
            print(f"Could not open camera/video source: {self.source}", file=sys.stderr)
            self.running = False
            return

        while self.running:
            ok, frame = capture.read()
            if not ok:
                self.running = False
                break

            self.frames_seen += 1
            if self.frame_q.full():
                try:
                    self.frame_q.get_nowait()
                except queue.Empty:
                    pass
            self.frame_q.put(frame)

            if self.max_frames and self.frames_seen >= self.max_frames:
                self.running = False
                break

        capture.release()

    def _inference_thread(self):
        while self.running or not self.frame_q.empty():
            try:
                frame = self.frame_q.get(timeout=0.5)
            except queue.Empty:
                continue

            annotated_frame, loiterers = self.detector.process_frame(frame)
            now = time.time()
            if self.detector.current_threats and now - self.last_threat_print >= 1:
                summary = " | ".join(
                    f"TIER-{threat['tier']} {threat['type']} ids={threat['track_ids']}"
                    for threat in self.detector.current_threats[:4]
                )
                print(f"Threats: {summary}", flush=True)
                if self.alert_bot is not None:
                    self.alert_bot.send_threats(
                        annotated_frame,
                        self.detector.current_threats,
                        self.detector.current_people,
                    )
                if self.alert_orchestrator is not None:
                    for threat in self.detector.current_threats[:4]:
                        track_ids = threat.get("track_ids", [])
                        self.alert_orchestrator.submit(
                            AlertEvent(
                                camera_id=self.camera_id,
                                incident_type=threat["type"],
                                tier=int(threat["tier"]),
                                frame=annotated_frame,
                                track_id=track_ids[0] if track_ids else None,
                                details=threat.get("label"),
                            )
                        )
                self.last_threat_print = now

            if loiterers:
                summary = ", ".join(
                    f"{item['id']}:{item.get('posture', 'unknown')}:{item.get('motion', 'tracking')}"
                    for item in loiterers
                )
                print(f"Active loiterers: count={len(loiterers)} {summary}", flush=True)

            if self.result_q.full():
                try:
                    self.result_q.get_nowait()
                except queue.Empty:
                    pass
            self.result_q.put(annotated_frame)

    def run(self) -> int:
        self.running = True
        threads = [
            threading.Thread(target=self._capture_thread, daemon=True),
            threading.Thread(target=self._inference_thread, daemon=True),
        ]
        for thread in threads:
            thread.start()

        print("Running async pipeline." if self.headless else "Running async pipeline. Press q to quit.", flush=True)
        while self.running or not self.result_q.empty():
            try:
                frame = self.result_q.get(timeout=0.1)
            except queue.Empty:
                continue

            if not self.headless:
                cv2.imshow("SecureVista Loitering Demo", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    self.running = False
                    break

        for thread in threads:
            thread.join(timeout=2)
        cv2.destroyAllWindows()
        return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SecureVista loitering demo")
    parser.add_argument("--camera", default=APP_CONFIG["camera"]["source"], help="Camera index or video file path")
    parser.add_argument("--threshold", type=int, default=int(APP_CONFIG["thresholds"]["loitering_seconds"]), help="Loitering threshold in seconds")
    parser.add_argument("--camera-id", default=APP_CONFIG["camera"]["id"], help="Camera ID for local incident logs")
    parser.add_argument("--model", default=APP_CONFIG["models"]["person"], help="YOLO person detector model")
    parser.add_argument("--pose-model", default=APP_CONFIG["models"]["pose"], help="YOLO pose model")
    parser.add_argument("--tracker", default=APP_CONFIG["models"]["tracker"], help="Ultralytics tracker config")
    parser.add_argument("--fast", action="store_true", help="Aggressive frame skipping for low-power CPUs")
    parser.add_argument("--async-pipeline", action="store_true", help="Use producer/consumer queues for fresher frames")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop automatically after this many frames")
    parser.add_argument("--headless", action="store_true", help="Run without opening the preview window")
    parser.add_argument("--no-pose", action="store_true", help="Disable YOLOv8 pose/posture analysis")
    parser.add_argument("--pose-interval", type=int, default=int(APP_CONFIG["performance"]["pose_interval"]), help="Run pose analysis every N frames")
    parser.add_argument("--no-weapons", action="store_true", help="Disable weapon detection")
    parser.add_argument(
        "--weapon-model",
        default=APP_CONFIG["models"]["weapon"],
        help="Custom YOLO weapon model path",
    )
    parser.add_argument("--weapon-interval", type=int, default=int(APP_CONFIG["performance"]["weapon_interval"]), help="Run weapon detection every N frames")
    parser.add_argument("--weapon-confidence", type=float, default=float(APP_CONFIG["thresholds"]["weapon_confidence"]), help="Weapon confidence threshold")
    parser.add_argument(
        "--coco-sharp-fallback",
        action="store_true",
        help="Also use COCO knife/scissors fallback. More sensitive, more false positives.",
    )
    parser.add_argument(
        "--weapon-confirm-frames",
        type=int,
        default=int(APP_CONFIG["thresholds"]["weapon_confirm_frames"]),
        help="Require a weapon to be seen this many detection cycles before showing it",
    )
    parser.add_argument("--no-hand-sos", action="store_true", help="Disable MediaPipe Silent SOS hand detection")
    parser.add_argument("--hand-model", default=APP_CONFIG["models"]["hand_sos"], help="MediaPipe hand landmarker task path")
    parser.add_argument("--hand-interval", type=int, default=int(APP_CONFIG["performance"]["hand_interval"]), help="Run hand SOS analysis every N frames")
    parser.add_argument("--abandon-threshold", type=int, default=int(APP_CONFIG["thresholds"]["abandon_seconds"]), help="Seconds before unattended object becomes abandoned")
    parser.add_argument("--owner-radius", type=int, default=int(APP_CONFIG["thresholds"]["owner_radius_px"]), help="Pixel radius within which owner is considered nearby")
    parser.add_argument("--object-interval", type=int, default=int(APP_CONFIG["performance"]["object_interval"]), help="Run abandoned object detection every N frames")
    parser.add_argument("--no-abandoned", action="store_true", help="Disable abandoned object detection")
    parser.add_argument("--no-exam-cheating", action="store_true", help="Disable exam head-turn/phone-use signals")
    parser.add_argument("--no-alerts", action="store_true", help="Disable Telegram alerts")
    return parser


def camera_source(value: str):
    try:
        return int(value)
    except ValueError:
        return value


def main() -> int:
    args = build_parser().parse_args()
    if args.fast:
        args.pose_interval = max(args.pose_interval, 4)
        args.weapon_interval = max(args.weapon_interval, 10)
        args.hand_interval = max(args.hand_interval, 12)

    detector = LoiteringDetector(
        model_path=args.model,
        pose_model_path=args.pose_model,
        tracker_config=args.tracker,
        threshold_secs=args.threshold,
        enable_pose=not args.no_pose,
        pose_interval=args.pose_interval,
        enable_weapon_detection=not args.no_weapons,
        weapon_model_path=args.weapon_model,
        weapon_interval=args.weapon_interval,
        weapon_confidence=args.weapon_confidence,
        enable_coco_sharp_fallback=args.coco_sharp_fallback,
        weapon_confirm_frames=args.weapon_confirm_frames,
        enable_hand_sos=not args.no_hand_sos,
        hand_model_path=args.hand_model,
        hand_interval=args.hand_interval,
        enable_abandoned=not args.no_abandoned,
        abandon_threshold=args.abandon_threshold,
        owner_radius=args.owner_radius,
        object_interval=args.object_interval,
        inference_size=int(APP_CONFIG["performance"]["inference_size"]),
        loiter_realert_secs=int(APP_CONFIG["thresholds"]["loiter_realert_seconds"]),
        pose_alert_cooldown_secs=int(APP_CONFIG["thresholds"]["pose_alert_cooldown_seconds"]),
        enable_exam_cheating=not args.no_exam_cheating,
        enable_night_vision=bool(APP_CONFIG["features"]["night_vision"]),
        enable_shadow_detection=bool(APP_CONFIG["features"]["shadow_detection"]),
        night_model_path=APP_CONFIG["models"]["night_person"],
        night_dark_brightness=float(APP_CONFIG["thresholds"]["night_dark_brightness"]),
        night_interval=int(APP_CONFIG["performance"]["night_interval"]),
    )
    incident_logger = LocalIncidentLogger()
    alert_orchestrator = AlertOrchestrator(incident_logger)
    alert_orchestrator.start()
    alert_bot = None if args.no_alerts else ThreatAlertBot()

    @detector.on_alert
    def on_loitering(track_id, duration, bbox, frame, posture, nearby_weapons):
        posture_label = posture.get("label", "unknown")
        posture_confidence = posture.get("confidence", 0.0)
        weapon_summary = "none"
        if nearby_weapons:
            weapon_summary = ", ".join(
                f"{item['label']}({item['confidence']:.2f})" for item in nearby_weapons
            )
        print(
            "\nLOITERING ALERT | "
            f"person_id={track_id} | "
            f"duration={duration:.1f}s | "
            f"posture={posture_label} ({posture_confidence:.2f}) | "
            f"nearby_sharp_objects={weapon_summary}",
            flush=True,
        )
        alert_orchestrator.submit(
            AlertEvent(
                camera_id=args.camera_id,
                incident_type="LOITERING",
                tier=3,
                frame=frame,
                track_id=track_id,
                confidence=posture_confidence,
                details=f"duration={duration:.1f}s posture={posture_label} weapons={weapon_summary}",
            )
        )
        print("Local DB incident queued.")

    if args.async_pipeline:
        return AsyncPipeline(
            detector=detector,
            source=args.camera,
            alert_bot=alert_bot,
            alert_orchestrator=alert_orchestrator,
            camera_id=args.camera_id,
            max_frames=args.max_frames,
            headless=args.headless,
        ).run()

    capture = cv2.VideoCapture(camera_source(args.camera))
    if not capture.isOpened():
        print(f"Could not open camera/video source: {args.camera}", file=sys.stderr)
        return 1

    print("Press q to quit." if not args.headless else "Running headless.", flush=True)
    last_loiter_print = 0.0
    last_threat_print = 0.0
    frames_seen = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            print("No more frames available.")
            break

        frames_seen += 1
        annotated_frame, loiterers = detector.process_frame(frame)
        if loiterers and time.time() - last_loiter_print >= 1:
            summary = ", ".join(
                (
                f"{item['id']}:{item.get('posture', 'unknown')}:{item.get('motion', 'tracking')}"
                    + (
                        ":weapon="
                        + ",".join(weapon["label"] for weapon in item.get("nearby_weapons", []))
                        if item.get("nearby_weapons")
                        else ""
                    )
                )
                for item in loiterers
            )
            print(f"Active loiterers: count={len(loiterers)} {summary}", flush=True)
            last_loiter_print = time.time()

        if detector.current_threats and time.time() - last_threat_print >= 1:
            summary = " | ".join(
                f"TIER-{threat['tier']} {threat['type']} ids={threat['track_ids']}"
                for threat in detector.current_threats[:4]
            )
            print(f"Threats: {summary}", flush=True)
            if alert_bot is not None:
                alert_bot.send_threats(annotated_frame, detector.current_threats, detector.current_people)
            for threat in detector.current_threats[:4]:
                track_ids = threat.get("track_ids", [])
                alert_orchestrator.submit(
                    AlertEvent(
                        camera_id=args.camera_id,
                        incident_type=threat["type"],
                        tier=int(threat["tier"]),
                        frame=annotated_frame,
                        track_id=track_ids[0] if track_ids else None,
                        details=threat.get("label"),
                    )
                )
            last_threat_print = time.time()

        if not args.headless:
            cv2.imshow("SecureVista Loitering Demo", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if args.max_frames and frames_seen >= args.max_frames:
            print(f"Processed {frames_seen} frames. Stopping.", flush=True)
            break

    capture.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
