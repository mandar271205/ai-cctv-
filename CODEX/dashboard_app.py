from __future__ import annotations

import argparse
import threading
import time
from dataclasses import asdict, dataclass

import cv2
from flask import Flask, Response, jsonify, request

from core.alert_orchestrator import AlertEvent, AlertOrchestrator
from core.config import load_config
from core.local_db import LocalIncidentLogger
from loitering.detector import LoiteringDetector

APP_CONFIG = load_config()


@dataclass
class DashboardConfig:
    camera: str = str(APP_CONFIG["camera"]["source"])
    model: str = APP_CONFIG["models"]["person"]
    pose_model: str = APP_CONFIG["models"]["pose"]
    tracker: str = APP_CONFIG["models"]["tracker"]
    threshold: int = int(APP_CONFIG["thresholds"]["loitering_seconds"])
    loitering: bool = bool(APP_CONFIG["features"]["loitering"])
    pose: bool = bool(APP_CONFIG["features"]["pose"])
    weapon: bool = bool(APP_CONFIG["features"]["weapon"])
    hand_sos: bool = bool(APP_CONFIG["features"]["hand_sos"])
    abandoned: bool = bool(APP_CONFIG["features"]["abandoned"])
    exam_cheating: bool = bool(APP_CONFIG["features"]["exam_cheating"])
    night_vision: bool = bool(APP_CONFIG["features"]["night_vision"])
    shadow_detection: bool = bool(APP_CONFIG["features"]["shadow_detection"])
    fast: bool = False
    weapon_confidence: float = float(APP_CONFIG["thresholds"]["weapon_confidence"])
    weapon_confirm_frames: int = int(APP_CONFIG["thresholds"]["weapon_confirm_frames"])
    abandon_threshold: int = int(APP_CONFIG["thresholds"]["abandon_seconds"])
    owner_radius: int = int(APP_CONFIG["thresholds"]["owner_radius_px"])
    camera_id: str = APP_CONFIG["camera"]["id"]


def camera_source(value: str):
    try:
        return int(value)
    except ValueError:
        return value


class DashboardRuntime:
    def __init__(self):
        self.config = DashboardConfig()
        self.lock = threading.RLock()
        self.capture = None
        self.detector = None
        self.running = False
        self.latest_raw_frame = None
        self.latest_raw_seq = 0
        self.processed_seq = 0
        self.last_frame = None
        self.last_status = "stopped"
        self.last_threats = []
        self.last_loiterers = []
        self.capture_thread = None
        self.inference_thread = None
        self.frames_captured = 0
        self.frames_processed = 0
        self.fps_started_at = time.time()
        self.incident_logger = LocalIncidentLogger()
        self.alerts = AlertOrchestrator(self.incident_logger)
        self.alerts.start()
        self.logged_events: dict[str, float] = {}

    def _intervals(self):
        if self.config.fast:
            return {"pose": 4, "weapon": 12, "hand": 14, "object": 8}
        return {
            "pose": int(APP_CONFIG["performance"]["pose_interval"]),
            "weapon": int(APP_CONFIG["performance"]["weapon_interval"]),
            "hand": int(APP_CONFIG["performance"]["hand_interval"]),
            "object": int(APP_CONFIG["performance"]["object_interval"]),
        }

    def _build_detector(self):
        intervals = self._intervals()
        return LoiteringDetector(
            model_path=self.config.model,
            pose_model_path=self.config.pose_model,
            tracker_config=self.config.tracker,
            threshold_secs=self.config.threshold,
            enable_loitering=self.config.loitering,
            enable_pose=self.config.pose,
            pose_interval=intervals["pose"],
            enable_weapon_detection=self.config.weapon,
            weapon_model_path=APP_CONFIG["models"]["weapon"],
            weapon_interval=intervals["weapon"],
            weapon_confidence=self.config.weapon_confidence,
            weapon_confirm_frames=self.config.weapon_confirm_frames,
            enable_hand_sos=self.config.hand_sos,
            hand_model_path=APP_CONFIG["models"]["hand_sos"],
            hand_interval=intervals["hand"],
            enable_abandoned=self.config.abandoned,
            abandon_threshold=self.config.abandon_threshold,
            owner_radius=self.config.owner_radius,
            object_interval=intervals["object"],
            inference_size=int(APP_CONFIG["performance"]["inference_size"]),
            loiter_realert_secs=int(APP_CONFIG["thresholds"]["loiter_realert_seconds"]),
            pose_alert_cooldown_secs=int(APP_CONFIG["thresholds"]["pose_alert_cooldown_seconds"]),
            enable_exam_cheating=self.config.exam_cheating,
            enable_night_vision=self.config.night_vision,
            enable_shadow_detection=self.config.shadow_detection,
            night_model_path=APP_CONFIG["models"]["night_person"],
            night_dark_brightness=float(APP_CONFIG["thresholds"]["night_dark_brightness"]),
            night_interval=int(APP_CONFIG["performance"]["night_interval"]),
        )

    def start(self):
        with self.lock:
            if self.running:
                return
            self.detector = self._build_detector()
            self.capture = cv2.VideoCapture(camera_source(self.config.camera))
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self.capture.isOpened():
                self.last_status = f"camera open failed: {self.config.camera}"
                self.capture = None
                return
            self.running = True
            self.last_status = "running"
            self.latest_raw_frame = None
            self.latest_raw_seq = 0
            self.processed_seq = 0
            self.frames_captured = 0
            self.frames_processed = 0
            self.fps_started_at = time.time()
            self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.inference_thread = threading.Thread(target=self._inference_loop, daemon=True)
            self.capture_thread.start()
            self.inference_thread.start()

    def stop(self):
        with self.lock:
            self.running = False
            self.last_status = "stopped"
        if self.capture_thread:
            self.capture_thread.join(timeout=2)
        if self.inference_thread:
            self.inference_thread.join(timeout=2)
        with self.lock:
            if self.capture is not None:
                self.capture.release()
            self.capture = None
            self.detector = None
            self.latest_raw_frame = None

    def restart(self):
        self.stop()
        self.start()

    def update_config(self, values: dict):
        bool_fields = {
            "loitering",
            "pose",
            "weapon",
            "hand_sos",
            "abandoned",
            "exam_cheating",
            "night_vision",
            "shadow_detection",
            "fast",
        }
        int_fields = {"threshold", "weapon_confirm_frames", "abandon_threshold", "owner_radius"}
        float_fields = {"weapon_confidence"}
        str_fields = {"camera", "model", "pose_model", "tracker", "camera_id"}

        with self.lock:
            for key, value in values.items():
                if not hasattr(self.config, key):
                    continue
                if key in bool_fields:
                    setattr(self.config, key, bool(value))
                elif key in int_fields:
                    setattr(self.config, key, int(value))
                elif key in float_fields:
                    setattr(self.config, key, float(value))
                elif key in str_fields:
                    setattr(self.config, key, str(value))

        if self.running:
            self.restart()

    def _capture_loop(self):
        while True:
            with self.lock:
                if not self.running or self.capture is None:
                    break
                capture = self.capture

            ok, frame = capture.read()
            if not ok:
                with self.lock:
                    self.last_status = "no frames"
                    self.running = False
                break

            with self.lock:
                self.latest_raw_frame = frame
                self.latest_raw_seq += 1
                self.frames_captured += 1
                if self.last_frame is None:
                    self.last_frame = frame

    def _inference_loop(self):
        while True:
            with self.lock:
                if not self.running or self.detector is None:
                    break
                detector = self.detector
                frame = None if self.latest_raw_frame is None else self.latest_raw_frame.copy()
                raw_seq = self.latest_raw_seq

            if frame is None or raw_seq == self.processed_seq:
                time.sleep(0.005)
                continue

            try:
                annotated, loiterers = detector.process_frame(frame)
            except Exception as exc:
                annotated = frame
                with self.lock:
                    self.last_status = f"processing error: {exc}"
                    self.running = False
                break

            with self.lock:
                self.processed_seq = raw_seq
                self.frames_processed += 1
                self.last_frame = annotated
                self.last_loiterers = loiterers
                self.last_threats = detector.current_threats
                elapsed = max(0.1, time.time() - self.fps_started_at)
                self.last_status = (
                    f"running | processed {self.frames_processed / elapsed:.1f} fps | "
                    f"camera {self.frames_captured / elapsed:.1f} fps"
                )
            self._log_events(annotated, detector.current_threats, loiterers)

    def _should_log(self, key: str, cooldown: int) -> bool:
        now = time.time()
        previous = self.logged_events.get(key, 0.0)
        if now - previous < cooldown:
            return False
        self.logged_events[key] = now
        return True

    def _log_events(self, frame, threats, loiterers) -> None:
        for threat in threats[:6]:
            track_ids = threat.get("track_ids", [])
            track_id = track_ids[0] if track_ids else "scene"
            key = f"threat:{threat.get('type')}:{track_id}"
            if not self._should_log(key, 30):
                continue
            self.alerts.submit(
                AlertEvent(
                    camera_id=self.config.camera_id,
                    incident_type=threat.get("type", "THREAT"),
                    tier=int(threat.get("tier", 2)),
                    frame=frame,
                    track_id=track_id,
                    details=threat.get("label"),
                )
            )

        for loiterer in loiterers[:6]:
            track_id = loiterer.get("id")
            key = f"loitering:{track_id}"
            if not self._should_log(key, 60):
                continue
            self.alerts.submit(
                AlertEvent(
                    camera_id=self.config.camera_id,
                    incident_type="LOITERING",
                    tier=3,
                    frame=frame,
                    track_id=track_id,
                    confidence=loiterer.get("posture_confidence"),
                    details=f"duration={loiterer.get('duration')}s posture={loiterer.get('posture')} motion={loiterer.get('motion')}",
                )
            )

    def jpeg_stream(self):
        while True:
            with self.lock:
                frame = None if self.last_frame is None else self.last_frame.copy()
            if frame is None:
                frame = self._placeholder_frame()

            ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            if ok:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
            time.sleep(0.04)

    @staticmethod
    def _placeholder_frame():
        frame = 255 * __import__("numpy").ones((540, 960, 3), dtype="uint8")
        cv2.putText(
            frame,
            "SecureVista Dashboard - press Start Camera",
            (170, 270),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (40, 40, 40),
            2,
        )
        return frame

    def status(self):
        with self.lock:
            return {
                "running": self.running,
                "status": self.last_status,
                "config": asdict(self.config),
                "threats": self.last_threats[:8],
                "loiterers": self.last_loiterers[:8],
                "incidents": self.incident_logger.recent_incidents(12),
                "frames_captured": self.frames_captured,
                "frames_processed": self.frames_processed,
            }


app = Flask(__name__)
runtime = DashboardRuntime()


INDEX_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SecureVista Dashboard</title>
  <style>
    :root { color-scheme: dark; --bg:#101113; --panel:#191b1f; --line:#2b2f36; --text:#f2f4f8; --muted:#9aa3af; --red:#ef4444; --green:#22c55e; --amber:#f59e0b; --blue:#38bdf8; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: Inter, Segoe UI, Arial, sans-serif; background:var(--bg); color:var(--text); }
    header { height:64px; display:flex; align-items:center; justify-content:space-between; padding:0 22px; border-bottom:1px solid var(--line); background:#14161a; }
    h1 { margin:0; font-size:20px; letter-spacing:0; }
    .status { display:flex; gap:10px; align-items:center; color:var(--muted); font-size:14px; }
    .dot { width:10px; height:10px; border-radius:50%; background:var(--red); }
    .dot.on { background:var(--green); }
    main { display:grid; grid-template-columns: minmax(0, 1fr) 360px; min-height:calc(100vh - 64px); }
    .feed { padding:18px; }
    .feed img { width:100%; max-height:calc(100vh - 102px); object-fit:contain; background:#060708; border:1px solid var(--line); border-radius:8px; }
    aside { border-left:1px solid var(--line); background:var(--panel); padding:16px; overflow:auto; }
    section { padding:14px 0; border-bottom:1px solid var(--line); }
    h2 { margin:0 0 12px; font-size:14px; color:#d5dae2; }
    .row { display:flex; gap:8px; margin-bottom:10px; align-items:center; }
    button { height:36px; border:1px solid var(--line); background:#22262d; color:var(--text); border-radius:6px; padding:0 12px; cursor:pointer; }
    button.primary { background:#2563eb; border-color:#2563eb; }
    button.danger { background:#7f1d1d; border-color:#991b1b; }
    label.toggle { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:9px 0; font-size:14px; color:#e7eaf0; }
    input[type=checkbox] { width:18px; height:18px; }
    input[type=number], input[type=text], select { width:100%; height:34px; border:1px solid var(--line); background:#101216; color:var(--text); border-radius:6px; padding:0 9px; }
    .grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
    .metric { background:#101216; border:1px solid var(--line); border-radius:8px; padding:10px; min-height:48px; }
    .metric strong { display:block; font-size:12px; color:var(--muted); margin-bottom:5px; }
    .metric span { font-size:14px; }
    pre { white-space:pre-wrap; background:#101216; border:1px solid var(--line); border-radius:8px; padding:10px; min-height:88px; font-size:12px; color:#cbd5e1; }
    @media (max-width: 980px) { main { grid-template-columns:1fr; } aside { border-left:0; border-top:1px solid var(--line); } }
  </style>
</head>
<body>
  <header>
    <h1>SECUREVISTA</h1>
    <div class="status"><span id="dot" class="dot"></span><span id="status">stopped</span></div>
  </header>
  <main>
    <div class="feed">
      <img id="feed" src="/video_feed" alt="Live SecureVista feed">
    </div>
    <aside>
      <section>
        <h2>Camera</h2>
        <div class="row"><button class="primary" onclick="start()">Start Camera</button><button class="danger" onclick="stop()">Stop</button></div>
        <input id="camera" type="text" value="0">
      </section>
      <section>
        <h2>Feature Buttons</h2>
        <label class="toggle">Loitering <input id="loitering" type="checkbox" checked onchange="apply()"></label>
        <label class="toggle">Pose/Posture <input id="pose" type="checkbox" checked onchange="apply()"></label>
        <label class="toggle">Weapon <input id="weapon" type="checkbox" checked onchange="apply()"></label>
        <label class="toggle">Silent SOS <input id="hand_sos" type="checkbox" checked onchange="apply()"></label>
        <label class="toggle">Abandoned Object <input id="abandoned" type="checkbox" checked onchange="apply()"></label>
        <label class="toggle">Exam Signals <input id="exam_cheating" type="checkbox" checked onchange="apply()"></label>
        <label class="toggle">Night Vision <input id="night_vision" type="checkbox" checked onchange="apply()"></label>
        <label class="toggle">Shadow Motion <input id="shadow_detection" type="checkbox" checked onchange="apply()"></label>
        <label class="toggle">Fast Mode <input id="fast" type="checkbox" onchange="apply()"></label>
      </section>
      <section>
        <h2>Thresholds</h2>
        <div class="grid">
          <div><label>Loitering sec</label><input id="threshold" type="number" value="10" min="1"></div>
          <div><label>Abandon sec</label><input id="abandon_threshold" type="number" value="20" min="1"></div>
          <div><label>Weapon conf</label><input id="weapon_confidence" type="number" value="0.65" step="0.05" min="0.1" max="0.95"></div>
          <div><label>Owner radius</label><input id="owner_radius" type="number" value="200" min="20"></div>
        </div>
        <div class="row" style="margin-top:10px"><button onclick="apply()">Apply Settings</button></div>
      </section>
      <section>
        <h2>Models</h2>
        <label>Person model</label><input id="model" type="text" value="yolov8s.pt">
        <label>Pose model</label><input id="pose_model" type="text" value="yolov8s-pose.pt">
        <label>Tracker</label><input id="tracker" type="text" value="botsort.yaml">
      </section>
      <section>
        <h2>Live Status</h2>
        <div class="grid">
          <div class="metric"><strong>Threats</strong><span id="threatCount">0</span></div>
          <div class="metric"><strong>Loiterers</strong><span id="loiterCount">0</span></div>
        </div>
        <pre id="events">No events yet.</pre>
      </section>
    </aside>
  </main>
  <script>
    const ids = ["camera","model","pose_model","tracker","threshold","weapon_confidence","abandon_threshold","owner_radius","loitering","pose","weapon","hand_sos","abandoned","exam_cheating","night_vision","shadow_detection","fast"];
    function values() {
      const out = {};
      for (const id of ids) {
        const el = document.getElementById(id);
        out[id] = el.type === "checkbox" ? el.checked : el.value;
      }
      return out;
    }
    async function apply() {
      await fetch("/api/config", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(values())});
      poll();
    }
    async function start() { await apply(); await fetch("/api/start", {method:"POST"}); poll(); }
    async function stop() { await fetch("/api/stop", {method:"POST"}); poll(); }
    async function poll() {
      const res = await fetch("/api/status");
      const data = await res.json();
      document.getElementById("status").textContent = data.status;
      document.getElementById("dot").className = data.running ? "dot on" : "dot";
      document.getElementById("threatCount").textContent = data.threats.length;
      document.getElementById("loiterCount").textContent = data.loiterers.length;
      document.getElementById("events").textContent = JSON.stringify({threats:data.threats, loiterers:data.loiterers, incidents:data.incidents}, null, 2);
    }
    setInterval(poll, 1000);
    poll();
  </script>
</body>
</html>
"""


@app.get("/")
def index():
    return INDEX_HTML


@app.get("/video_feed")
def video_feed():
    return Response(runtime.jpeg_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/status")
def status():
    return jsonify(runtime.status())


@app.post("/api/config")
def config():
    runtime.update_config(request.get_json(force=True) or {})
    return jsonify(runtime.status())


@app.post("/api/start")
def start():
    runtime.start()
    return jsonify(runtime.status())


@app.post("/api/stop")
def stop():
    runtime.stop()
    return jsonify(runtime.status())


@app.post("/api/incidents/<int:incident_id>/ack")
def acknowledge(incident_id: int):
    body = request.get_json(silent=True) or {}
    runtime.incident_logger.acknowledge(incident_id, body.get("guard_name", "guard"))
    return jsonify(runtime.status())


def build_parser():
    parser = argparse.ArgumentParser(description="SecureVista local dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
