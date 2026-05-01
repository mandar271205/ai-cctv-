from flask import Flask, Response, jsonify, request
from flask_cors import CORS
import os
import time

from securevista_nova.blockchain import BlockchainLogger
from securevista_nova.config import load_config
from securevista_nova.db.models import init_db
from securevista_nova.pipeline.alert_bus import AlertBus
from securevista_nova.pipeline.frame_router import FrameRouter

try:
    from flask_socketio import SocketIO
except Exception:
    SocketIO = None


def create_app(config_path=None):
    config = load_config(config_path)
    app = Flask(__name__)
    CORS(app)

    socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading") if SocketIO else None
    conn = init_db(config["db"]["path"])
    chain_logger = BlockchainLogger(config)
    alert_bus = AlertBus(config, conn, chain_logger, socketio)
    router = FrameRouter(config, alert_bus, conn)

    app.config["NOVA_CONFIG"] = config
    app.config["NOVA_ROUTER"] = router
    app.config["NOVA_ALERT_BUS"] = alert_bus
    app.config["NOVA_DB"] = conn
    app.config["NOVA_SOCKETIO"] = socketio

    @app.route("/")
    def index():
        return """
        <!doctype html>
        <html>
        <head>
          <title>SecureVista NOVA</title>
          <style>
            body { margin:0; background:#0b1220; color:#e5edf7; font-family:Arial,sans-serif; }
            header { padding:18px 24px; background:#101a2e; display:flex; justify-content:space-between; gap:12px; align-items:center; flex-wrap:wrap; }
            main { display:grid; grid-template-columns: 1fr 420px; gap:18px; padding:18px; }
            img { width:100%; background:#000; border:1px solid #22314f; }
            pre { white-space:pre-wrap; background:#101a2e; padding:14px; border:1px solid #22314f; max-height:78vh; overflow:auto; }
            button, select, input { background:#16243d; border:1px solid #2c4269; color:#e5edf7; padding:10px 12px; font-weight:700; }
            button { cursor:pointer; }
            button.primary { background:#37a2ff; color:#03101f; border-color:#37a2ff; }
            .controls { display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
            .panel { background:#101a2e; border:1px solid #22314f; padding:12px; margin-bottom:12px; }
            label { font-size:12px; color:#9fb3d0; display:block; margin-bottom:4px; }
          </style>
        </head>
        <body>
          <header>
            <strong>SecureVista NOVA Unified Backend</strong>
            <div class="controls">
              <select id="mode">
                <option value="test">Test Video</option>
                <option value="camera">Real Camera</option>
              </select>
              <select id="testSource"></select>
              <input id="cameraSource" value="0" style="width:70px" title="Camera index or RTSP URL" />
              <button class="primary" onclick="applySource()">Apply Source</button>
              <button onclick="fetch('/api/start',{method:'POST'})">Start</button>
              <button onclick="fetch('/api/stop',{method:'POST'})">Stop</button>
            </div>
          </header>
          <main>
            <section><img src="/stream" /></section>
            <aside>
              <div class="panel">
                <label>Model toggles</label>
                <div id="toggles" class="controls"></div>
              </div>
              <div class="panel">
                <label>Loaded model slots</label>
                <div id="modelToggles" class="controls"></div>
              </div>
              <pre id="analytics">Loading...</pre>
            </aside>
          </main>
          <script>
            let lastFeatures = {};
            async function loadSource(){
              const res = await fetch('/api/source');
              const data = await res.json();
              document.getElementById('mode').value = data.mode;
              document.getElementById('cameraSource').value = data.camera_source;
              const select = document.getElementById('testSource');
              select.innerHTML = '';
              data.available_test_videos.forEach(v => {
                const option = document.createElement('option');
                option.value = v.name;
                option.textContent = `${v.name} (${v.size_mb} MB)`;
                select.appendChild(option);
              });
              select.value = data.test_source;
            }
            async function applySource(){
              const mode = document.getElementById('mode').value;
              const source = mode === 'test' ? document.getElementById('testSource').value : document.getElementById('cameraSource').value;
              await fetch('/api/source', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({mode, source})});
              await fetch('/api/start', {method:'POST'});
              refresh();
            }
            async function toggleFeature(key, value){
              await fetch('/api/controls', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({[key]: value})});
              refresh();
            }
            function renderToggles(features){
              const keys = Object.keys(features || {});
              const changed = JSON.stringify(features) !== JSON.stringify(lastFeatures);
              if (!changed) return;
              lastFeatures = features;
              const wrap = document.getElementById('toggles');
              wrap.innerHTML = '';
              keys.forEach(key => {
                const btn = document.createElement('button');
                btn.textContent = `${features[key] ? 'ON' : 'OFF'} ${key}`;
                btn.onclick = () => toggleFeature(key, !features[key]);
                wrap.appendChild(btn);
              });
            }
            async function toggleModel(slot, enabled){
              await fetch('/api/models', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({slot, enabled})});
              refresh();
            }
            function renderModelToggles(models){
              const wrap = document.getElementById('modelToggles');
              wrap.innerHTML = '';
              Object.entries(models || {}).forEach(([slot, model]) => {
                if (model.type !== 'yolo') return;
                const btn = document.createElement('button');
                btn.textContent = `${model.loaded ? 'LOADED' : 'OFF'} ${slot}`;
                btn.disabled = model.required;
                btn.onclick = () => toggleModel(slot, !model.loaded);
                wrap.appendChild(btn);
              });
            }
            async function refresh(){
              const res = await fetch('/api/analytics');
              const data = await res.json();
              renderToggles(data.features);
              renderModelToggles(data.models);
              document.getElementById('analytics').textContent = JSON.stringify(data, null, 2);
            }
            loadSource();
            setInterval(refresh, 1500); refresh();
          </script>
        </body>
        </html>
        """

    @app.route("/stream")
    @app.route("/video_feed")
    def stream():
        return Response(
            router.mjpeg_frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/api/start", methods=["POST"])
    def start():
        ok = router.start()
        status = "started" if ok else "failed"
        return jsonify({"success": ok, "status": status, "analytics": router.get_analytics()}), 200 if ok else 500

    @app.route("/api/stop", methods=["POST"])
    def stop():
        router.stop()
        return jsonify({"success": True, "status": "stopped"})

    @app.route("/api/analytics")
    def analytics():
        return jsonify(router.get_analytics())

    @app.route("/api/alerts", methods=["GET", "POST"])
    def alerts():
        if request.method == "POST":
            data = request.get_json(silent=True) or {}
            alert = alert_bus.publish(
                data.get("alert_type", "MANUAL"),
                int(data.get("tier", 4)),
                data.get("description", "Manual NOVA alert"),
                track_id=data.get("track_id"),
                payload=data.get("payload", {}),
            )
            return jsonify({"success": alert is not None, "alert": alert})
        limit = int(request.args.get("limit", 25))
        return jsonify({"alerts": alert_bus.recent(limit=limit)})

    @app.route("/api/controls", methods=["GET", "POST"])
    def controls():
        if request.method == "POST":
            data = request.get_json(silent=True) or {}
            return jsonify({"features": router.update_controls(data)})
        return jsonify({"features": router.get_controls()})

    @app.route("/api/source", methods=["GET", "POST"])
    def source():
        if request.method == "POST":
            data = request.get_json(silent=True) or {}
            try:
                ok = router.switch_source(data.get("mode", "test"), data.get("source"))
                status = router.get_source_status()
                return jsonify({"success": ok, **status}), 200 if ok else 500
            except Exception as exc:
                return jsonify({"success": False, "error": str(exc)}), 400
        return jsonify(router.get_source_status())

    @app.route("/api/models")
    def models():
        return jsonify(router.model_status())

    @app.route("/api/models", methods=["POST"])
    def update_model():
        data = request.get_json(silent=True) or {}
        slot = data.get("slot")
        enabled = bool(data.get("enabled"))
        try:
            ok = router.set_model_enabled(slot, enabled)
            return jsonify({"success": ok, "models": router.model_status()})
        except Exception as exc:
            return jsonify({"success": False, "error": str(exc), "models": router.model_status()}), 400

    @app.route("/api/whatsapp/test", methods=["POST"])
    def test_whatsapp():
        alert = alert_bus.publish(
            "WHATSAPP_TEST",
            2,
            "Manual WhatsApp test from SecureVista NOVA",
            camera_id="CAM-01",
            payload={"manual": True},
            cooldown_key=f"whatsapp_test:{time.time()}",
        )
        return jsonify({"success": alert is not None, "alert": alert})

    @app.route("/api/health")
    def health():
        return jsonify(
            {
                "service": "securevista-nova",
                "status": router.get_analytics().get("status"),
                "websocket": bool(socketio),
                "config_db": config["db"]["path"],
            }
        )

    if socketio is not None:
        @socketio.on("connect", namespace="/ws")
        def ws_connect():
            socketio.emit("hello", {"service": "securevista-nova"}, namespace="/ws")

    return app, socketio, config


def main():
    app, socketio, config = create_app()
    server = config.get("server", {})
    host = os.getenv("NOVA_HOST", server.get("host", "0.0.0.0"))
    port = int(os.getenv("NOVA_PORT", server.get("port", 7860)))
    debug = bool(server.get("debug", False))
    if socketio is not None:
        socketio.run(app, host=host, port=port, debug=debug, allow_unsafe_werkzeug=True)
    else:
        app.run(host=host, port=port, debug=debug, threaded=True)
