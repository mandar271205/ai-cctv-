import hashlib
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from securevista_nova.db import queries
from securevista_nova.pipeline.whatsapp_alerts import WhatsAppAlertSender


class AlertBus:
    """Central alert pub/sub, evidence snapshotter, DB writer, and socket bridge."""

    def __init__(self, config, conn, blockchain_logger=None, socketio=None):
        self.config = config
        self.conn = conn
        self.blockchain_logger = blockchain_logger
        self.socketio = socketio
        self.recent_alerts = deque(maxlen=200)
        self.cooldowns = {}
        self.cooldown_seconds = 10
        self.evidence_dir = Path(config.get("evidence", {}).get("dir", "securevista_nova/evidence"))
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.chain_tiers = set(config.get("blockchain", {}).get("log_tiers", [1, 2]))
        self.whatsapp = WhatsAppAlertSender(config)

    def attach_socketio(self, socketio):
        self.socketio = socketio

    def publish(
        self,
        alert_type,
        tier,
        description,
        frame=None,
        track_id=None,
        camera_id="CAM-01",
        payload=None,
        cooldown_key=None,
    ):
        key = cooldown_key or f"{alert_type}:{camera_id}:{track_id}"
        now = time.time()
        if now - self.cooldowns.get(key, 0) < self.cooldown_seconds:
            return None
        self.cooldowns[key] = now

        alert = {
            "timestamp": datetime.now().isoformat(),
            "tier": int(tier),
            "alert_type": str(alert_type).upper(),
            "camera_id": camera_id,
            "track_id": track_id,
            "description": description,
            "payload": payload or {},
            "evidence_path": None,
            "evidence_hash": None,
            "tx_hash": None,
            "polygonscan_url": None,
        }

        if tier <= 3 and frame is not None:
            evidence = self._save_evidence(frame, alert)
            if evidence.get("error"):
                alert["payload"]["evidence_error"] = evidence["error"]
            else:
                alert.update(evidence)

        if tier in self.chain_tiers and self.blockchain_logger is not None:
            chain_result = self.blockchain_logger.log_alert(alert)
            alert["tx_hash"] = chain_result.get("tx_hash")
            alert["polygonscan_url"] = chain_result.get("polygonscan_url")
            alert["payload"]["blockchain_status"] = chain_result.get("status")
            if chain_result.get("offline_digest"):
                alert["payload"]["offline_digest"] = chain_result["offline_digest"]

        whatsapp_sent = self.whatsapp.should_send(alert)
        alert["payload"]["whatsapp_queued"] = whatsapp_sent

        alert_id = queries.insert_alert(self.conn, alert)
        alert["id"] = alert_id
        self.recent_alerts.appendleft(alert)

        if self.socketio is not None:
            self.socketio.emit("alert", alert, namespace="/ws")

        if whatsapp_sent:
            self.whatsapp.send_async(alert, prechecked=True)

        return alert

    def recent(self, limit=25):
        if self.recent_alerts:
            return list(self.recent_alerts)[:limit]
        return queries.list_alerts(self.conn, limit=limit)

    def _save_evidence(self, frame, alert):
        try:
            import cv2

            day_dir = self.evidence_dir / alert["camera_id"]
            day_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{stamp}_{alert['alert_type'].lower()}.jpg"
            path = day_dir / filename
            ok = cv2.imwrite(str(path), frame)
            if not ok:
                return {}
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            return {"evidence_path": str(path), "evidence_hash": digest}
        except Exception as exc:
            return {"error": str(exc)}
