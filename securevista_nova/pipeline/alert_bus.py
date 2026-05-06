"""
alert_bus.py — SecureVista Advanced Upgrade
Central alert pub/sub with:
  - Alert confidence fusion (multi-frame confirmation for Tier 2+)
  - Thermal + enhanced evidence snapshots for dark-zone alerts
  - Per-alert-type cooldowns
  - Broader evidence capture (tier <= 3 for dark alerts)
  - All existing SHA-256 hashing + SQLite logging preserved
"""

import hashlib
import time
from collections import deque, defaultdict
from datetime import datetime
from pathlib import Path

from securevista_nova.db import queries
from securevista_nova.pipeline.whatsapp_alerts import WhatsAppAlertSender


# Alert types that require multi-frame confirmation before publishing
# (Tier 1 alerts always publish immediately)
_CONFIRM_REQUIRED = {
    "SHADOW_HUMAN_MOVEMENT": 2,
    "DARK_ZONE_INTRUSION":   2,
    "HUMAN_IN_DARK":         2,
    "SUSPICIOUS_SILHOUETTE": 3,
    "LOW_LIGHT_THREAT":      2,
    "LOITERING":             2,
    "SHADOW_MOTION":         3,
    "CROWD":                 2,
}

# Dark-zone alert types that get thermal + enhanced evidence
_DARK_EVIDENCE_TYPES = {
    "HUMAN_IN_DARK",
    "DARK_ZONE_INTRUSION",
    "SHADOW_HUMAN_MOVEMENT",
    "LOW_LIGHT_THREAT",
    "HUMAN_HIDDEN_IN_SHADOW",
    "SUSPICIOUS_SILHOUETTE",
    "CROUCHING_IN_DARK",
    "DISTRESS_DARK",
}


class AlertBus:
    """Central alert pub/sub, evidence snapshotter, DB writer, and socket bridge."""

    def __init__(self, config, conn, blockchain_logger=None, socketio=None):
        self.config           = config
        self.conn             = conn
        self.blockchain_logger = blockchain_logger
        self.socketio         = socketio
        self.recent_alerts    = deque(maxlen=200)
        self.cooldowns        = {}
        self.cooldown_seconds = 10
        self.evidence_dir     = Path(
            config.get("evidence", {}).get("dir", "securevista_nova/evidence")
        )
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.chain_tiers = set(config.get("blockchain", {}).get("log_tiers", [1, 2]))
        self.whatsapp    = WhatsAppAlertSender(config)

        # Confidence fusion counters: alert_key -> consecutive frame count
        self._pending_counts: dict[str, int] = defaultdict(int)
        self._pending_payloads: dict[str, dict] = {}

        # Thermal visualizer (lazy import to avoid circular)
        self._thermal = None

    # ------------------------------------------------------------------
    def attach_socketio(self, socketio):
        self.socketio = socketio

    # ------------------------------------------------------------------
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
        """
        Publish an alert through the full pipeline:
        cooldown -> confidence fusion -> evidence -> blockchain -> WhatsApp -> DB.
        """
        key = cooldown_key or f"{alert_type}:{camera_id}:{track_id}"
        now = time.time()

        # Cooldown gate
        if now - self.cooldowns.get(key, 0) < self.cooldown_seconds:
            # Still tick up confirmation counter even during cooldown
            self._tick_confirmation(alert_type, key)
            return None
        self.cooldowns[key] = now

        # Confidence fusion — Tier 2+ needs confirmation frames
        required = _CONFIRM_REQUIRED.get(str(alert_type).upper(), 1)
        if int(tier) > 1 and required > 1:
            self._pending_counts[key] += 1
            self._pending_payloads[key] = payload or {}
            if self._pending_counts[key] < required:
                return None  # not yet confirmed
            # Confirmed — reset counter and publish
            self._pending_counts[key] = 0

        alert = {
            "timestamp":      datetime.now().isoformat(),
            "tier":           int(tier),
            "alert_type":     str(alert_type).upper(),
            "camera_id":      camera_id,
            "track_id":       track_id,
            "description":    description,
            "payload":        payload or {},
            "evidence_path":  None,
            "evidence_hash":  None,
            "thermal_path":   None,
            "enhanced_path":  None,
            "tx_hash":        None,
            "polygonscan_url": None,
        }

        # Evidence capture
        if int(tier) <= 3 and frame is not None:
            evidence = self._save_evidence(frame, alert)
            if evidence.get("error"):
                alert["payload"]["evidence_error"] = evidence["error"]
            else:
                alert.update(evidence)

            # Additional dark-zone snapshots
            if str(alert_type).upper() in _DARK_EVIDENCE_TYPES:
                dark_evidence = self._save_dark_evidence(frame, alert)
                alert["thermal_path"]  = dark_evidence.get("thermal_path")
                alert["enhanced_path"] = dark_evidence.get("enhanced_path")

        # Blockchain
        if int(tier) in self.chain_tiers and self.blockchain_logger is not None:
            chain_result = self.blockchain_logger.log_alert(alert)
            alert["tx_hash"]        = chain_result.get("tx_hash")
            alert["polygonscan_url"] = chain_result.get("polygonscan_url")
            alert["payload"]["blockchain_status"] = chain_result.get("status")
            if chain_result.get("offline_digest"):
                alert["payload"]["offline_digest"] = chain_result["offline_digest"]

        # WhatsApp
        whatsapp_queued = self.whatsapp.should_send(alert)
        alert["payload"]["whatsapp_queued"] = whatsapp_queued

        # DB
        alert_id      = queries.insert_alert(self.conn, alert)
        alert["id"]   = alert_id
        self.recent_alerts.appendleft(alert)

        # Socket.IO real-time push
        if self.socketio is not None:
            self.socketio.emit("alert", alert, namespace="/ws")

        # Send WhatsApp (async worker thread)
        if whatsapp_queued:
            self.whatsapp.send_async(alert, prechecked=True)

        return alert

    # ------------------------------------------------------------------
    def recent(self, limit=25):
        if self.recent_alerts:
            return list(self.recent_alerts)[:limit]
        return queries.list_alerts(self.conn, limit=limit)

    def get_whatsapp_status(self):
        return self.whatsapp.get_status()

    # ------------------------------------------------------------------
    def _tick_confirmation(self, alert_type, key):
        """Increment pending count even when cooldown blocks publish."""
        required = _CONFIRM_REQUIRED.get(str(alert_type).upper(), 1)
        if required > 1:
            self._pending_counts[key] = min(
                required, self._pending_counts.get(key, 0) + 1
            )

    # ------------------------------------------------------------------
    def _save_evidence(self, frame, alert):
        """Save standard evidence snapshot with SHA-256 hash."""
        try:
            import cv2
            day_dir = self.evidence_dir / alert["camera_id"]
            day_dir.mkdir(parents=True, exist_ok=True)
            stamp    = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{stamp}_{alert['alert_type'].lower()}.jpg"
            path     = day_dir / filename
            ok       = cv2.imwrite(str(path), frame)
            if not ok:
                return {}
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            return {"evidence_path": str(path), "evidence_hash": digest}
        except Exception as exc:
            return {"error": str(exc)}

    # ------------------------------------------------------------------
    def _save_dark_evidence(self, frame, alert):
        """Save thermal + enhanced snapshots for dark-zone alerts."""
        result = {}
        try:
            import cv2
            if self._thermal is None:
                from securevista_nova.nightwatch.thermal_visualizer import ThermalVisualizer
                self._thermal = ThermalVisualizer(self.config)

            day_dir = self.evidence_dir / alert["camera_id"]
            day_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

            # Thermal snapshot
            thermal_frame = self._thermal.get_thermal_snapshot(frame)
            thermal_path  = day_dir / f"{stamp}_{alert['alert_type'].lower()}_thermal.jpg"
            if cv2.imwrite(str(thermal_path), thermal_frame):
                result["thermal_path"] = str(thermal_path)

            # Enhanced snapshot
            enhanced_frame = self._thermal.get_enhanced_snapshot(frame)
            enhanced_path  = day_dir / f"{stamp}_{alert['alert_type'].lower()}_enhanced.jpg"
            if cv2.imwrite(str(enhanced_path), enhanced_frame):
                result["enhanced_path"] = str(enhanced_path)

        except Exception as exc:
            result["dark_evidence_error"] = str(exc)

        return result
