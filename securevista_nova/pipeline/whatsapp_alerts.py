import threading
import time
from datetime import datetime


class WhatsAppAlertSender:
    """Async pywhatkit WhatsApp alert sender with cooldown protection."""

    def __init__(self, config):
        whatsapp_cfg = config.get("alerts", {}).get("whatsapp", {})
        self.config = config
        self.enabled = bool(whatsapp_cfg.get("enabled", False))
        self.phone_number = whatsapp_cfg.get("phone_number", "")
        self.cooldown_seconds = int(whatsapp_cfg.get("cooldown_seconds", 120))
        self.tiers = set(int(tier) for tier in whatsapp_cfg.get("tiers", [1, 2]))
        self.last_sent = {}

    def should_send(self, alert):
        if not self.enabled:
            return False
        if not self.config.get("features", {}).get("whatsapp_alerts", True):
            return False
        if not self.phone_number:
            return False
        if int(alert.get("tier", 4)) not in self.tiers:
            return False
        key = f"{alert.get('alert_type')}:{alert.get('track_id', 'global')}"
        now = time.time()
        if now - self.last_sent.get(key, 0) < self.cooldown_seconds:
            return False
        self.last_sent[key] = now
        return True

    def send_async(self, alert, prechecked=False):
        if not prechecked and not self.should_send(alert):
            return False
        thread = threading.Thread(target=self._send, args=(alert,), daemon=True)
        thread.start()
        return True

    def _send(self, alert):
        try:
            import pywhatkit as pwk

            message = self._message(alert)
            try:
                pwk.sendwhatmsg_instantly(
                    phone_no=self.phone_number,
                    message=message,
                    wait_time=15,
                    tab_close=True,
                    close_time=3,
                )
            except AttributeError:
                now = datetime.now()
                minute = now.minute + 2
                hour = now.hour
                if minute >= 60:
                    hour = (hour + 1) % 24
                    minute -= 60
                pwk.sendwhatmsg(self.phone_number, message, hour, minute, wait_time=15, tab_close=True)
            print(f"NOVA WhatsApp alert scheduled: {alert.get('alert_type')} -> {self.phone_number}")
        except Exception as exc:
            print(f"NOVA WhatsApp alert failed: {exc}")

    def _message(self, alert):
        tier = alert.get("tier")
        alert_type = str(alert.get("alert_type", "ALERT")).replace("_", " ").title()
        description = alert.get("description") or "Security alert triggered"
        camera_id = alert.get("camera_id", "CAM-01")
        track_id = alert.get("track_id")
        evidence = alert.get("evidence_path") or "not captured"
        timestamp = alert.get("timestamp") or datetime.now().isoformat()
        track_text = f"\nPerson ID: {track_id}" if track_id is not None else ""
        return (
            "*SecureVista NOVA Alert*\n"
            f"Tier: {tier}\n"
            f"Type: {alert_type}\n"
            f"Camera: {camera_id}"
            f"{track_text}\n"
            f"Time: {timestamp}\n"
            f"Details: {description}\n"
            f"Evidence: {evidence}"
        )
