"""
whatsapp_alerts.py — SecureVista Advanced Upgrade
Robust WhatsApp alert sender with:
  - Retry queue (up to 3 attempts, exponential backoff)
  - Offline queue (persists across network outages)
  - Per-type cooldown (not just per track)
  - send_all_alerts flag (all tiers, not just 1-2)
  - Improved message format matching spec
  - Provider abstraction (pywhatkit default, Twilio future-ready)
"""

import threading
import time
import queue
from datetime import datetime
from collections import defaultdict


class WhatsAppAlertSender:
    """
    Async WhatsApp alert sender with retry queue and offline buffering.

    Pipeline:
      Detection -> AlertBus.publish() -> WhatsAppAlertSender.send_async()
      
                -> _worker thread -> _send() with retry logic
    """

    def __init__(self, config):
        wa_cfg = config.get("alerts", {}).get("whatsapp", {})
        nw_wa  = config.get("whatsapp_alerts", {})  # new top-level block

        self.config           = config
        self.enabled          = bool(wa_cfg.get("enabled", False))
        self.phone_number     = wa_cfg.get("phone_number", "")
        self.cooldown_seconds = int(
            nw_wa.get("cooldown_seconds", wa_cfg.get("cooldown_seconds", 120))
        )
        self.tiers            = set(int(t) for t in wa_cfg.get("tiers", [1, 2]))
        self.send_all_alerts  = bool(nw_wa.get("send_all_alerts", False))
        self.send_images      = bool(nw_wa.get("send_images", False))
        self.retry_attempts   = int(nw_wa.get("retry_attempts", 3))
        self.queue_failed     = bool(nw_wa.get("queue_failed_alerts", True))
        self.provider         = str(nw_wa.get("provider", "pywhatkit")).lower()

        # Cooldown tracking: per alert_type (global) and per alert_type:track_id
        self._last_sent: dict[str, float] = {}

        # Alert send queue (thread-safe)
        self._send_queue: "queue.Queue[dict]" = queue.Queue(maxsize=200)

        # Worker thread
        self._worker_thread = threading.Thread(
            target=self._worker_loop, daemon=True, name="WA-AlertWorker"
        )
        self._worker_thread.start()

        # Stats
        self.stats = {
            "sent":    0,
            "failed":  0,
            "queued":  0,
            "dropped": 0,
        }

    # ------------------------------------------------------------------
    def should_send(self, alert):
        if not self.enabled:
            return False
        if not self.config.get("features", {}).get("whatsapp_alerts", True):
            return False
        if not self.phone_number:
            return False

        tier = int(alert.get("tier", 4))
        if not self.send_all_alerts and tier not in self.tiers:
            return False

        # Per-type global cooldown
        type_key  = str(alert.get("alert_type", ""))
        track_key = f"{type_key}:{alert.get('track_id', 'global')}"

        now = time.time()
        if now - self._last_sent.get(type_key, 0) < self.cooldown_seconds:
            return False
        if now - self._last_sent.get(track_key, 0) < self.cooldown_seconds:
            return False

        self._last_sent[type_key]  = now
        self._last_sent[track_key] = now
        return True

    # ------------------------------------------------------------------
    def send_async(self, alert, prechecked=False):
        """Queue alert for async send. Returns True if queued."""
        if not prechecked and not self.should_send(alert):
            return False
        try:
            self._send_queue.put_nowait({"alert": alert, "attempts": 0})
            self.stats["queued"] += 1
            return True
        except queue.Full:
            self.stats["dropped"] += 1
            print(f"NOVA WhatsApp: queue full, dropped alert {alert.get('alert_type')}")
            return False

    # ------------------------------------------------------------------
    def _worker_loop(self):
        """Background worker — processes the send queue with retry logic."""
        while True:
            try:
                item = self._send_queue.get(timeout=5)
                alert    = item["alert"]
                attempts = item["attempts"]

                success = self._send(alert)
                if success:
                    self.stats["sent"] += 1
                else:
                    if attempts < self.retry_attempts and self.queue_failed:
                        backoff = min(60, 2 ** attempts * 5)  # 5s, 10s, 20s
                        time.sleep(backoff)
                        item["attempts"] = attempts + 1
                        try:
                            self._send_queue.put_nowait(item)
                        except queue.Full:
                            self.stats["dropped"] += 1
                    else:
                        self.stats["failed"] += 1
                        print(f"NOVA WhatsApp: permanently failed after {attempts+1} attempts: "
                              f"{alert.get('alert_type')}")
            except queue.Empty:
                continue
            except Exception as exc:
                print(f"NOVA WhatsApp worker error: {exc}")

    # ------------------------------------------------------------------
    def _send(self, alert):
        """Send a single alert. Returns True on success."""
        if self.provider == "twilio":
            return self._send_twilio(alert)
        return self._send_pywhatkit(alert)

    # ------------------------------------------------------------------
    def _send_pywhatkit(self, alert):
        try:
            import pywhatkit as pwk
            message = self._format_message(alert)
            try:
                pwk.sendwhatmsg_instantly(
                    phone_no=self.phone_number,
                    message=message,
                    wait_time=15,
                    tab_close=True,
                    close_time=3,
                )
            except AttributeError:
                now    = datetime.now()
                minute = now.minute + 2
                hour   = now.hour
                if minute >= 60:
                    hour   = (hour + 1) % 24
                    minute -= 60
                pwk.sendwhatmsg(
                    self.phone_number, message, hour, minute,
                    wait_time=15, tab_close=True
                )
            print(f"NOVA WhatsApp sent: {alert.get('alert_type')} -> {self.phone_number}")
            return True
        except Exception as exc:
            print(f"NOVA WhatsApp pywhatkit failed: {exc}")
            return False

    # ------------------------------------------------------------------
    def _send_twilio(self, alert):
        """Twilio WhatsApp sender (requires TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN env vars)."""
        try:
            import os
            from twilio.rest import Client

            account_sid = os.getenv("TWILIO_ACCOUNT_SID", "")
            auth_token  = os.getenv("TWILIO_AUTH_TOKEN", "")
            from_number = os.getenv("TWILIO_WHATSAPP_FROM", "whatsapp:+14155238886")

            if not account_sid or not auth_token:
                print("NOVA WhatsApp Twilio: missing credentials (TWILIO_ACCOUNT_SID/TWILIO_AUTH_TOKEN)")
                return False

            client = Client(account_sid, auth_token)
            client.messages.create(
                body=self._format_message(alert),
                from_=from_number,
                to=f"whatsapp:{self.phone_number}",
            )
            print(f"NOVA WhatsApp Twilio sent: {alert.get('alert_type')} -> {self.phone_number}")
            return True
        except Exception as exc:
            print(f"NOVA WhatsApp Twilio failed: {exc}")
            return False

    # ------------------------------------------------------------------
    def _format_message(self, alert):
        """Format alert as spec-compliant WhatsApp message."""
        alert_type  = str(alert.get("alert_type", "ALERT")).replace("_", " ").upper()
        camera_id   = alert.get("camera_id", "CAM-01")
        track_id    = alert.get("track_id")
        tier        = alert.get("tier", "?")
        description = alert.get("description") or "Security alert triggered"
        timestamp   = alert.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        evidence    = alert.get("evidence_path") or "not captured"

        # Extract confidence if available
        payload  = alert.get("payload") or {}
        conf_val = payload.get("confidence")
        conf_str = f"{conf_val:.0%}" if isinstance(conf_val, float) else "N/A"

        person_line = f"\nPerson ID: {track_id}" if track_id is not None else ""

        return (
            f"*[SecureVista ALERT]*\n\n"
            f"Type: {alert_type}\n"
            f"Camera: {camera_id}{person_line}\n"
            f"Time: {timestamp}\n"
            f"Tier: {tier}\n"
            f"Confidence: {conf_str}\n\n"
            f"{description}\n\n"
            f"Evidence: {evidence}"
        )

    # ------------------------------------------------------------------
    def get_status(self):
        return {
            "enabled":       self.enabled,
            "phone_number":  self.phone_number,
            "provider":      self.provider,
            "send_all":      self.send_all_alerts,
            "cooldown_s":    self.cooldown_seconds,
            "queue_size":    self._send_queue.qsize(),
            "retry_max":     self.retry_attempts,
            "stats":         dict(self.stats),
        }
