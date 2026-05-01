from __future__ import annotations

import asyncio
import io
import os
import threading
import time
from datetime import datetime
from typing import Any

import cv2
from dotenv import load_dotenv
from telegram import Bot
from telegram.error import TelegramError


class ThreatAlertBot:
    def __init__(self, cooldown_secs: int = 30):
        load_dotenv()
        self.token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.cooldown_secs = cooldown_secs
        self.cooldowns: dict[str, float] = {}
        self.enabled = bool(
            self.token
            and self.chat_id
            and "your_telegram" not in self.token.lower()
            and "your_telegram" not in self.chat_id.lower()
        )
        self.bot = Bot(token=self.token) if self.enabled else None

        if not self.enabled:
            print("Telegram alerts disabled: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID missing.")

    def _should_alert(self, key: str) -> bool:
        now = time.time()
        previous = self.cooldowns.get(key, 0)
        if now - previous < self.cooldown_secs:
            return False
        self.cooldowns[key] = now
        return True

    @staticmethod
    def _crop(frame, bbox=None, padding: int = 40):
        if bbox is None:
            return frame.copy()

        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)
        return frame[y1:y2, x1:x2].copy()

    @staticmethod
    def _frame_to_bytes(frame):
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("Could not encode alert frame")
        image_bytes = io.BytesIO(buffer.tobytes())
        image_bytes.name = "securevista-alert.jpg"
        return image_bytes

    def send_alert(
        self,
        frame,
        track_id: int | str,
        threat_type: str,
        details: str,
        bbox=None,
        priority: str = "HIGH",
    ) -> None:
        if not self.enabled or self.bot is None:
            return

        key = f"{track_id}:{priority}:{threat_type}"
        if not self._should_alert(key):
            return

        crop = self._crop(frame, bbox)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        caption = (
            "SECUREVISTA ALERT\n"
            f"Priority: {priority}\n"
            f"Threat: {threat_type}\n"
            f"Person ID: {track_id}\n"
            f"Details: {details}\n"
            f"Time: {timestamp}"
        )

        def _send() -> None:
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(
                    self.bot.send_photo(
                        chat_id=self.chat_id,
                        photo=self._frame_to_bytes(crop),
                        caption=caption,
                    )
                )
                loop.close()
            except (TelegramError, ValueError) as exc:
                print(f"[Alert] Telegram error: {exc}")

        threading.Thread(target=_send, daemon=True).start()

    def send_threats(self, frame, threats: list[dict[str, Any]], people: dict[int, dict[str, Any]]) -> None:
        for threat in threats:
            priority = "CRITICAL" if threat["tier"] == 1 else "HIGH" if threat["tier"] == 2 else "MEDIUM"
            track_ids = threat.get("track_ids", [])
            track_id = track_ids[0] if track_ids else "scene"
            person = people.get(track_id, {})
            self.send_alert(
                frame=frame,
                track_id=track_id,
                threat_type=threat["type"],
                details=threat["label"],
                bbox=person.get("bbox"),
                priority=priority,
            )
