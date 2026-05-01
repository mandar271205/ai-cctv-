from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any

from core.local_db import LocalIncidentLogger


@dataclass(frozen=True)
class AlertEvent:
    camera_id: str
    incident_type: str
    tier: int
    frame: Any = None
    track_id: int | str | None = None
    confidence: float | None = None
    details: str | None = None


class AlertOrchestrator:
    """Thread-safe local alert queue with dedupe and SQLite routing."""

    def __init__(self, logger: LocalIncidentLogger, cooldown_seconds: int = 30):
        self.logger = logger
        self.cooldown_seconds = cooldown_seconds
        self.events: queue.Queue[AlertEvent] = queue.Queue()
        self.last_seen: dict[str, float] = {}
        self.running = False
        self.thread: threading.Thread | None = None

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)

    def submit(self, event: AlertEvent) -> None:
        self.events.put(event)

    def _should_log(self, event: AlertEvent) -> bool:
        key = f"{event.camera_id}:{event.incident_type}:{event.track_id}"
        now = time.time()
        previous = self.last_seen.get(key, 0.0)
        if now - previous < self.cooldown_seconds:
            return False
        self.last_seen[key] = now
        return True

    def _run(self) -> None:
        while self.running:
            try:
                event = self.events.get(timeout=0.5)
            except queue.Empty:
                continue

            if not self._should_log(event):
                continue

            self.logger.log_incident(
                camera_id=event.camera_id,
                incident_type=event.incident_type,
                tier=event.tier,
                frame=event.frame,
                track_id=event.track_id,
                confidence=event.confidence,
                details=event.details,
            )
