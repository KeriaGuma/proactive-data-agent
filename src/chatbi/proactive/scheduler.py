"""Lightweight background daemon scheduler for the always-on Proactive Data Agent."""
from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chatbi.proactive.sentinel import ProactiveSentinel


class ProactiveScheduler:
    """Runs ProactiveSentinel.scan_all() periodically in a background daemon thread."""

    def __init__(self, sentinel: ProactiveSentinel, *, interval_seconds: int = 300):
        self.sentinel = sentinel
        self.interval_seconds = max(5, int(interval_seconds))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False
        self._last_scan_at: float | None = None
        self._last_summary: dict[str, Any] | None = None
        self._last_error: str | None = None

    def start(self) -> None:
        if self._running:
            return
        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="chatbi-proactive-watchdog", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._running = False
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._last_summary = self.sentinel.scan_all(trigger="daemon_schedule", force=False)
                self._last_scan_at = time.time()
                self._last_error = None
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
            self._stop_event.wait(self.interval_seconds)

    def trigger_now(self, *, force: bool = False, monitor_ids: list[str] | None = None) -> dict[str, Any]:
        summary = self.sentinel.scan_all(trigger="manual_api", force=force, monitor_ids=monitor_ids)
        self._last_summary = summary
        self._last_scan_at = time.time()
        self._last_error = None
        return summary

    def status(self) -> dict[str, Any]:
        return {
            "daemon_running": self._running,
            "interval_seconds": self.interval_seconds,
            "last_scan_at": self._last_scan_at,
            "last_error": self._last_error,
            "last_summary": self._last_summary,
        }
