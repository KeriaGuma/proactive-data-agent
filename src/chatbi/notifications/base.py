"""Notifier protocol and multi-channel NotificationHub."""
from __future__ import annotations

import time
from typing import Any, Literal, Protocol

from chatbi.contracts import Strict, uid
from chatbi.ontology.model import AlertRecord


class DeliveryReceipt(Strict):
    id: str
    alert_id: str
    channel: str
    target: str
    mode: Literal["live", "dry_run", "in_app"]
    status: Literal["delivered", "dry_run_recorded", "failed", "skipped"]
    http_status: int | None = None
    error: str | None = None
    payload: dict[str, Any] = {}
    created: float


class Notifier(Protocol):
    channel_name: str

    def send(self, alert: AlertRecord, *, target: str = "") -> DeliveryReceipt:
        ...


class InAppNotifier:
    channel_name = "in_app"

    def send(self, alert: AlertRecord, *, target: str = "") -> DeliveryReceipt:
        return DeliveryReceipt(
            id=uid("dlv"),
            alert_id=alert.id,
            channel="in_app",
            target=target or alert.principal,
            mode="in_app",
            status="delivered",
            payload={"alert_id": alert.id, "title": alert.title, "severity": alert.severity},
            created=time.time(),
        )


class NotificationHub:
    """Dispatches proactive alerts across registered IM / in-app channels with outbox recording."""

    def __init__(self, notifiers: list[Notifier] | None = None):
        self._notifiers: dict[str, Notifier] = {"in_app": InAppNotifier()}
        for n in notifiers or []:
            self._notifiers[n.channel_name] = n

    def register(self, notifier: Notifier) -> None:
        self._notifiers[notifier.channel_name] = notifier

    def dispatch(
        self,
        alert: AlertRecord,
        channels: list[str],
        *,
        target: str = "",
    ) -> list[DeliveryReceipt]:
        receipts: list[DeliveryReceipt] = []
        for ch in channels:
            notifier = self._notifiers.get(ch)
            if notifier is None:
                receipts.append(
                    DeliveryReceipt(
                        id=uid("dlv"),
                        alert_id=alert.id,
                        channel=ch,
                        target=target,
                        mode="dry_run",
                        status="skipped",
                        error=f"Channel '{ch}' not registered",
                        created=time.time(),
                    )
                )
                continue
            receipts.append(notifier.send(alert, target=target))
        return receipts
