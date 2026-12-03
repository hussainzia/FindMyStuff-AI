"""Pluggable event sinks.

Every memory event (``first_seen``, ``moved``, ``missing``, ``reappeared``) is
passed to each configured sink. A sink must never block the vision loop for
long or raise; failures are logged and the sink is skipped.
"""

from __future__ import annotations

import logging

log = logging.getLogger("findmystuff.integrations")


class EventSink:
    name = "sink"

    def publish(self, event: dict) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


def build_sinks(cfg: dict) -> list[EventSink]:
    sinks: list[EventSink] = []
    icfg = cfg.get("integrations") or {}
    serial_cfg = icfg.get("serial") or {}
    if serial_cfg.get("enabled"):
        try:
            from .serial_bridge import SerialBridge

            sinks.append(SerialBridge.open(serial_cfg.get("port", "/dev/ttyACM0"), int(serial_cfg.get("baud", 115200))))
        except Exception as exc:  # hardware is optional; keep running without it
            log.error("serial bridge disabled: %s", exc)
    return sinks


def publish_all(sinks: list[EventSink], events: list[dict]) -> None:
    for ev in events:
        for s in list(sinks):
            try:
                s.publish(ev)
            except Exception as exc:
                log.error("sink %s failed (%s); disabling it", s.name, exc)
                sinks.remove(s)
