"""Serial bridge to a microcontroller (e.g. Arduino Uno / Nano / UNO R4).

Each event becomes one line of ASCII text, easy to parse on an 8-bit MCU::

    EVT,<type>,<object>,<zone>,<x_cm>,<y_cm>\\n

e.g. ``EVT,moved,Keys,Entrance shelf,462,355``. Commas inside names are
replaced with spaces. See ``hardware/arduino/findmystuff_indicator`` for a
matching sketch that lights an LED per zone.

Requires ``pyserial`` (``pip install pyserial``). Any object with ``write`` /
``close`` can be passed instead of a real port, which is how it is tested.
"""

from __future__ import annotations

from .base import EventSink


def format_event(event: dict) -> str:
    def clean(v):
        return "" if v is None else str(v).replace(",", " ").replace("\n", " ")

    zone = event.get("to_zone") or event.get("from_zone")
    xy = (event.get("details") or {}).get("to_xy") or (event.get("details") or {}).get("vanish_xy") or ["", ""]
    x, y = (round(float(v)) if v != "" else "" for v in xy)
    return f"EVT,{clean(event.get('type'))},{clean(event.get('object_name'))},{clean(zone)},{x},{y}\n"


class SerialBridge(EventSink):
    name = "serial"

    def __init__(self, port_like):
        self.port = port_like

    @classmethod
    def open(cls, port: str, baud: int = 115200) -> SerialBridge:
        import serial  # pyserial

        return cls(serial.Serial(port, baud, timeout=0.1, write_timeout=0.2))

    def publish(self, event: dict) -> None:
        self.port.write(format_event(event).encode("ascii", "replace"))

    def close(self) -> None:
        self.port.close()
