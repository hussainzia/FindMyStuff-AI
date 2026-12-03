import io

from findmystuff.integrations.base import build_sinks, publish_all
from findmystuff.integrations.serial_bridge import SerialBridge, format_event


class FakePort(io.BytesIO):
    def close(self):
        pass


def test_format_moved_event():
    ev = {"type": "moved", "object_name": "Keys", "from_zone": "Sofa", "to_zone": "Entrance shelf",
          "details": {"to_xy": [461.7, 355.2]}}
    assert format_event(ev) == "EVT,moved,Keys,Entrance shelf,462,355\n"


def test_format_missing_event_and_commas():
    ev = {"type": "missing", "object_name": "Keys, spare", "from_zone": "Desk", "to_zone": None,
          "details": {"vanish_xy": [10, 20]}}
    assert format_event(ev) == "EVT,missing,Keys  spare,Desk,10,20\n"


def test_bridge_writes_lines():
    port = FakePort()
    sinks = [SerialBridge(port)]
    publish_all(sinks, [{"type": "first_seen", "object_name": "Phone", "to_zone": "Desk", "details": {}}])
    assert port.getvalue() == b"EVT,first_seen,Phone,Desk,,\n"


def test_failing_sink_is_dropped():
    class Broken(SerialBridge):
        def publish(self, event):
            raise OSError("unplugged")

    sinks = [Broken(FakePort())]
    publish_all(sinks, [{"type": "moved"}])
    assert sinks == []


def test_disabled_by_default():
    assert build_sinks({"integrations": {"serial": {"enabled": False}}}) == []
