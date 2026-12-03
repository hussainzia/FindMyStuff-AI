"""ROS 2 bridge — SCAFFOLD, not yet tested on a ROS 2 system.

Publishes FindMyStuff memory events as JSON strings on ``/findmystuff/events``
and serves the latest object locations on ``/findmystuff/objects`` (1 Hz),
so a mobile manipulator can plan a pick-up of a remembered object.

Run inside a sourced ROS 2 workspace (Humble or newer), with the FindMyStuff
server running::

    python -m findmystuff.integrations.ros2_node --api http://127.0.0.1:8000

It polls the REST API instead of importing the engine, so it can run on a
different machine (e.g. the robot) than the camera host.
"""

from __future__ import annotations

import argparse
import json
import urllib.request


def _get(url: str):
    with urllib.request.urlopen(url, timeout=2) as r:  # noqa: S310 - local API
        return json.loads(r.read())


def main() -> None:  # pragma: no cover - requires ROS 2
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    args = ap.parse_args()

    class Bridge(Node):
        def __init__(self):
            super().__init__("findmystuff_bridge")
            self.events_pub = self.create_publisher(String, "/findmystuff/events", 10)
            self.objects_pub = self.create_publisher(String, "/findmystuff/objects", 10)
            self.last_event_id = 0
            self.create_timer(1.0, self.tick)

        def tick(self):
            try:
                for ev in reversed(_get(f"{args.api}/api/events?limit=50")):
                    if ev["id"] > self.last_event_id:
                        self.events_pub.publish(String(data=json.dumps(ev)))
                        self.last_event_id = ev["id"]
                self.objects_pub.publish(String(data=json.dumps(_get(f"{args.api}/api/objects"))))
            except Exception as exc:
                self.get_logger().warning(f"FindMyStuff API unreachable: {exc}")

    rclpy.init()
    node = Bridge()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
