"""Event sinks: forward memory events to hardware or other systems (Arduino, ROS 2, …)."""

from .base import EventSink, build_sinks

__all__ = ["EventSink", "build_sinks"]
