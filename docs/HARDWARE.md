# Hardware guide

## What has been tested

| Setup | Status |
|---|---|
| Linux x86-64, simulation mode | Tested (CI and development) |
| Linux x86-64, YOLO11n on CPU with a video file as the camera | Tested: detection, tracking, register-from-track and memory work end to end. ~250 ms per YOLO inference on a 2-vCPU cloud VM. |
| Windows 10/11 | Expected to work (pure Python + OpenCV); not yet tested |
| USB webcam | Uses `cv2.VideoCapture`, the same as the video-file path; not tested on physical hardware yet |
| Raspberry Pi | Not yet tested; see notes below |
| Arduino serial bridge | Python side unit-tested; example sketch not yet flashed to a board |
| ROS 2 bridge | Scaffold only; not yet run on a ROS 2 system |

Contributions with measurements on real hardware are very welcome.

## Camera placement

* **Best:** ceiling-mounted, pointing straight down (or nearly), covering the
  surfaces where things get left. Use `spatial.anchor: center`.
* **Angled (e.g. top of a bookshelf):** works with calibration. Use
  `spatial.anchor: bottom_center` so the point where the object touches the
  surface is mapped.
* Objects must be large enough to detect: at 1280×720, keys need to be at least
  ~25 px across. A wide-angle camera over a large room will miss small things.

## Calibration with an A4 sheet

1. Lay a white A4 sheet flat on the main surface, fully in view.
2. Measure where its top-left corner is in your floor plan (cm from the room's
   top-left corner) and whether you rotated it.
3. Call `POST /api/calibration/auto` with
   `{"origin_cm": [x, y], "rotation_deg": 0}`, or pick the four corners yourself
   and call `/api/calibration/manual` with `{"corners": [[x,y]×4], ...}`.
4. Check `reprojection_error_cm` in the response. With four exact corners it is
   ~0, so the real test is whether objects land in the right zones.

Larger sheets (A3) or a sheet near the middle of the view give better accuracy
across the room.

## Raspberry Pi

The code is pure Python plus OpenCV and has no GPU requirement.

* Pi 5 (8 GB) is the realistic target for YOLO11n on CPU. Expect a low single-digit
  frame rate at 640 px. That is enough for object memory, since things on a desk
  don't move at 30 fps. Set `camera.fps: 2`.
* Export to NCNN or ONNX for speed:
  `yolo export model=yolo11n.pt format=ncnn`, then set `detector.model` to the
  exported folder.
* A Coral, Hailo or similar accelerator is the next step (see the roadmap).
* Install with `pip install -r requirements.txt -r requirements-yolo.txt` on
  64-bit Raspberry Pi OS.

## Arduino

`findmystuff/integrations/serial_bridge.py` sends one line per memory event:

```
EVT,<type>,<object>,<zone>,<x_cm>,<y_cm>
EVT,moved,Keys,Entrance shelf,462,355
```

`hardware/arduino/findmystuff_indicator/` lights one LED per zone for a
watched object and blinks all LEDs when it goes missing.

Enable it in your config:

```yaml
integrations:
  serial:
    enabled: true
    port: /dev/ttyACM0   # COM3 on Windows
    baud: 115200
```

and `pip install pyserial`.

### Towards a retrieval arm

The memory already provides what a manipulator needs to plan a pick-up:
remembered room coordinates (cm) and a recent snapshot. A practical path:

1. Calibrate the camera to the arm's workspace plane with the A4 method, using the
   arm's base as the room origin.
2. Read `/api/objects/{id}` for `x, y`; convert to the arm's joint angles with
   inverse kinematics on the host.
3. Stream joint targets to the Arduino over the same serial link.

This is on the roadmap and not implemented.

## ROS 2

`python -m findmystuff.integrations.ros2_node --api http://<host>:8000`
publishes `std_msgs/String` JSON on `/findmystuff/events` and
`/findmystuff/objects`. It polls the REST API, so it can run on the robot
while the camera runs elsewhere. Status: scaffold, untested.
