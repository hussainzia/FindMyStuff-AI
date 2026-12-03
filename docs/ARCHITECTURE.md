# Architecture

## Processing pipeline

```mermaid
flowchart LR
    subgraph Source
        CAM[USB webcam / video / RTSP<br/><code>vision/camera.py</code>]
        SIM[Simulated room<br/><code>detectors/simulation.py</code>]
    end
    CAM --> YOLO[YOLO11n detector<br/><code>detectors/yolo.py</code>]
    SIM --> SDET[Noisy ground-truth detector]
    YOLO --> FEAT
    SDET --> FEAT[Appearance features<br/><code>algorithms/reid.py</code>]
    FEAT --> TRK[Multi-object tracker<br/>Kalman + IoU + Hungarian<br/><code>core/tracker.py</code>]
    TRK --> MAP[Image → room cm<br/>homography, zones<br/><code>core/spatial.py</code>]
    MAP --> MEM[Spatial memory<br/>re-ID, debouncing, belief<br/><code>core/memory.py</code>]
    MEM --> DB[(SQLite<br/><code>storage/db.py</code>)]
    MEM --> SNAP[Snapshots<br/><code>vision/snapshots.py</code>]
    MEM --> SINK[Event sinks<br/>Arduino serial, ROS 2]
    DB --> Q[Queries and lost-object search<br/><code>core/query.py, answers.py, search.py</code>]
    Q --> API[FastAPI<br/><code>api/app.py</code>]
    SNAP --> API
    API --> UI[React dashboard<br/><code>frontend/</code>]
```

All stages run in one background thread owned by
[`Engine`](../findmystuff/engine.py). `Engine.step(now, dt)` is a pure
function of the clock, so tests and the demo-history generator drive it with
a virtual clock and get deterministic results.

## Simulated vs. real data

```mermaid
flowchart TB
    subgraph simulation.db
        S1[objects, sightings, events<br/>source = simulation]
    end
    subgraph camera.db
        C1[objects, sightings, events<br/>source = camera]
    end
    E{Engine mode} -->|simulation| simulation.db
    E -->|camera| camera.db
```

The two modes never share a database, and every row carries its `source`.
The dashboard shows an amber **Simulated data** badge and outlines the
video in amber, and frames and snapshots have `SIMULATED` burned in.

The simulator is not a shortcut around the vision stack. It renders real
pixels through a perspective camera, and the pipeline extracts appearance
features from those pixels, tracks boxes and calibrates from a rendered A4
sheet. Only the *detector* is replaced, by ground truth plus configurable
noise, missed detections and false positives. Ground-truth labels ride along
on detections (`truth_id`) for evaluation only and are never read by the
tracker or memory.

## Module map

| Path | Responsibility |
|---|---|
| `findmystuff/algorithms/` | IoU, Hungarian, Kalman, homography and A4 detection, appearance features. Pure NumPy/OpenCV with no app state. |
| `findmystuff/core/tracker.py` | SORT-style tracker with appearance-aware cost. Short-lived track IDs. |
| `findmystuff/core/spatial.py` | Zones, point-in-polygon, image→room mapping. |
| `findmystuff/core/memory.py` | Persistent identities, temporal debouncing, events, belief, snapshots. |
| `findmystuff/core/search.py` | Probabilistic ranking of where a missing object is. |
| `findmystuff/core/query.py`, `answers.py` | Offline natural-language parser and answer generation. |
| `findmystuff/storage/db.py` | SQLite schema and queries (WAL, thread-safe). |
| `findmystuff/detectors/` | Detector interface, YOLO / YOLO-World backends, simulator. |
| `findmystuff/vision/` | Camera capture thread, frame annotation, snapshots. |
| `findmystuff/integrations/` | Event sinks: Arduino serial bridge, ROS 2 node scaffold. |
| `findmystuff/engine.py` | Wires everything together; mode switching; calibration. |
| `findmystuff/api/app.py` | REST API, MJPEG stream, static dashboard. |
| `findmystuff/demo.py` | Replays `data/demo/scenario.yaml` on a virtual clock. |
| `frontend/` | React + Vite dashboard. |

## Data model

```mermaid
erDiagram
    objects ||--|| object_state : has
    objects ||--o{ sightings : "seen at"
    objects ||--o{ events : "moved / missing"
    objects {
        int id
        text name
        text class_name
        blob prototype "appearance vector"
    }
    object_state {
        real x
        real y
        text zone
        real confidence
        real last_seen
        text status "present | missing | unknown"
        text snapshot_path
    }
    sightings {
        real ts
        real x
        real y
        text zone
        real confidence
        text source
    }
    events {
        real ts
        text type
        text from_zone
        text to_zone
        real distance_cm
        text source
    }
    zones {
        text name
        text polygon
        text kind "surface | storage"
    }
```

Sightings are sampled at most every `sighting_interval_s` (2 s) per object, so a
day of continuous tracking stays in the low thousands of rows per object.

## API

Interactive OpenAPI docs are served at `/docs` when the server runs. The main endpoints:

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | mode, FPS, per-stage latency, calibration, counts |
| GET | `/api/stream.mjpg` | annotated live video (MJPEG) |
| GET | `/api/query?q=` | natural-language question |
| GET/POST/PATCH/DELETE | `/api/objects…` | object registry |
| POST | `/api/objects/register-track` | register the object behind a live track |
| GET | `/api/objects/{id}/history` | sightings and events |
| GET | `/api/objects/{id}/search` | ranked places to look |
| GET | `/api/objects/{id}/snapshot` | last location snapshot (JPEG) |
| GET/PUT | `/api/zones` | room zones |
| POST | `/api/calibration/auto`, `/manual` | A4 calibration |
| POST | `/api/sim/move`, `/hide`, `/shuffle`, `/reset` | simulation controls |
| POST | `/api/mode` | switch simulation / camera |

## Threading

* **Camera thread:** grabs frames and keeps only the newest.
* **Engine thread:** runs the pipeline at `target_fps`, holding the engine lock per step.
* **API (uvicorn):** reads the database (WAL allows concurrent readers). Simulation
  controls take the simulator's own lock. The MJPEG endpoint waits on a
  condition variable signalled after each frame.
