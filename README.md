# FindMyStuff

**Giving machines a memory of the physical world.**

FindMyStuff watches a room through a camera and remembers where your things
are. Ask *"Where are my keys?"* and it answers with the last place it saw them,
when, how confident it is, and a snapshot. If they've vanished, it tells you
where to look first.

It runs entirely on your own machine: no cloud, no accounts, and no images leave
the computer.

![FindMyStuff dashboard in simulation mode](docs/images/dashboard.png)

<sub>The dashboard in simulation mode after a synthetic day of history. The wallet went into
the drawer, so it's marked missing and the room plan shades the likeliest places to look.
Dashed outlines are the objects' true positions; drag them to rearrange the room.
[Dark mode screenshot](docs/images/dashboard-dark.png).</sub>

---

## Why this isn't just another YOLO demo

A detector tells you *a phone is in this frame*. FindMyStuff turns a stream of
those detections into **memory**:

| Problem | How it's solved |
|---|---|
| Detections flicker frame to frame | Kalman-filtered multi-object tracking with Hungarian assignment |
| "A phone" vs. "*my* phone" | Appearance re-identification binds tracks to registered objects |
| Pixels aren't places | Homography calibration from an A4 sheet maps the image to room centimetres and named zones |
| One bad frame shouldn't move your keys | Temporal debouncing with median filtering before anything is committed |
| Old memories go stale | Belief that decays with a half-life, and drops when the camera stops seeing the object |
| "It's not where I left it" | Probabilistic search over zones from habits, movement history and where it vanished |

Every algorithm is implemented from first principles and explained in
**[docs/MATH.md](docs/MATH.md)**.

## Features

- **Real-time detection** with Ultralytics YOLO11n, or open-vocabulary YOLO-World for things COCO doesn't know
- **Multi-object tracking** with persistent identities across occlusions and track breaks
- **Custom object registration:** click an unregistered detection in the live view and name it
- **Room zones** ("Study table", "Drawer") as editable polygons; storage zones are treated as hidden from the camera
- **A4-sheet calibration** with automatic sheet detection and sub-pixel corners
- **SQLite memory** of locations, timestamps, sightings and an event timeline
- **Snapshots** of each object's last known location
- **Offline natural-language questions:** "Where are my keys?", "What's on the desk?", "What moved in the last hour?", "What's missing?"
- **Displacement detection:** `moved` events with distance and from/to zones
- **Lost-object search** that ranks zones and explains why
- **Dashboard** with live feed, interactive 2D room plan, timeline, confidence and per-stage latency, in dark and light modes
- **Full simulation mode:** a rendered room you can rearrange by dragging objects, with no camera or hardware
- **Hardware hooks:** Arduino serial bridge with an example sketch, and a ROS 2 node scaffold

## Quick start

### With Docker (simulation mode)

```bash
git clone https://github.com/hussainzia/FindMyStuff-AI.git
cd FindMyStuff-AI
docker compose up --build
```

Open <http://localhost:8000>.

### From source

Requires Python 3.10+ and Node 20+.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd frontend && npm install && npm run build && cd ..

# Optional: generate a synthetic day of history so the timeline and search have data (~1–2 min)
python -m findmystuff.cli seed-demo --hours 24

python -m findmystuff.cli serve
```

Open <http://127.0.0.1:8000>. Things to try in simulation mode:

1. Drag an object's dashed outline on the room plan to somewhere else and watch the
   remembered marker follow once the move has settled.
2. Use **Put it on → Drawer**. The camera can't see inside the drawer, so after a
   few seconds the object is marked missing and the search ranks the drawer.
3. Ask "What moved in the last hour?" or "Where has my phone been today?".

### Camera mode

```bash
pip install -r requirements-yolo.txt        # Ultralytics + PyTorch (~1 GB)
python -m findmystuff.cli serve --mode camera --source 0        # webcam index, video file or RTSP URL
```

Then:

1. **Calibrate** with an A4 sheet (see [docs/HARDWARE.md](docs/HARDWARE.md#calibration-with-an-a4-sheet)).
2. **Draw your zones**: edit `room.zones` in a copy of `config/default.yaml`, or `PUT /api/zones`.
3. **Register objects:** detections appear under the live view as "Seen but not registered"; name them.

> **Know the detector's limits.** YOLO11n is trained on COCO, which covers
> phones, remotes, cups, books, bags, laptops and similar, but **not keys,
> wallets or glasses**. For those, either fine-tune on ~100 photos of your own
> things with [`scripts/train_custom.py`](scripts/train_custom.py), or set
> `detector.backend: yolo-world` with text prompts (heavier, less accurate).

Configuration lives in [`config/default.yaml`](config/default.yaml). Override it
with `--config my.yaml`, or with environment variables such as
`FMS_MODE=camera` and `FMS_CAMERA__SOURCE=1`.

## How it works

```mermaid
flowchart LR
    A[Camera or simulated room] --> B[YOLO11n]
    B --> C[Appearance features]
    C --> D[Tracker<br/>Kalman + IoU + Hungarian]
    D --> E[Homography<br/>pixels to room cm and zone]
    E --> F[Spatial memory<br/>re-ID, debounce, belief]
    F --> G[(SQLite)]
    G --> H[Queries and search]
    H --> I[FastAPI]
    I --> J[React dashboard]
    F --> K[Arduino / ROS 2]
```

More diagrams and the data model are in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Measured results

All numbers below come from scripts in this repository, run on a 2-vCPU cloud VM.
**They are simulation results.** They show that the pipeline is wired correctly and
robust to the simulator's noise model. They are *not* a claim about accuracy with a
real camera, real lighting or a real detector, which has not been benchmarked yet.

`python scripts/evaluate_simulation.py --minutes 20 --seed N` runs 20 simulated
minutes with a random object move roughly every 20 s (about 60 moves), then
compares memory with ground truth:

| Metric | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| Identity accuracy (tracks bound to the right object) | 100 % | 100 % | 100 % |
| Confirmed tracks left unbound | 0.00 % | 0.00 % | 0.00 % |
| Location error, median | 2.5 cm | 4.0 cm | 3.7 cm |
| Location error, 90th percentile | 6.9 cm | 7.6 cm | 6.3 cm |
| Zone accuracy | 99.99 % | 100 % | 99.99 % |
| A4 auto-calibration error vs. true camera | 3.3 cm | 3.2 cm | 2.8 cm |

With `--profile hard` (25 % missed detections, 5 px box jitter, false positives,
lower confidences; 20 simulated minutes, seed 1), identity accuracy stayed at 100 %,
with a median location error of 2.8 cm (90th percentile 6.2 cm).

Replaying the 24-hour demo scenario (`seed-demo`, 45 scripted moves) through the
full pipeline gave **0 wrong identity bindings in about 48,000 track-frames**.

The simulated objects have distinct colours, which makes re-identification
easier than in a real home. Two same-class objects (Keys and Spare keys)
are included to keep it honest. Earlier versions *did* confuse them, twice.
The evaluator and the 24-hour replay caught both bugs, and the fixes (a bounded
location prior, rotation-invariant foreground features, two-stage matching) are
described in [docs/MATH.md §6](docs/MATH.md#6-re-identification-by-appearance).

**Speed.** `python -m findmystuff.cli benchmark` reports per-stage latency.
Simulation-mode processing (render, features, tracking, memory, annotation)
takes about 11 ms per frame on this VM (300 frames in 3.3 s). With a real camera, YOLO11n inference dominates
at ~250 ms per 640 px frame on CPU (measured on a looping video file), so
expect ~3–4 FPS on a similar CPU. That is adequate for objects that sit still
most of the time, and a GPU or an exported NCNN/ONNX model improves it.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q          # 145 tests, ~45 s
ruff check .
```

The tests cover each algorithm (the Hungarian solver against SciPy and brute
force, homography against OpenCV, A4 detection on synthetic images), the
tracker, memory debouncing and events, query parsing, search, the database,
every API endpoint, and end-to-end runs of the full pipeline in simulation.
GitHub Actions runs lint, tests, a short accuracy check, a 30-second load test,
a backup, the dashboard build and a Docker build with a smoke test.

## Running it safely

### Sign-in (API key)
The dashboard shows your camera and where your things are, so protect it before anyone else can reach it.
With the default host (`127.0.0.1`) only your own computer can connect, and no key is needed.
To use it from your phone or another machine:

```bash
export FMS_SERVER__API_KEY=$(python -m findmystuff.cli new-key)
findmystuff serve --host 0.0.0.0
```

Open the dashboard and enter the key once. It sets an HttpOnly cookie that holds a hash of the key, not the key itself.
Scripts send `X-API-Key: <key>` or `Authorization: Bearer <key>`. `/api/health` stays open for health checks.
The server logs a warning if it listens beyond `127.0.0.1` without a key.
With Docker, set `FMS_API_KEY` before `docker compose up`. The compose file binds to `127.0.0.1` by default.
For use outside your home network, put it behind HTTPS (for example Caddy or a Cloudflare Tunnel) and set `FMS_SERVER__SECURE_COOKIE=true`.

### Monitoring
`GET /api/metrics` returns Prometheus metrics: requests and latency per route, rejected sign-ins, pipeline FPS and per-frame
latency, whether the pipeline is running or has an error, and row counts. Example alerts:

| Alert | Expression |
|---|---|
| Pipeline stopped | `fms_pipeline_running == 0 or fms_pipeline_error == 1` |
| Running slow | `fms_pipeline_fps < 0.5 * fms_pipeline_target_fps` for 5 min |
| Someone guessing the key | `increase(fms_auth_failures_total[10m]) > 20` |

### Backups and recovery

```bash
findmystuff backup --keep 7                 # safe while running → backups/findmystuff-<time>.tar.gz
findmystuff restore backups/findmystuff-20261206-101500.tar.gz --yes   # stop the server first
```

Backups use SQLite's online backup API, so the copy is consistent even while the pipeline writes.
Restore checks the archive first: it rejects paths that escape the data folder and runs an integrity check on every database.
It then moves the current data to `data/runtime.before-restore-<time>` instead of deleting it, so you can undo it.
For a daily backup, add `findmystuff backup --keep 7` to cron and copy the `backups/` folder to another disk.

### Load testing

```bash
findmystuff serve                                     # terminal 1
python scripts/loadtest.py --users 20 --seconds 30    # terminal 2
```

Simulated users poll status, list objects, ask questions and read history the way the dashboard does, while the vision
pipeline keeps running. The test fails if more than 1% of requests error or p95 latency exceeds 300 ms. Measured on a small
cloud machine in simulation mode with 20 users: about 616 requests/s, p50 25 ms, p95 79 ms, no errors.

## Repository layout

```
findmystuff/
  algorithms/     iou, hungarian, kalman, homography (+A4 detection), reid
  core/           tracker, spatial, memory, search, query, answers
  detectors/      YOLO / YOLO-World, simulated room and camera
  vision/         camera capture, rendering, snapshots
  storage/        SQLite
  integrations/   Arduino serial bridge, ROS 2 scaffold
  api/            FastAPI app
  engine.py       the pipeline
  demo.py         synthetic history generator
frontend/         React + Vite dashboard
hardware/arduino/ example indicator sketch
config/           default.yaml
data/demo/        scenario for the synthetic history
scripts/          evaluate_simulation.py, train_custom.py
docs/             MATH.md, ARCHITECTURE.md, HARDWARE.md
tests/
```

## Privacy

* Everything is processed and stored locally (`data/runtime/`, ignored by git).
* No network calls at runtime, except Ultralytics downloading model weights the first time.
* The dashboard's font is bundled, so nothing is fetched from font CDNs.
* Snapshots are small crops around objects, keeping only the newest few per object.
* **Clear memory** in the dashboard (or `POST /api/memory/reset`) wipes locations, events, sightings and snapshots.
* Backups contain your history and snapshots: keep them somewhere private (`backups/` is ignored by git).
* Be considerate about pointing cameras at shared spaces, and tell the people who live there.

## Known limitations

* **Single camera, single plane.** The homography is exact for one surface. Objects
  on surfaces at a different height are placed approximately (see [MATH.md §4](docs/MATH.md#4-homography-and-a4-calibration)).
* **Stock COCO classes only** unless you fine-tune or use YOLO-World.
* **Appearance features are classical** (colour histograms and gradients). Two
  identical-looking objects of the same class cannot be told apart, except by location.
* **Occlusion by hands.** A carried object may briefly bind to the wrong track if a
  similar object is nearby.
* **Real-world accuracy has not been measured yet.** Only simulation numbers are reported above.
* Windows, USB webcams, the Raspberry Pi, the Arduino sketch and the ROS 2 bridge
  are designed for but **not yet tested on real hardware**; see [docs/HARDWARE.md](docs/HARDWARE.md).

## Roadmap

- [ ] Real-world benchmark: a labelled video dataset of a real room, with published metrics
- [ ] Multi-camera fusion with one shared room frame
- [ ] Per-surface homographies (floor, desk and shelf at different heights)
- [ ] Learned re-ID embeddings (e.g. OSNet) as an optional upgrade over colour histograms
- [ ] Zone editor in the dashboard (drag polygon corners)
- [ ] Click-to-calibrate in the dashboard (pick the A4 corners on the live frame)
- [ ] Edge deployment: NCNN/ONNX export profiles for Raspberry Pi 5, Coral and Hailo
- [ ] Hand-object interaction cues ("picked up by a person" events)
- [ ] Voice queries via offline speech recognition (e.g. Vosk or whisper.cpp)
- [ ] Arduino robotic arm that fetches a remembered object, using inverse kinematics from room coordinates
- [ ] ROS 2 package with proper message types and a TF frame for the room

## Contributing

Issues and pull requests are welcome, especially measurements on real hardware.
Run `pytest` and `ruff check .` before opening a PR.

## License

[MIT](LICENSE)
