"""Fine-tune YOLO11n on your own belongings (keys, wallet, glasses …).

Stock YOLO11n is trained on COCO, which has no "keys", "wallet" or "glasses"
classes. To detect them reliably, collect your own photos and fine-tune.

1. Take ~50–150 photos per object, in the room where the camera will be,
   from the camera's viewpoint, under different lighting and positions.
2. Label them in YOLO format (e.g. with Label Studio, CVAT or Roboflow) into::

       datasets/mystuff/
         images/train/*.jpg   labels/train/*.txt
         images/val/*.jpg     labels/val/*.txt

3. Run::

       python scripts/train_custom.py --data datasets/mystuff --classes keys wallet glasses

4. Point the config at the result::

       detector:
         model: runs/detect/findmystuff/weights/best.pt
         classes: [keys, wallet, glasses]

Requires ``pip install -r requirements-yolo.txt``; a GPU makes training much faster.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def write_dataset_yaml(root: Path, classes: list[str]) -> Path:
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        if not (root / sub).is_dir():
            raise SystemExit(f"missing {root / sub}; see the instructions at the top of this script")
    path = root / "data.yaml"
    path.write_text(yaml.safe_dump({
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": dict(enumerate(classes)),
    }, sort_keys=False))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset folder with images/ and labels/")
    ap.add_argument("--classes", nargs="+", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--base", default="yolo11n.pt", help="starting weights")
    ap.add_argument("--device", default=None, help="cpu, 0, mps …")
    args = ap.parse_args()

    from ultralytics import YOLO

    data_yaml = write_dataset_yaml(Path(args.data), args.classes)
    model = YOLO(args.base)
    model.train(data=str(data_yaml), epochs=args.epochs, imgsz=args.imgsz, device=args.device,
                name="findmystuff", patience=20, close_mosaic=10)
    metrics = model.val()
    print(f"mAP50-95 on your validation set: {metrics.box.map:.3f}")


if __name__ == "__main__":
    main()
