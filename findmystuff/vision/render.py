"""Frame annotation: boxes, labels, zones and the data-source banner."""

from __future__ import annotations

import cv2
import numpy as np

from ..algorithms.homography import apply_homography


def hex_to_bgr(color: str | None, default=(80, 200, 120)) -> tuple[int, int, int]:
    if not color or not color.startswith("#") or len(color) != 7:
        return default
    r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    return (b, g, r)


def draw_label(img, text: str, org, color, scale: float = 0.5) -> None:
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(org[1])
    y = max(y, th + 4)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y + base - 2), color, -1)
    lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    cv2.putText(img, text, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (20, 20, 20) if lum > 140 else (255, 255, 255), 1, cv2.LINE_AA)


def annotate(frame: np.ndarray, tracks, colors: dict[int, str], source: str, zones=None, H_img_to_room=None,
             show_zones: bool = True) -> np.ndarray:
    out = frame.copy()
    if show_zones and zones and H_img_to_room is not None:
        H_room_to_img = np.linalg.inv(H_img_to_room)
        overlay = out.copy()
        for z in zones:
            pts = apply_homography(H_room_to_img, z.polygon).astype(np.int32)
            cv2.polylines(overlay, [pts], True, hex_to_bgr(z.color), 1, cv2.LINE_AA)
            c = pts.mean(axis=0).astype(int)
            cv2.putText(overlay, z.name, (int(c[0]) - 30, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (230, 230, 230), 1, cv2.LINE_AA)
        out = cv2.addWeighted(overlay, 0.55, out, 0.45, 0)

    for t in tracks:
        if t.time_since_update > 0:
            continue
        x1, y1, x2, y2 = [int(v) for v in t.box]
        if t.object_id is not None:
            color = hex_to_bgr(colors.get(t.object_id))
            label = f"{t.object_name} {t.confidence:.2f}"
            thick = 2
        elif t.confirmed:
            color = (160, 160, 160)
            label = f"#{t.track_id} {t.class_name} {t.confidence:.2f} (unregistered)"
            thick = 1
        else:
            color = (110, 110, 110)
            label = None
            thick = 1
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
        if label:
            draw_label(out, label, (x1, y1 - 2), color, 0.45)

    banner = "SIMULATED DATA" if source == "simulation" else "LIVE CAMERA"
    bcol = (0, 140, 255) if source == "simulation" else (60, 60, 220)
    draw_label(out, banner, (10, 26), bcol, 0.6)
    return out


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else b""
