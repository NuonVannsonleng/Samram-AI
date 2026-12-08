"""Live litter detection: webcam, phone camera stream or a video file, with class names on screen.

  # laptop webcam
  python scripts/live_detect.py --weights models/detection/D1_yolov8n_taco_640_YYYYMMDD.pt
  # phone camera (e.g. the Android "IP Webcam" app shows an address like this)
  python scripts/live_detect.py --weights <best.pt> --source http://192.168.1.5:8080/video
  # a recorded video, also saving the annotated result
  python scripts/live_detect.py --weights <best.pt> --source clip.mp4 --save live_result.mp4

Each litter item gets a box (and its outline with a segmentation model), its class name, its confidence
and a track ID. ByteTrack follows items between frames (configs/tracking.yaml), so the panel shows how
many *different* items have been seen, per class. Keys: q or Esc quit · space pause · s screenshot.

Needs a display and the full OpenCV package (`opencv-python`, not `-headless`) for the window; with
--no-show it runs without a window and only saves the video.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, load_classes  # noqa: E402


# ============================================================ pure helpers (unit-tested)

def parse_source(source: str):
    """'0' -> webcam 0; anything else (file path, http/rtsp URL) stays a string."""
    return int(source) if source.isdigit() else source


class LiveCounter:
    """Counts unique tracks seen in at least `min_frames` frames; class = majority vote over the track."""

    def __init__(self, min_frames: int = 3):
        if min_frames < 1:
            raise ValueError("min_frames must be >= 1")
        self.min_frames = min_frames
        self.frames: dict[int, int] = defaultdict(int)
        self.votes: dict[int, Counter] = defaultdict(Counter)
        self.counted: set[int] = set()

    def update(self, tracks) -> None:
        """tracks: iterable of (track_id, class_id) seen in one frame."""
        for tid, cls in tracks:
            tid, cls = int(tid), int(cls)
            self.frames[tid] += 1
            self.votes[tid][cls] += 1
            if self.frames[tid] >= self.min_frames:
                self.counted.add(tid)

    def track_class(self, tid: int) -> int:
        v = self.votes[tid]
        return min(v, key=lambda c: (-v[c], c))

    def unique_by_class(self) -> Counter:
        return Counter(self.track_class(t) for t in self.counted)

    @property
    def total(self) -> int:
        return len(self.counted)


def display_names(model_names: dict[int, str]) -> dict[int, str]:
    """Model class keys -> readable names from configs/classes.yaml ('plastic_bottle' -> 'Plastic bottle')."""
    try:
        by_key = {c["key"]: c["name"] for c in load_classes()}
    except Exception:  # noqa: BLE001 - names are cosmetic
        by_key = {}
    return {int(i): by_key.get(k, str(k).replace("_", " ").capitalize()) for i, k in model_names.items()}


# ============================================================ drawing

def draw(frame, dets, polygons, names, colours, counter: LiveCounter, fps: float, paused: bool = False):
    import cv2
    import numpy as np

    h, w = frame.shape[:2]
    s = max(0.6, max(h, w) / 1280)
    th = max(2, round(2 * s))
    if polygons:
        overlay = frame.copy()
        for poly, cls in polygons:
            if len(poly) >= 3:
                cv2.fillPoly(overlay, [np.asarray(poly, dtype=np.int32)], colours.get(cls, (0, 200, 0)))
        frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)
    for x1, y1, x2, y2, tid, conf, cls in dets:
        col = colours.get(int(cls), (0, 200, 0))
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, th)
        label = f"{names.get(int(cls), cls)} {conf:.2f}" + (f"  #{int(tid)}" if tid >= 0 else "")
        fs = 0.6 * s
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, round(s)))
        top = max(int(y1), tht + 8 + int(40 * s))
        lx = min(max(0, int(x1)), max(0, w - tw - 8))  # keep the label fully on screen
        cv2.rectangle(frame, (lx, top - tht - 8), (lx + tw + 8, top), col, -1)
        text_col = (0, 0, 0) if sum(col) > 382 else (255, 255, 255)
        cv2.putText(frame, label, (lx + 4, top - 5), cv2.FONT_HERSHEY_SIMPLEX, fs, text_col, max(1, round(s)), cv2.LINE_AA)

    # header bar
    bar = int(40 * s)
    cv2.rectangle(frame, (0, 0), (w, bar), (30, 50, 30), -1)
    head = f"Samram AI live   FPS {fps:4.1f}   in view: {len(dets)}   unique items: {counter.total}" + ("   [PAUSED]" if paused else "")
    cv2.putText(frame, head, (10, int(28 * s)), cv2.FONT_HERSHEY_SIMPLEX, 0.75 * s, (255, 255, 255), max(1, round(1.5 * s)), cv2.LINE_AA)

    # per-class panel (top right)
    rows = counter.unique_by_class().most_common()
    if rows:
        lh = int(26 * s)
        pw = int(260 * s)
        x0, y0 = w - pw - 10, bar + 10
        panel = frame.copy()
        cv2.rectangle(panel, (x0, y0), (x0 + pw, y0 + lh * (len(rows) + 1) + 8), (255, 255, 255), -1)
        frame = cv2.addWeighted(panel, 0.8, frame, 0.2, 0)
        cv2.putText(frame, "Unique items", (x0 + 10, y0 + lh - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (40, 40, 40), max(1, round(s)), cv2.LINE_AA)
        for i, (cls, n) in enumerate(rows, start=1):
            y = y0 + lh * (i + 1) - 4
            cv2.circle(frame, (x0 + 18, y - int(6 * s)), int(7 * s), colours.get(cls, (0, 200, 0)), -1)
            cv2.putText(frame, f"{names.get(cls, cls)}: {n}", (x0 + 34, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (20, 20, 20), max(1, round(s)), cv2.LINE_AA)
    return frame


# ============================================================ main loop

def run(weights: str, source="0", conf: float = 0.25, imgsz: int = 640, device=None, track: bool = True,
        show: bool = True, save: str | None = None, max_frames: int | None = None, min_frames: int | None = None) -> dict:
    import cv2
    from ultralytics import YOLO

    import tracking

    cfg = tracking.load_tracking_config()
    model = YOLO(weights)
    names = display_names({int(k): v for k, v in model.names.items()})
    colours = tracking._class_colours({int(k): v for k, v in model.names.items()})
    src = parse_source(str(source))
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source {source!r}. Webcam: try --source 1. Phone: check the URL and Wi-Fi.")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if src_fps > 120 or src_fps < 1:
        src_fps = 30.0
    tracker = tracking.make_tracker(cfg, src_fps) if track else None
    low = float(cfg["tracker"]["track_low_thresh"]) if track else conf
    counter = LiveCounter(min_frames or int(cfg["min_track_frames"]))
    writer, fps, paused, frames, last = None, 0.0, False, 0, None
    shots = REPO_ROOT / "experiments" / "predictions" / "live"

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            r = model.predict(frame, conf=low, imgsz=imgsz, device=device, verbose=False)[0]
            boxes = r.boxes.cpu().numpy()
            polys = r.masks.xy if r.masks is not None else None
            dets, polygons = [], []
            if track:
                out = tracker.update(boxes, frame)
                for x1, y1, x2, y2, tid, score, cls, idx in out:
                    if score < conf:  # low-score boxes keep tracks alive but are not drawn
                        continue
                    dets.append((x1, y1, x2, y2, int(tid), float(score), int(cls)))
                    if polys is not None:
                        polygons.append((polys[int(idx)], int(cls)))
                counter.update([(t, c) for *_, t, s_, c in dets])
            else:
                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes.xyxy[i]
                    dets.append((x1, y1, x2, y2, -1, float(boxes.conf[i]), int(boxes.cls[i])))
                    if polys is not None:
                        polygons.append((polys[i], int(boxes.cls[i])))
            dt = time.perf_counter() - t0
            fps = (1 / dt) if fps == 0 else 0.9 * fps + 0.1 * (1 / max(dt, 1e-6))
            last = draw(frame, dets, polygons, names, colours, counter, fps)
            frames += 1
            if save:
                if writer is None:
                    Path(save).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(save, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (last.shape[1], last.shape[0]))
                writer.write(last)
        if show and last is not None:
            view = last
            if view.shape[1] > 1280:
                view = cv2.resize(view, (1280, round(view.shape[0] * 1280 / view.shape[1])))
            cv2.imshow("Samram AI - live litter detection (q to quit)", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                paused = not paused
            if key == ord("s"):
                shots.mkdir(parents=True, exist_ok=True)
                p = shots / f"live_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(str(p), last)
                print("saved", p)
        if max_frames and frames >= max_frames:
            break
    cap.release()
    if writer is not None:
        writer.release()
    if show:
        cv2.destroyAllWindows()
    summary = {"frames": frames, "unique_items": counter.total,
               "by_class": {names.get(c, c): n for c, n in counter.unique_by_class().most_common()}}
    print(f"{frames} frames · {counter.total} unique items · {summary['by_class']}")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="trained YOLOv8 detection or segmentation weights (.pt)")
    p.add_argument("--source", default="0", help="0 = webcam (1, 2 = other cameras), a video file, or a stream URL")
    p.add_argument("--conf", type=float, default=0.25, help="minimum confidence to show a box")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", help="cpu, or 0 for the first GPU")
    p.add_argument("--no-track", action="store_true", help="detection only: no IDs and no unique counting")
    p.add_argument("--no-show", action="store_true", help="no window (use with --save)")
    p.add_argument("--save", help="write the annotated video to this .mp4 file")
    p.add_argument("--max-frames", type=int)
    a = p.parse_args()
    run(a.weights, a.source, a.conf, a.imgsz, a.device, track=not a.no_track, show=not a.no_show, save=a.save,
        max_frames=a.max_frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
