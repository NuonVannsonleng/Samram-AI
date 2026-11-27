"""Level 4 — track litter through a video with ByteTrack and count each object once.

  # one video: tracks + annotated video
  python scripts/tracking.py track --weights best.pt --video clip.mp4 --out <dir> [--device cpu] [--max-frames 300]
  # all videos against manual counts -> experiments/metrics/tracking_*.csv
  python scripts/tracking.py evaluate --exp T1 --weights best.pt --videos <dir> --manual manual_counts.csv --out <dir>

Three counts are compared with the manual reference count of every clip:
  tracking     unique track IDs seen in >= min_track_frames frames (class = majority vote over the track)
  frame_sum    detections added up over all frames (the naive method: one bottle in 300 frames = 300)
  frame_max    the largest number of detections in any single frame (undercounts when objects
               are never all visible at once)
  line         (optional) tracks whose centre crosses a counting line

Settings come from configs/tracking.yaml. The counting functions are pure (no model needed) and
unit-tested in tests/test_tracking.py. Raw per-frame tracks are saved, so counts can be recomputed
with other settings (e.g. min_track_frames) without running the model again.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, load_yaml  # noqa: E402

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
TRACK_FIELDS = ["frame", "time_s", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"]
FRAME_FIELDS = ["frame", "time_s", "detections", "tracks", "ms"]
METHODS = ("tracking", "frame_sum", "frame_max", "line")


# ============================================================ config

def load_tracking_config(exp_id: str | None = None, overrides: dict | None = None) -> dict:
    """configs/tracking.yaml, with the experiment's settings and then `overrides` applied
    (e.g. overrides={'line': [0, 0.75, 1, 0.75]})."""
    cfg = load_yaml("tracking.yaml")
    if exp_id is not None:
        if exp_id not in cfg["experiments"]:
            raise KeyError(f"{exp_id} not in tracking.yaml > experiments")
        exp = {k: v for k, v in cfg["experiments"][exp_id].items() if k not in ("detector", "purpose")}
        cfg = {**cfg, **exp}
    if overrides:
        cfg = {**cfg, **overrides}
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    t = cfg["tracker"]
    if t["tracker_type"] != "bytetrack":
        raise ValueError("This project uses ByteTrack; tracker_type must be 'bytetrack'")
    if not 0 <= t["track_low_thresh"] <= t["track_high_thresh"] <= 1:
        raise ValueError("need 0 <= track_low_thresh <= track_high_thresh <= 1")
    if int(cfg["min_track_frames"]) < 1 or int(cfg["frame_stride"]) < 1:
        raise ValueError("min_track_frames and frame_stride must be >= 1")
    if cfg.get("line") is not None:
        validate_line(cfg["line"])


def validate_line(line) -> None:
    if len(line) != 4 or not all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in line):
        raise ValueError(f"line must be [x1, y1, x2, y2] in 0..1, got {line}")
    if line[0] == line[2] and line[1] == line[3]:
        raise ValueError("line end points must differ")


def buffer_frames(seconds: float, video_fps: float, stride: int) -> int:
    """track_buffer in processed frames: seconds x processed frame rate, at least 1."""
    fps = (video_fps if video_fps and video_fps > 0 else 30.0) / stride
    return max(1, round(seconds * fps))


def make_tracker(cfg: dict, video_fps: float):
    """A fresh Ultralytics BYTETracker (one per video, so IDs restart at 1)."""
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    t = cfg["tracker"]
    args = IterableSimpleNamespace(
        tracker_type="bytetrack",
        track_high_thresh=float(t["track_high_thresh"]),
        track_low_thresh=float(t["track_low_thresh"]),
        new_track_thresh=float(t["new_track_thresh"]),
        track_buffer=buffer_frames(t["track_buffer_seconds"], video_fps, int(cfg["frame_stride"])),
        match_thresh=float(t["match_thresh"]),
        fuse_score=bool(t["fuse_score"]),
    )
    # Ultralytics < 8.4 takes frame_rate and multiplies track_buffer by frame_rate / 30;
    # passing 30 keeps the buffer exactly as computed above in every version.
    if "frame_rate" in inspect.signature(BYTETracker.__init__).parameters:
        return BYTETracker(args, frame_rate=30)
    return BYTETracker(args)


# ============================================================ pure counting functions

def summarize_tracks(records: list[dict]) -> dict[int, dict]:
    """Group per-frame track records by track ID.

    Class = most frequent class over the track's frames; a tie goes to the class with the higher
    summed confidence, then the lower class ID (deterministic).
    """
    by_id: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        by_id[int(r["track_id"])].append(r)
    out = {}
    for tid, rs in by_id.items():
        rs = sorted(rs, key=lambda r: int(r["frame"]))
        votes = Counter(int(r["cls"]) for r in rs)
        conf_sum = defaultdict(float)
        for r in rs:
            conf_sum[int(r["cls"])] += float(r["conf"])
        cls = min(votes, key=lambda c: (-votes[c], -conf_sum[c], c))
        out[tid] = {
            "track_id": tid,
            "cls": cls,
            "frames": len({int(r["frame"]) for r in rs}),
            "first_frame": int(rs[0]["frame"]),
            "last_frame": int(rs[-1]["frame"]),
            "mean_conf": sum(float(r["conf"]) for r in rs) / len(rs),
            "path": [((float(r["x1"]) + float(r["x2"])) / 2, (float(r["y1"]) + float(r["y2"])) / 2) for r in rs],
        }
    return out


def counted_tracks(tracks: dict[int, dict], min_frames: int) -> dict[int, dict]:
    """Tracks long enough to count. Very short tracks are usually flickering false positives."""
    if min_frames < 1:
        raise ValueError("min_frames must be >= 1")
    return {tid: t for tid, t in tracks.items() if t["frames"] >= min_frames}


def count_by_class(tracks: dict[int, dict]) -> Counter:
    return Counter(t["cls"] for t in tracks.values())


def _cross(o, a, b) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def segment_crosses_line(p, q, a, b) -> int:
    """+1 / -1 when the move p -> q crosses segment a-b (direction by side), 0 otherwise.

    A point exactly on the line counts as the positive side, so touching the line and coming
    back is not a crossing, and a path that runs along the line is counted at most once.
    """
    sp, sq = _cross(a, b, p), _cross(a, b, q)
    side_p, side_q = (1 if sp >= 0 else -1), (1 if sq >= 0 else -1)
    if side_p == side_q:
        return 0
    # The crossing point must lie within the line segment (not on its extension).
    sa, sb = _cross(p, q, a), _cross(p, q, b)
    if (sa > 0 and sb > 0) or (sa < 0 and sb < 0):
        return 0
    return side_q


def line_crossings(tracks: dict[int, dict], line_px) -> dict[int, int]:
    """track_id -> direction (+1/-1) of its first crossing. Each track is counted at most once."""
    a, b = (line_px[0], line_px[1]), (line_px[2], line_px[3])
    out = {}
    for tid, t in tracks.items():
        path = t["path"]
        for p, q in zip(path, path[1:]):
            d = segment_crosses_line(p, q, a, b)
            if d:
                out[tid] = d
                break
    return out


def line_to_pixels(line, width: int, height: int) -> tuple[float, float, float, float]:
    validate_line(line)
    return (line[0] * width, line[1] * height, line[2] * width, line[3] * height)


def frame_count_stats(frame_detections: list[dict]) -> dict:
    """Naive frame-by-frame baselines from per-frame detection counts (dicts class -> count)."""
    totals = [sum(d.values()) for d in frame_detections]
    per_class_sum, per_class_max = Counter(), Counter()
    for d in frame_detections:
        for c, n in d.items():
            per_class_sum[c] += n
            per_class_max[c] = max(per_class_max[c], n)
    return {
        "frame_sum": sum(totals),
        "frame_max": max(totals, default=0),
        "frame_mean": (sum(totals) / len(totals)) if totals else 0.0,
        "per_class_sum": per_class_sum,
        "per_class_max": per_class_max,
    }


def count_error(predicted: float, manual: float) -> dict:
    """Signed error, absolute error and percentage error (undefined when the manual count is 0)."""
    err = predicted - manual
    return {"error": err, "abs_error": abs(err), "pct_error": (abs(err) / manual * 100) if manual > 0 else None}


def error_summary(rows: list[dict], method: str) -> dict:
    """MAE, bias and MAPE of one method over videos that have a manual count."""
    pairs = [(r[method], r["manual_total"]) for r in rows
             if r.get(method) not in (None, "") and r.get("manual_total") not in (None, "")]
    if not pairs:
        return {"n_videos": 0, "mae": None, "bias": None, "mape": None}
    errs = [count_error(float(p), float(m)) for p, m in pairs]
    pct = [e["pct_error"] for e in errs if e["pct_error"] is not None]
    return {
        "n_videos": len(pairs),
        "mae": sum(e["abs_error"] for e in errs) / len(errs),
        "bias": sum(e["error"] for e in errs) / len(errs),
        "mape": (sum(pct) / len(pct)) if pct else None,
    }


def read_manual_counts(path: str | Path) -> dict[str, dict]:
    """manual_counts.csv -> {video file name: {'total': int, 'line_total': int|None, 'classes': {name: int}}}.

    Columns: video, total, line_total (optional), one optional column per class key, notes.
    Empty cells mean "not counted" (not zero).
    """
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            video = (row.get("video") or "").strip()
            if not video:
                continue
            if video in out:
                raise ValueError(f"{path}:{i}: duplicate video {video!r}")

            def num(key):
                v = (row.get(key) or "").strip()
                if v == "":
                    return None
                n = float(v)
                if n < 0 or n != int(n):
                    raise ValueError(f"{path}:{i}: {key} must be a whole number >= 0, got {v!r}")
                return int(n)

            classes = {k: num(k) for k in row if k not in ("video", "total", "line_total", "notes") and k}
            total = num("total")
            if total is None:
                raise ValueError(f"{path}:{i}: total is required for {video}")
            known = [v for v in classes.values() if v is not None]
            if known and len(known) == len(classes) and sum(known) != total:
                raise ValueError(f"{path}:{i}: class counts add up to {sum(known)}, total is {total}")
            out[video] = {"total": total, "line_total": num("line_total"),
                          "classes": {k: v for k, v in classes.items() if v is not None}}
    return out


# ============================================================ running the model on a video

def list_videos(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in VIDEO_EXTS)


def _class_colours(names: dict[int, str]) -> dict[int, tuple[int, int, int]]:
    from common import load_classes

    by_key = {}
    try:
        for c in load_classes():
            h = c["color"].lstrip("#")
            by_key[c["key"]] = (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))  # BGR
    except Exception:  # noqa: BLE001 - colours are cosmetic
        pass
    out = {}
    for i, n in names.items():
        out[i] = by_key.get(n) or ((37 * i + 80) % 256, (91 * i + 140) % 256, (53 * i + 200) % 256)
    return out


def _draw(frame, tracks, names, colours, trails, line_px, totals, scale):
    import cv2

    h, w = frame.shape[:2]
    th = max(1, round(2 * scale))
    fs = 0.5 * scale
    if line_px is not None:
        cv2.line(frame, (int(line_px[0]), int(line_px[1])), (int(line_px[2]), int(line_px[3])), (0, 255, 255), th + 1)
    for x1, y1, x2, y2, tid, conf, cls in tracks:
        col = colours.get(int(cls), (0, 255, 0))
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, th)
        label = f"#{int(tid)} {names.get(int(cls), cls)} {conf:.2f}"
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        top = max(int(y1), tht + 6 + int(30 * scale) + 8)  # keep the label below the header bar
        cv2.rectangle(frame, (int(x1), top - tht - 6), (int(x1) + tw + 4, top), col, -1)
        cv2.putText(frame, label, (int(x1) + 2, top - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 1, cv2.LINE_AA)
        pts = trails.get(int(tid), [])
        for p, q in zip(pts, pts[1:]):
            cv2.line(frame, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), col, th)
    text = "  ".join(f"{k}: {v}" for k, v in totals.items())
    cv2.rectangle(frame, (0, 0), (w, int(30 * scale) + 8), (0, 0, 0), -1)
    cv2.putText(frame, text, (8, int(24 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, (255, 255, 255),
                max(1, round(1.5 * scale)), cv2.LINE_AA)
    return frame


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def track_video(video: str | Path, weights: str | Path, out_dir: str | Path, cfg: dict | None = None,
                device=None, save_video: bool = True, max_frames: int | None = None, model=None,
                use_cache: bool = True, warmup_frames: int = 3) -> dict:
    """Run detector + ByteTrack on one video and save raw results to out_dir.

    Writes <stem>_tracks.csv (one row per tracked box per frame), <stem>_frames.csv (detections at
    count_conf, active tracks and processing time per frame), <stem>_meta.json and, if save_video,
    <stem>_tracked.mp4. With use_cache, a video already processed with the same settings is loaded
    instead of re-run (useful after a Colab disconnect).
    """
    import cv2

    cfg = cfg or load_tracking_config()
    video, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    meta_path = out_dir / f"{stem}_meta.json"
    settings = {"weights": Path(weights).name, "tracker": cfg["tracker"], "detector": cfg["detector"],
                "count_conf": cfg["count_conf"], "frame_stride": cfg["frame_stride"], "max_frames": max_frames,
                "device": str(device)}
    if use_cache and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        has_video = (out_dir / f"{stem}_tracked.mp4").exists()
        if meta.get("settings") == settings and meta.get("complete") and (has_video or not save_video):
            print(f"{video.name}: using saved tracks from {out_dir}")
            return load_tracked(out_dir, stem)

    if model is None:
        from ultralytics import YOLO

        model = YOLO(str(weights))
    names = {int(k): v for k, v in model.names.items()}
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = int(cfg["frame_stride"])
    tracker = make_tracker(cfg, fps)
    low, count_conf = float(cfg["tracker"]["track_low_thresh"]), float(cfg["count_conf"])
    if count_conf < low:
        raise ValueError("count_conf must be >= track_low_thresh (the detector only returns boxes above that)")

    writer, line_px, colours, trails, seen_ids = None, None, _class_colours(names), defaultdict(list), set()
    track_rows, frame_rows = [], []
    idx = processed = 0
    width = height = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride:
            idx += 1
            continue
        if max_frames is not None and processed >= max_frames:
            break
        if width is None:
            height, width = frame.shape[:2]
            if cfg.get("line") is not None:
                line_px = line_to_pixels(cfg["line"], width, height)
        t0 = time.perf_counter()
        r = model.predict(frame, conf=low, iou=float(cfg["detector"]["iou"]), imgsz=int(cfg["detector"]["imgsz"]),
                          device=device, verbose=False)[0]
        det = r.boxes.cpu().numpy()
        tracks = tracker.update(det, frame)
        ms = (time.perf_counter() - t0) * 1000
        t_s = idx / fps
        n_det = int((det.conf >= count_conf).sum()) if len(det) else 0
        frame_cls = Counter(int(c) for c, s in zip(det.cls, det.conf) if s >= count_conf) if len(det) else Counter()
        frame_rows.append({"frame": idx, "time_s": round(t_s, 3), "detections": n_det, "tracks": len(tracks),
                           "ms": round(ms, 2), "by_class": json.dumps({str(k): v for k, v in frame_cls.items()})})
        drawn = []
        for x1, y1, x2, y2, tid, conf, cls, _ in tracks:
            track_rows.append({"frame": idx, "time_s": round(t_s, 3), "track_id": int(tid), "cls": int(cls),
                               "conf": round(float(conf), 4), "x1": round(float(x1), 1), "y1": round(float(y1), 1),
                               "x2": round(float(x2), 1), "y2": round(float(y2), 1)})
            drawn.append((x1, y1, x2, y2, tid, float(conf), cls))
            seen_ids.add(int(tid))
            trails[int(tid)] = (trails[int(tid)] + [((x1 + x2) / 2, (y1 + y2) / 2)])[-int(cfg["trail_frames"]):]
        if save_video:
            s = min(1.0, int(cfg["max_output_side"]) / max(width, height))
            if writer is None:
                size = (round(width * s), round(height * s))
                writer = cv2.VideoWriter(str(out_dir / f"{stem}_tracked.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps / stride, size)
            totals = {"track IDs so far": len(seen_ids), "in frame": n_det, "frame": idx}
            img = _draw(frame.copy(), drawn, names, colours, trails, line_px, totals, scale=max(1.0, max(width, height) / int(cfg["max_output_side"])))
            writer.write(cv2.resize(img, (round(width * s), round(height * s))) if s < 1 else img)
        processed += 1
        idx += 1
    cap.release()
    if writer is not None:
        writer.release()
    if processed == 0:
        raise ValueError(f"{video}: no frames could be read")

    timed = [r["ms"] for r in frame_rows[warmup_frames:]] or [r["ms"] for r in frame_rows]
    meta = {
        "video": video.name, "settings": settings, "complete": True,
        "video_fps": fps, "frames_in_video": n_total, "frames_processed": processed,
        "duration_s": round((frame_rows[-1]["frame"] + 1) / fps, 2), "width": width, "height": height,
        "line_px": line_px, "names": names,
        "ms_per_frame": round(sum(timed) / len(timed), 2),
        "processing_fps": round(1000 / (sum(timed) / len(timed)), 2),
        "device": str(device if device is not None else ("cuda" if _cuda() else "cpu")),
    }
    _write_csv(out_dir / f"{stem}_tracks.csv", TRACK_FIELDS, track_rows)
    _write_csv(out_dir / f"{stem}_frames.csv", FRAME_FIELDS + ["by_class"], frame_rows)
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{video.name}: {processed} frames, {len(seen_ids)} track IDs, {meta['processing_fps']} FPS on {meta['device']}")
    return load_tracked(out_dir, stem)


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def load_tracked(out_dir: str | Path, stem: str) -> dict:
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / f"{stem}_meta.json").read_text(encoding="utf-8"))
    meta["names"] = {int(k): v for k, v in meta["names"].items()}
    frames = _read_csv(out_dir / f"{stem}_frames.csv")
    return {"meta": meta, "tracks": _read_csv(out_dir / f"{stem}_tracks.csv"), "frames": frames,
            "frame_detections": [Counter({int(k): v for k, v in json.loads(f["by_class"]).items()}) for f in frames]}


def count_video(tracked: dict, cfg: dict, min_frames: int | None = None) -> dict:
    """All counts for one processed video (no model needed)."""
    names = tracked["meta"]["names"]
    min_frames = int(cfg["min_track_frames"] if min_frames is None else min_frames)
    all_tracks = summarize_tracks(tracked["tracks"])
    kept = counted_tracks(all_tracks, min_frames)
    by_class = count_by_class(kept)
    stats = frame_count_stats(tracked["frame_detections"])
    out = {
        "track_ids_total": len(all_tracks),
        "tracking": len(kept),
        "frame_sum": stats["frame_sum"],
        "frame_max": stats["frame_max"],
        "frame_mean": round(stats["frame_mean"], 3),
        "line": None,
        "tracking_by_class": {names[c]: n for c, n in by_class.items()},
        "frame_max_by_class": {names[c]: n for c, n in stats["per_class_max"].items()},
        "frame_sum_by_class": {names[c]: n for c, n in stats["per_class_sum"].items()},
    }
    if cfg.get("line") is not None:
        line_px = line_to_pixels(cfg["line"], tracked["meta"]["width"], tracked["meta"]["height"])
        crossed = line_crossings(kept, line_px)
        out["line"] = len(crossed)
        # positive = moved to the right-hand side of the line as seen on screen walking from (x1, y1) to
        # (x2, y2): for a line drawn left -> right that is "downwards", for top -> bottom "leftwards".
        out["line_by_direction"] = dict(Counter("positive" if d > 0 else "negative" for d in crossed.values()))
    return out


# ============================================================ evaluation over many videos

def run_name(exp_id: str, weights: str | Path) -> str:
    """T1_<detector run>: weights copied as models/detection/D1_....pt, or <run>/weights/best.pt."""
    w = Path(weights)
    stem = w.parent.parent.name if w.stem in ("best", "last") and w.parent.name == "weights" else w.stem
    return f"{exp_id}_{stem}"


def evaluate_tracking(exp_id: str, weights: str | Path, videos: str | Path, manual: str | Path | None,
                      out: str | Path, device=None, metrics_dir: str | Path | None = None,
                      plots_dir: str | Path | None = None, save_video: bool = True, max_frames: int | None = None,
                      sensitivity: tuple[int, ...] = (1, 2, 3, 5, 8, 12), overrides: dict | None = None) -> dict:
    """Track every video in a folder and compare the counting methods with the manual counts."""
    from yolo_experiments import upsert_csv

    cfg = load_tracking_config(exp_id, overrides)
    run = run_name(exp_id, weights)
    out_dir = Path(out) / run
    metrics_dir = Path(metrics_dir or REPO_ROOT / "experiments" / "metrics")
    plots_dir = Path(plots_dir or REPO_ROOT / "experiments" / "plots") / "tracking"
    vids = list_videos(videos)
    if not vids:
        raise FileNotFoundError(f"no videos ({', '.join(sorted(VIDEO_EXTS))}) in {videos}")
    manual_counts = read_manual_counts(manual) if manual and Path(manual).exists() else {}
    missing = [v.name for v in vids if v.name not in manual_counts]
    if missing:
        print(f"WARNING: no manual count for {missing}; their errors are left empty.")

    from ultralytics import YOLO

    model = YOLO(str(weights))
    rows, class_rows, processed = [], [], {}
    for v in vids:
        tracked = track_video(v, weights, out_dir, cfg, device=device, save_video=save_video,
                              max_frames=max_frames, model=model)
        processed[v.name] = tracked
        counts = count_video(tracked, cfg)
        m = manual_counts.get(v.name)
        meta = tracked["meta"]
        row = {"run": run, "video": v.name, "detector_weights": Path(weights).name, "frame_stride": cfg["frame_stride"],
               "min_track_frames": cfg["min_track_frames"], "frames_processed": meta["frames_processed"],
               "duration_s": meta["duration_s"], "processing_fps": meta["processing_fps"],
               "ms_per_frame": meta["ms_per_frame"], "device": meta["device"],
               "manual_total": m["total"] if m else None, "manual_line_total": m["line_total"] if m else None,
               "track_ids_total": counts["track_ids_total"]}
        for method in METHODS:
            row[method] = counts[method]
            ref = (m["line_total"] if method == "line" else m["total"]) if m else None
            e = count_error(counts[method], ref) if (ref is not None and counts[method] is not None) else {}
            row[f"{method}_abs_error"] = e.get("abs_error")
            row[f"{method}_pct_error"] = None if e.get("pct_error") is None else round(e["pct_error"], 1)
        rows.append(row)
        if m:
            for cname in sorted(m["classes"]):
                if cname not in meta["names"].values():
                    print(f"WARNING: manual column {cname!r} is not a class of this model; ignored.")
                    continue
                class_rows.append({"run": run, "video": v.name, "class": cname, "manual": m["classes"][cname],
                                   "tracking": counts["tracking_by_class"].get(cname, 0),
                                   "frame_max": counts["frame_max_by_class"].get(cname, 0),
                                   "frame_sum": counts["frame_sum_by_class"].get(cname, 0)})

    summary = {"run": run, "video": "ALL", "detector_weights": Path(weights).name, "frame_stride": cfg["frame_stride"],
               "min_track_frames": cfg["min_track_frames"],
               "frames_processed": sum(r["frames_processed"] for r in rows),
               "duration_s": round(sum(r["duration_s"] for r in rows), 2),
               "processing_fps": round(sum(r["processing_fps"] for r in rows) / len(rows), 2),
               "ms_per_frame": round(sum(r["ms_per_frame"] for r in rows) / len(rows), 2),
               "device": rows[0]["device"]}
    for method in METHODS:
        ref_key = "manual_line_total" if method == "line" else "manual_total"
        s = error_summary([{**r, "manual_total": r[ref_key]} for r in rows], method)
        summary[f"{method}_n_videos"] = s["n_videos"]
        summary[f"{method}_mae"] = None if s["mae"] is None else round(s["mae"], 3)
        summary[f"{method}_bias"] = None if s["bias"] is None else round(s["bias"], 3)
        summary[f"{method}_mape"] = None if s["mape"] is None else round(s["mape"], 1)
    upsert_csv(metrics_dir / "tracking_results.csv", rows + [summary], ("run", "video"))
    if class_rows:
        upsert_csv(metrics_dir / "tracking_per_class.csv", class_rows, ("run", "video", "class"))

    sens_rows = []
    for k in sensitivity:
        per_video = []
        for v in vids:
            m = manual_counts.get(v.name)
            per_video.append({"tracking": count_video(processed[v.name], cfg, min_frames=k)["tracking"],
                              "manual_total": m["total"] if m else None})
        s = error_summary(per_video, "tracking")
        sens_rows.append({"run": run, "min_track_frames": k, "total_count": sum(p["tracking"] for p in per_video),
                          "n_videos": s["n_videos"], "mae": None if s["mae"] is None else round(s["mae"], 3),
                          "bias": None if s["bias"] is None else round(s["bias"], 3)})
    upsert_csv(metrics_dir / "tracking_sensitivity.csv", sens_rows, ("run", "min_track_frames"))

    plot_counts(rows, plots_dir / f"{run}_counts.png", run)
    for name, tracked in processed.items():
        plot_count_over_time(tracked, cfg, plots_dir / f"{run}_{Path(name).stem}_timeline.png")
    result = {"run": run, "summary": summary, "videos": rows, "per_class": class_rows, "sensitivity": sens_rows}
    (out_dir / "evaluation.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return result


def speed_benchmark(exp_id: str, weights: str | Path, video: str | Path, out: str | Path,
                    devices: tuple = ("cpu",), max_frames: int = 150, metrics_dir: str | Path | None = None) -> list[dict]:
    """Processing speed (detector + ByteTrack, excluding video decoding and drawing) per device.

    Writes experiments/metrics/tracking_speed.csv. Use devices=("cpu", 0) in Colab for CPU vs GPU.
    """
    from ultralytics import YOLO

    from yolo_experiments import upsert_csv

    cfg = load_tracking_config(exp_id)
    run = run_name(exp_id, weights)
    rows = []
    for dev in devices:
        model = YOLO(str(weights))
        t = track_video(video, weights, Path(out) / f"{run}_speed_{dev}", cfg, device=dev, save_video=False,
                        max_frames=max_frames, model=model, use_cache=False)
        m = t["meta"]
        rows.append({"run": run, "device": "cpu" if str(dev) == "cpu" else "gpu", "video": m["video"],
                     "width": m["width"], "height": m["height"], "imgsz": cfg["detector"]["imgsz"],
                     "frames": m["frames_processed"], "ms_per_frame": m["ms_per_frame"],
                     "processing_fps": m["processing_fps"]})
    upsert_csv(Path(metrics_dir or REPO_ROOT / "experiments" / "metrics") / "tracking_speed.csv", rows, ("run", "device"))
    return rows


# ============================================================ plots

def plot_counts(rows: list[dict], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    vids = [r["video"] for r in rows]
    series = [("manual", "manual_total"), ("tracking", "tracking"), ("frame max", "frame_max"),
              ("frame sum", "frame_sum")]
    x = np.arange(len(vids))
    wbar = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(vids) + 2), 4.5))
    for i, (label, key) in enumerate(series):
        vals = [float(r[key]) if r.get(key) not in (None, "") else math.nan for r in rows]
        ax.bar(x + (i - (len(series) - 1) / 2) * wbar, vals, wbar, label=label)
    ax.set_xticks(x, vids, rotation=20, ha="right")
    ax.set_yscale("symlog")
    ax.set_ylabel("count (log scale)")
    ax.set_title(f"{title}: counts per video")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def plot_count_over_time(tracked: dict, cfg: dict, path: Path) -> None:
    """Detections per frame vs cumulative unique (counted) tracks: why tracking is needed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = tracked["frames"]
    t = [float(f["time_s"]) for f in frames]
    per_frame = [int(f["detections"]) for f in frames]
    kept = counted_tracks(summarize_tracks(tracked["tracks"]), int(cfg["min_track_frames"]))
    first_seen = sorted(k["first_frame"] for k in kept.values())
    cum, j = [], 0
    for f in frames:
        while j < len(first_seen) and first_seen[j] <= int(f["frame"]):
            j += 1
        cum.append(j)
    running_sum = []
    s = 0
    for n in per_frame:
        s += n
        running_sum.append(s)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(t, per_frame, label="detections in this frame")
    ax[0].plot(t, cum, label="unique tracks so far (counted)")
    ax[0].set_xlabel("time (s)")
    ax[0].set_ylabel("objects")
    ax[0].legend()
    ax[1].plot(t, running_sum, color="tab:red", label="running sum of frame counts")
    ax[1].plot(t, cum, color="tab:orange", label="unique tracks so far")
    ax[1].set_xlabel("time (s)")
    ax[1].legend()
    fig.suptitle(tracked["meta"]["video"])
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ============================================================ CLI

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["track", "evaluate"])
    p.add_argument("--weights", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--video", help="track: one video file")
    p.add_argument("--videos", help="evaluate: folder of videos")
    p.add_argument("--manual", help="evaluate: manual_counts.csv")
    p.add_argument("--exp", default="T1")
    p.add_argument("--device")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                   help="counting line in 0..1 image coordinates, e.g. 0 0.75 1 0.75")
    p.add_argument("--metrics-dir")
    p.add_argument("--plots-dir")
    a = p.parse_args()
    overrides = {"line": list(a.line)} if a.line else None
    if a.action == "track":
        if not a.video:
            p.error("track needs --video")
        cfg = load_tracking_config(a.exp, overrides)
        tracked = track_video(a.video, a.weights, Path(a.out) / run_name(a.exp, a.weights), cfg, device=a.device,
                              save_video=not a.no_video, max_frames=a.max_frames)
        print(json.dumps(count_video(tracked, cfg), indent=1, default=str))
    else:
        if not a.videos:
            p.error("evaluate needs --videos")
        r = evaluate_tracking(a.exp, a.weights, a.videos, a.manual, a.out, device=a.device,
                              metrics_dir=a.metrics_dir, plots_dir=a.plots_dir, save_video=not a.no_video,
                              max_frames=a.max_frames, overrides=overrides)
        print(json.dumps(r["summary"], indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
