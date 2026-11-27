"""Video analysis as background jobs: upload returns at once, a single worker processes clips in order.

Uses the same tracking code as the Level 4 experiments (scripts/tracking.py, ByteTrack, configs/tracking.yaml).
"""

from __future__ import annotations

import subprocess
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.orm import sessionmaker

import app.core.config  # noqa: F401
import tracking
from app.core.config import Settings
from app.models.report import Detection, Report
from app.services import media
from app.services.inference import ModelService


def probe_video(path: Path) -> dict:
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise media.UploadError(400, "The file is not a readable video.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, frame = cap.read()
        if not ok:
            raise media.UploadError(400, "The video has no readable frames.")
        return {"fps": fps, "frames": frames, "seconds": frames / fps if fps > 0 else None,
                "width": frame.shape[1], "height": frame.shape[0], "first_frame": frame}
    finally:
        cap.release()


def to_h264(src: Path, dst: Path) -> None:
    """OpenCV writes MPEG-4 Part 2, which browsers cannot play; re-encode to H.264."""
    import imageio_ffmpeg

    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)],
                   check=True, capture_output=True, timeout=1800)


class VideoJobs:
    def __init__(self, session_factory: sessionmaker, models: ModelService, settings: Settings):
        self.sessions = session_factory
        self.models = models
        self.settings = settings
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-job")
        self._pending = 0
        self._lock = threading.Lock()

    @property
    def pending(self) -> int:
        return self._pending

    def recover(self) -> None:
        """Jobs cannot survive a server restart; mark unfinished ones as failed so the UI does not wait forever."""
        with self.sessions() as db:
            db.execute(update(Report).where(Report.status.in_(("queued", "processing")))
                       .values(status="failed", error="The server restarted before this video was processed."))
            db.commit()

    def submit(self, report_id: int, line: list[float] | None) -> None:
        with self._lock:
            self._pending += 1
        self._executor.submit(self._run, report_id, line)

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _run(self, report_id: int, line: list[float] | None) -> None:
        try:
            with self.sessions() as db:
                report = db.get(Report, report_id)
                if report is None:
                    return
                report.status = "processing"
                db.commit()
                try:
                    self._process(db, report, line)
                    report.status = "done"
                except Exception as e:  # noqa: BLE001 - stored and shown to the user
                    db.rollback()
                    report = db.get(Report, report_id)
                    report.status = "failed"
                    report.error = f"{type(e).__name__}: {e}"[:1000]
                db.commit()
        finally:
            with self._lock:
                self._pending -= 1

    def _process(self, db, report: Report, line: list[float] | None) -> None:
        if self.models.video_model is None:
            raise RuntimeError("no video model loaded")
        media_dir = self.settings.media_dir
        video = media_dir / report.original_media_path
        folder = video.parent
        cfg = tracking.load_tracking_config("T1", {"line": line} if line else None)
        tracked = tracking.track_video(video, self.models.video_weights, folder, cfg, device=self.settings.device,
                                       save_video=True, model=self.models.video_model, use_cache=False)
        counts = tracking.count_video(tracked, cfg)
        raw = folder / f"{video.stem}_tracked.mp4"
        to_h264(raw, folder / "annotated.mp4")
        raw.unlink(missing_ok=True)

        names = tracked["meta"]["names"]
        kept = tracking.counted_tracks(tracking.summarize_tracks(tracked["tracks"]), int(cfg["min_track_frames"]))
        rows_by_id = defaultdict(list)
        for r in tracked["tracks"]:
            rows_by_id[int(r["track_id"])].append(r)
        for tid, t in sorted(kept.items()):
            best = max(rows_by_id[tid], key=lambda r: float(r["conf"]))  # the clearest view of the object
            x1, y1, x2, y2 = (float(best[k]) for k in ("x1", "y1", "x2", "y2"))
            report.detections.append(Detection(
                class_id=t["cls"], class_name=names.get(t["cls"], str(t["cls"])), confidence=round(t["mean_conf"], 4),
                bbox_x=x1, bbox_y=y1, bbox_width=round(x2 - x1, 1), bbox_height=round(y2 - y1, 1),
                tracking_id=tid, frames_seen=t["frames"]))
        meta = tracked["meta"]
        report.annotated_media_path = str(Path(report.original_media_path).parent / "annotated.mp4").replace("\\", "/")
        report.item_count = counts["tracking"]
        report.inference_time = meta["ms_per_frame"]
        report.model_version = self.models.video_version
        report.width, report.height = meta["width"], meta["height"]
        report.details = {
            **(report.details or {}),
            "frames_processed": meta["frames_processed"], "duration_s": meta["duration_s"],
            "video_fps": meta["video_fps"], "processing_fps": meta["processing_fps"], "device": meta["device"],
            "unique_by_class": counts["tracking_by_class"], "track_ids_total": counts["track_ids_total"],
            "frame_max": counts["frame_max"], "frame_sum": counts["frame_sum"],
            "line": line, "line_count": counts["line"], "line_by_direction": counts.get("line_by_direction"),
            "min_track_frames": cfg["min_track_frames"], "tracker": "ByteTrack",
        }
