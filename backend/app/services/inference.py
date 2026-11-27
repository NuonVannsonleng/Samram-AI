"""Model loading (once, at start-up) and image inference."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import app.core.config  # noqa: F401  (puts scripts/ on sys.path)
import scoring
from app.core.config import Settings


@dataclass
class Det:
    class_id: int
    class_name: str
    confidence: float
    box: tuple[float, float, float, float]          # x1, y1, x2, y2 in px
    mask: np.ndarray | None = None                  # bool HxW at image resolution
    polygon: list[list[float]] | None = None        # [[x, y], ...] px


@dataclass
class ImageResult:
    detections: list[Det]
    coverage_percent: float
    coverage_method: str                            # mask | box
    inference_ms: float
    extra: dict = field(default_factory=dict)


def simplify_polygon(points: np.ndarray, epsilon: float = 1.0) -> list[list[float]] | None:
    """Fewer vertices for storage and drawing; the shape changes by at most ~1 px."""
    import cv2

    pts = np.asarray(points, dtype=np.float32)
    if len(pts) < 3:
        return None
    approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), epsilon, True).reshape(-1, 2)
    if len(approx) < 3:
        approx = pts
    return [[round(float(x), 1), round(float(y), 1)] for x, y in approx]


def weights_version(path: Path) -> str:
    """Model version shown in reports: the file name, or the run folder for <run>/weights/best.pt."""
    if path.stem in ("best", "last") and path.parent.name == "weights":
        return path.parent.parent.name
    return path.stem


class ModelService:
    """Holds the YOLO models. Images and videos get separate model objects, so a long video job
    never shares predictor state with an image request."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.image_model = None
        self.video_model = None
        self.video_weights: Path | None = None
        self._status: dict[str, dict] = {}
        self._lock = threading.Lock()

    def load(self) -> None:
        s = self.settings
        self.image_model = self._load("segmentation", s.seg_weights)
        self.video_weights = s.det_weights or s.seg_weights
        self.video_model = self._load("video", self.video_weights)

    def _load(self, name: str, path: Path | None):
        if path is None:
            self._status[name] = {"loaded": False, "error": "no weights configured (set SAMRAM_SEG_WEIGHTS / SAMRAM_DET_WEIGHTS)"}
            return None
        path = Path(path)
        if not path.exists():
            self._status[name] = {"loaded": False, "path": str(path), "error": f"weights not found: {path}"}
            return None
        try:
            from ultralytics import YOLO

            model = YOLO(str(path))
        except Exception as e:  # noqa: BLE001 - reported through /api/health
            self._status[name] = {"loaded": False, "path": str(path), "error": f"{type(e).__name__}: {e}"}
            return None
        try:  # the first prediction initialises the model; do it now, not in the first user request
            model.predict(np.zeros((64, 64, 3), np.uint8), imgsz=self.settings.imgsz, device=self.settings.device,
                          verbose=False)
        except Exception as e:  # noqa: BLE001
            self._status[name] = {"loaded": False, "path": str(path), "error": f"warm-up failed: {e}"}
            return None
        self._status[name] = {"loaded": True, "version": weights_version(path), "task": model.task, "path": str(path)}
        return model

    def status(self) -> dict[str, dict]:
        return dict(self._status)

    @property
    def image_version(self) -> str | None:
        return self._status.get("segmentation", {}).get("version")

    @property
    def video_version(self) -> str | None:
        return self._status.get("video", {}).get("version")

    def predict_image(self, rgb: np.ndarray) -> ImageResult:
        if self.image_model is None:
            raise RuntimeError("model not loaded")
        h, w = rgb.shape[:2]
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        with self._lock:
            t0 = time.perf_counter()
            r = self.image_model.predict(bgr, conf=self.settings.conf, imgsz=self.settings.imgsz,
                                         device=self.settings.device, retina_masks=True, verbose=False)[0]
            ms = (time.perf_counter() - t0) * 1000
        names = {int(k): v for k, v in r.names.items()}
        dets: list[Det] = []
        boxes = r.boxes.cpu().numpy() if r.boxes is not None else None
        masks = r.masks.data.cpu().numpy() > 0.5 if r.masks is not None else None
        polys = r.masks.xy if r.masks is not None else None
        for i in range(0 if boxes is None else len(boxes)):
            x1, y1, x2, y2 = (float(v) for v in boxes.xyxy[i])
            m = masks[i] if masks is not None and masks[i].shape == (h, w) else None
            dets.append(Det(class_id=int(boxes.cls[i]), class_name=names.get(int(boxes.cls[i]), str(int(boxes.cls[i]))),
                            confidence=float(boxes.conf[i]),
                            box=(max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)),
                            mask=m, polygon=simplify_polygon(polys[i]) if polys is not None else None))
        if self.image_model.task == "segment":
            with_mask = [d.mask for d in dets if d.mask is not None]
            coverage, method = (scoring.coverage_percent(with_mask) if with_mask else 0.0), "mask"
        else:  # detection-only model: coverage from boxes (overestimates, see RQ4)
            coverage = scoring.coverage_percent([scoring.rasterize_boxes([d.box for d in dets], w, h)]) if dets else 0.0
            method = "box"
        return ImageResult(detections=dets, coverage_percent=round(float(coverage), 3), coverage_method=method,
                           inference_ms=round(ms, 1))
