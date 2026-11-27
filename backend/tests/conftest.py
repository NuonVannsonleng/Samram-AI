"""Test fixtures: a temporary database and media folder, and fake models (no weights needed)."""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app.core.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.services.inference import Det, ImageResult, ModelService  # noqa: E402


class FakeModels(ModelService):
    """Two overlapping objects: a bottle covering the top-left quarter and a glass inside it.
    Union coverage = 25 % (the overlap is counted once), 2 items -> severity 'dirty'."""

    def __init__(self, settings: Settings, video: bool = True):
        super().__init__(settings)
        self.image_model = SimpleNamespace(task="segment")
        self.video_model = object() if video else None
        self.video_weights = Path("fake.pt")
        self._status = {"segmentation": {"loaded": True, "version": "fake-seg", "task": "segment"},
                        "video": {"loaded": video, "version": "fake-det" if video else None}}

    def predict_image(self, rgb: np.ndarray) -> ImageResult:
        h, w = rgb.shape[:2]
        m1 = np.zeros((h, w), bool)
        m1[: h // 2, : w // 2] = True
        m2 = np.zeros((h, w), bool)
        m2[: h // 2, w // 4: w // 2] = True
        dets = [Det(0, "plastic_bottle", 0.91, (0, 0, w / 2, h / 2), m1, [[0, 0], [w / 2, 0], [w / 2, h / 2]]),
                Det(5, "glass", 0.55, (w / 4, 0, w / 2, h / 2), m2, None)]
        return ImageResult(dets, 25.0, "mask", 12.5)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(_env_file=None, database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
                    media_dir=tmp_path / "media", experiments_dir=tmp_path / "experiments",
                    seg_weights=None, det_weights=None)


@pytest.fixture
def client(settings):
    app = create_app(settings, FakeModels(settings))
    with TestClient(app) as c:
        yield c


def jpeg(w=64, h=48, exif=None, color=(120, 160, 90)) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (w, h), color).save(b, "JPEG", **({"exif": exif} if exif is not None else {}))
    return b.getvalue()


def gps_exif(lat=(11.0, 33.0, 36.0), lat_ref="N", lon=(104.0, 55.0, 12.0), lon_ref="E", orientation=None):
    ex = Image.Exif()
    ex[0x8825] = {1: lat_ref, 2: lat, 3: lon_ref, 4: lon}
    if orientation:
        ex[0x0112] = orientation
    return ex


def upload(client, data: bytes | None = None, name="photo.jpg", **form):
    return client.post("/api/predict/image", files={"file": (name, data if data is not None else jpeg(), "image/jpeg")},
                       data={k: str(v) for k, v in form.items()})


def wait_for(client, report_id: int, timeout: float = 10.0) -> dict:
    end = time.time() + timeout
    while time.time() < end:
        r = client.get(f"/api/reports/{report_id}").json()
        if r["status"] in ("done", "failed"):
            return r
        time.sleep(0.05)
    raise TimeoutError(f"report {report_id} still {r['status']}")
