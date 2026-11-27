"""Backend settings, read from environment variables or a .env file (prefix SAMRAM_).

Conventions used everywhere in the API and database:
- Pixel coordinates refer to the analysed image (after EXIF rotation and resizing to
  max_image_side), origin at the top-left corner, x to the right, y down.
- Boxes are stored as top-left x, y plus width and height, in pixels.
- Mask areas are in pixels; coverage is a percentage (0-100) of all image pixels.
- Latitude / longitude are WGS84 decimal degrees.
- Inference time is in milliseconds (per image, or per processed frame for videos).
- Timestamps are UTC.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"

# The scoring, class and tracking logic lives in scripts/ and is shared with the experiments,
# so the app and the evaluation use exactly the same rules.
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SAMRAM_", env_file=(REPO_ROOT / ".env", BACKEND_DIR / ".env"),
                                      extra="ignore")

    database_url: str = f"sqlite:///{(BACKEND_DIR / 'data' / 'samram.db').as_posix()}"
    media_dir: Path = BACKEND_DIR / "media"
    experiments_dir: Path = REPO_ROOT / "experiments"

    # Model weights (trained in Colab, downloaded from Drive). Images use the segmentation model;
    # videos use the detector, or the segmentation model when no detector is given.
    seg_weights: Path | None = None
    det_weights: Path | None = None
    device: str | None = None          # None = GPU if available, else CPU; or "cpu", "0"
    conf: float = 0.25                 # same threshold as the evaluation (configs/scoring.yaml)
    imgsz: int = 640
    max_image_side: int = 1280         # same as training preprocessing (configs/training.yaml)

    max_image_mb: float = 15
    max_video_mb: float = 200
    max_video_seconds: float = 120

    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
