"""Upload validation, storage and photo metadata."""

from __future__ import annotations

import io
import shutil
import uuid
from pathlib import Path

from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
CHUNK = 1024 * 1024


class UploadError(Exception):
    """Invalid upload; status is the HTTP code to return."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def check_extension(filename: str | None, allowed: set[str], kind: str) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext not in allowed:
        raise UploadError(415, f"Unsupported {kind} type {ext or '(none)'}; use {', '.join(sorted(allowed))}.")
    return ext


def read_limited(upload: UploadFile, max_mb: float) -> bytes:
    limit = int(max_mb * 1024 * 1024)
    buf = io.BytesIO()
    while chunk := upload.file.read(CHUNK):
        buf.write(chunk)
        if buf.tell() > limit:
            raise UploadError(413, f"File is larger than {max_mb:g} MB.")
    if buf.tell() == 0:
        raise UploadError(400, "The file is empty.")
    return buf.getvalue()


def save_limited(upload: UploadFile, dest: Path, max_mb: float) -> int:
    """Stream an upload to disk, stopping at the size limit."""
    limit = int(max_mb * 1024 * 1024)
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    try:
        with open(dest, "wb") as f:
            while chunk := upload.file.read(CHUNK):
                size += len(chunk)
                if size > limit:
                    raise UploadError(413, f"File is larger than {max_mb:g} MB.")
                f.write(chunk)
        if size == 0:
            raise UploadError(400, "The file is empty.")
    except UploadError:
        dest.unlink(missing_ok=True)
        raise
    return size


def open_image(data: bytes) -> Image.Image:
    """Decode, apply the EXIF orientation and convert to RGB. Raises UploadError for bad files."""
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Image.DecompressionBombError:
        raise UploadError(400, "Image has too many pixels.") from None
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise UploadError(400, "The file is not a readable image.") from None
    return img


def oriented_rgb(img: Image.Image, max_side: int) -> Image.Image:
    """Phone photos store rotation in EXIF; apply it so pixel coordinates match what people see.
    Then shrink to max_side, the same size limit used when preparing the training data."""
    out = ImageOps.exif_transpose(img).convert("RGB")
    if max(out.size) > max_side:
        out.thumbnail((max_side, max_side), Image.LANCZOS)
    return out


def _to_degrees(value) -> float:
    d, m, s = (float(v) for v in value)
    return d + m / 60 + s / 3600


def exif_location(img: Image.Image) -> tuple[float, float] | None:
    """GPS position from EXIF, or None. Never guessed: no EXIF GPS means no location."""
    try:
        gps = img.getexif().get_ifd(0x8825)
        if not gps or 2 not in gps or 4 not in gps:
            return None
        lat, lon = _to_degrees(gps[2]), _to_degrees(gps[4])
        if str(gps.get(1, "N")).upper().startswith("S"):
            lat = -lat
        if str(gps.get(3, "E")).upper().startswith("W"):
            lon = -lon
    except (KeyError, TypeError, ValueError, ZeroDivisionError, AttributeError):
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
        return None
    return round(lat, 6), round(lon, 6)


def new_media_dir(media_dir: Path, kind: str) -> tuple[Path, str]:
    """A fresh folder for one upload; returns (absolute path, path relative to media_dir)."""
    rel = f"{kind}s/{uuid.uuid4().hex}"
    path = media_dir / rel
    path.mkdir(parents=True, exist_ok=True)
    return path, rel


def remove_media(media_dir: Path, rel_paths: list[str | None]) -> None:
    folders = {Path(p).parent for p in rel_paths if p}
    for f in folders:
        target = (media_dir / f).resolve()
        if media_dir.resolve() in target.parents:  # never delete outside the media folder
            shutil.rmtree(target, ignore_errors=True)


def media_url(rel: str | None) -> str | None:
    return f"/media/{rel}" if rel else None
