from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image
from sqlalchemy.orm import Session

from app.api.deps import check_location, get_db, get_jobs, get_models, get_settings
from app.core.config import Settings
from app.models.report import Report
from app.schemas.report import ReportOut
from app.services import media, reports
from app.services.inference import ModelService
from app.services.video import VideoJobs, probe_video

router = APIRouter(prefix="/api/predict", tags=["predict"])


def parse_line(line: str | None) -> list[float] | None:
    if not line:
        return None
    try:
        vals = [float(v) for v in line.split(",")]
    except ValueError:
        raise HTTPException(422, "line must be four numbers x1,y1,x2,y2 between 0 and 1") from None
    if len(vals) != 4 or not all(0 <= v <= 1 for v in vals) or (vals[0] == vals[2] and vals[1] == vals[3]):
        raise HTTPException(422, "line must be four numbers x1,y1,x2,y2 between 0 and 1 (two different points)")
    return vals


@router.post("/image", response_model=ReportOut, status_code=201,
             summary="Analyse a photo: masks, item count, coverage, severity, recycling advice")
def predict_image(file: UploadFile = File(...), latitude: float | None = Form(None),
                  longitude: float | None = Form(None), db: Session = Depends(get_db),
                  settings: Settings = Depends(get_settings), models: ModelService = Depends(get_models)):
    location = check_location(latitude, longitude)
    media.check_extension(file.filename, media.IMAGE_EXTS, "image")
    if models.image_model is None:
        raise HTTPException(503, "The segmentation model is not loaded. See /api/health.")
    data = media.read_limited(file, settings.max_image_mb)
    report = reports.create_image_report(db, models, settings.media_dir, data, file.filename,
                                         settings.max_image_side, location)
    return reports.full(report)


@router.post("/video", response_model=ReportOut, status_code=202,
             summary="Upload a clip; it is tracked in the background. Poll GET /api/reports/{id} for the result")
def predict_video(file: UploadFile = File(...), line: str | None = Form(None, description="x1,y1,x2,y2 in 0..1"),
                  latitude: float | None = Form(None), longitude: float | None = Form(None),
                  db: Session = Depends(get_db), settings: Settings = Depends(get_settings),
                  models: ModelService = Depends(get_models), jobs: VideoJobs = Depends(get_jobs)):
    location = check_location(latitude, longitude)
    line_vals = parse_line(line)
    ext = media.check_extension(file.filename, media.VIDEO_EXTS, "video")
    if models.video_model is None:
        raise HTTPException(503, "No video model is loaded. See /api/health.")
    folder, rel = media.new_media_dir(settings.media_dir, "video")
    try:
        media.save_limited(file, folder / f"original{ext}", settings.max_video_mb)
        info = probe_video(folder / f"original{ext}")
        if info["seconds"] is not None and info["seconds"] > settings.max_video_seconds:
            raise media.UploadError(400, f"The video is {info['seconds']:.0f} s long; the limit is "
                                         f"{settings.max_video_seconds:g} s.")
    except media.UploadError:
        media.remove_media(settings.media_dir, [f"{rel}/x"])
        raise
    thumb = Image.fromarray(info["first_frame"][:, :, ::-1])
    thumb.thumbnail((640, 640))
    thumb.save(folder / "thumbnail.jpg", quality=85)
    report = Report(media_type="video", status="queued", original_filename=(file.filename or "")[:255] or None,
                    original_media_path=f"{rel}/original{ext}", width=info["width"], height=info["height"],
                    latitude=location[0] if location else None, longitude=location[1] if location else None,
                    location_source="manual" if location else None,
                    details={"thumbnail": f"{rel}/thumbnail.jpg",
                             "duration_s": round(info["seconds"], 2) if info["seconds"] else None})
    db.add(report)
    db.commit()
    db.refresh(report)
    jobs.submit(report.id, line_vals)
    return reports.full(report)

