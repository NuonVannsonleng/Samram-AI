"""Creating, reading, filtering and deleting reports."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, time, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session, selectinload

import app.core.config  # noqa: F401
import scoring
from app.models.report import Detection, Report
from app.schemas.report import BBox, DetectionOut, Location, Recycling, ReportOut, ReportSummary
from app.services import media
from app.services.annotate import annotate
from app.services.classes import class_info, recycling
from app.services.inference import ImageResult, ModelService


# ------------------------------------------------------------ create

def create_image_report(db: Session, models: ModelService, media_dir: Path, data: bytes, filename: str | None,
                        max_side: int, location: tuple[float, float] | None) -> Report:
    raw = media.open_image(data)
    exif_loc = media.exif_location(raw)
    img = media.oriented_rgb(raw, max_side)
    rgb = np.asarray(img)
    result: ImageResult = models.predict_image(rgb)

    folder, rel = media.new_media_dir(media_dir, "image")
    img.save(folder / "original.jpg", quality=95)
    Image.fromarray(annotate(rgb, result.detections)).save(folder / "annotated.jpg", quality=90)

    sev = scoring.severity(result.coverage_percent, len(result.detections))
    report = Report(
        media_type="image", status="done", original_filename=(filename or "")[:255] or None,
        original_media_path=f"{rel}/original.jpg", annotated_media_path=f"{rel}/annotated.jpg",
        width=img.width, height=img.height,
        latitude=location[0] if location else None, longitude=location[1] if location else None,
        location_source="manual" if location else None,
        exif_latitude=exif_loc[0] if exif_loc else None, exif_longitude=exif_loc[1] if exif_loc else None,
        litter_score=sev["level"], coverage_percent=result.coverage_percent, coverage_method=result.coverage_method,
        item_count=len(result.detections), inference_time=result.inference_ms, model_version=models.image_version,
        details={"severity": sev, "conf_threshold": models.settings.conf},
    )
    for d in result.detections:
        x1, y1, x2, y2 = d.box
        report.detections.append(Detection(
            class_id=d.class_id, class_name=d.class_name, confidence=round(d.confidence, 4),
            bbox_x=round(x1, 1), bbox_y=round(y1, 1), bbox_width=round(x2 - x1, 1), bbox_height=round(y2 - y1, 1),
            mask_area=int(d.mask.sum()) if d.mask is not None else None, polygon=d.polygon))
    db.add(report)
    db.commit()
    db.refresh(report)
    return report


# ------------------------------------------------------------ serialise

def _class_counts(r: Report) -> dict[str, int]:
    return dict(Counter(d.class_name for d in r.detections))


def summary(r: Report) -> ReportSummary:
    thumb = r.annotated_media_path if r.media_type == "image" else (r.details or {}).get("thumbnail")
    return ReportSummary(
        id=r.id, media_type=r.media_type, status=r.status, original_url=media.media_url(r.original_media_path),
        annotated_url=media.media_url(r.annotated_media_path), thumbnail_url=media.media_url(thumb),
        latitude=r.latitude, longitude=r.longitude, location_source=r.location_source, litter_score=r.litter_score,
        coverage_percent=r.coverage_percent, item_count=r.item_count, class_counts=_class_counts(r),
        created_at=r.created_at if r.created_at.tzinfo else r.created_at.replace(tzinfo=timezone.utc))


def detection_out(d: Detection) -> DetectionOut:
    info = class_info(d.class_name, d.class_id)
    return DetectionOut(
        id=d.id, class_id=d.class_id, class_name=d.class_name, display_name=info["name"], confidence=d.confidence,
        bbox=BBox(x=d.bbox_x, y=d.bbox_y, width=d.bbox_width, height=d.bbox_height), mask_area=d.mask_area,
        polygon=d.polygon, tracking_id=d.tracking_id, frames_seen=d.frames_seen,
        recycling=Recycling(**recycling(d.class_name)))


def full(r: Report) -> ReportOut:
    s = summary(r)
    suggested = (Location(latitude=r.exif_latitude, longitude=r.exif_longitude)
                 if r.exif_latitude is not None and r.exif_longitude is not None else None)
    return ReportOut(**s.model_dump(), original_filename=r.original_filename, error=r.error, width=r.width,
                     height=r.height, suggested_location=suggested, coverage_method=r.coverage_method,
                     inference_time=r.inference_time, model_version=r.model_version, details=r.details,
                     detections=[detection_out(d) for d in r.detections])


# ------------------------------------------------------------ query

def filtered(media_type: str | None = None, severity: str | None = None, class_name: str | None = None,
             date_from=None, date_to=None, has_location: bool | None = None, status: str | None = None) -> Select:
    q = select(Report)
    if media_type:
        q = q.where(Report.media_type == media_type)
    if severity:
        q = q.where(Report.litter_score == severity)
    if status:
        q = q.where(Report.status == status)
    if class_name:
        q = q.where(Report.id.in_(select(Detection.report_id).where(Detection.class_name == class_name)))
    if date_from:
        q = q.where(Report.created_at >= datetime.combine(date_from, time.min))
    if date_to:
        q = q.where(Report.created_at <= datetime.combine(date_to, time.max))
    if has_location is True:
        q = q.where(Report.latitude.is_not(None))
    elif has_location is False:
        q = q.where(Report.latitude.is_(None))
    return q


def list_reports(db: Session, q: Select, limit: int, offset: int) -> tuple[int, list[Report]]:
    total = db.scalar(select(func.count()).select_from(q.subquery()))
    rows = db.scalars(q.options(selectinload(Report.detections))
                      .order_by(Report.created_at.desc(), Report.id.desc()).limit(limit).offset(offset)).all()
    return total, list(rows)


def get(db: Session, report_id: int) -> Report | None:
    return db.scalar(select(Report).options(selectinload(Report.detections)).where(Report.id == report_id))


def delete(db: Session, report: Report, media_dir: Path) -> None:
    paths = [report.original_media_path, report.annotated_media_path]
    db.delete(report)
    db.commit()
    media.remove_media(media_dir, paths)
