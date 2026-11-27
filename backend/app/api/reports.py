from __future__ import annotations

from datetime import date
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_settings
from app.core.config import Settings
from app.schemas.report import LocationUpdate, ReportList, ReportOut, Stats
from app.services import reports, stats

router = APIRouter(prefix="/api", tags=["reports"])


@router.get("/reports", response_model=ReportList)
def list_reports(media_type: Literal["image", "video"] | None = None,
                 severity: Literal["clean", "moderate", "dirty"] | None = None,
                 class_name: str | None = None, date_from: date | None = None, date_to: date | None = None,
                 has_location: bool | None = None,
                 status: Literal["queued", "processing", "done", "failed"] | None = None,
                 limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
                 db: Session = Depends(get_db)):
    if date_from and date_to and date_from > date_to:
        raise HTTPException(422, "date_from is after date_to")
    q = reports.filtered(media_type, severity, class_name, date_from, date_to, has_location, status)
    total, rows = reports.list_reports(db, q, limit, offset)
    return ReportList(total=total, items=[reports.summary(r) for r in rows])


def _get_or_404(db: Session, report_id: int):
    r = reports.get(db, report_id)
    if r is None:
        raise HTTPException(404, f"Report {report_id} not found")
    return r


@router.get("/reports/{report_id}", response_model=ReportOut)
def get_report(report_id: int, db: Session = Depends(get_db)):
    return reports.full(_get_or_404(db, report_id))


@router.patch("/reports/{report_id}/location", response_model=ReportOut,
              summary="Save a location the user confirmed (from EXIF or picked on the map), or remove it")
def set_location(report_id: int, body: LocationUpdate, db: Session = Depends(get_db)):
    r = _get_or_404(db, report_id)
    r.latitude, r.longitude = body.latitude, body.longitude
    r.location_source = body.source if body.latitude is not None else None
    db.commit()
    return reports.full(reports.get(db, report_id))


@router.delete("/reports/{report_id}", status_code=204)
def delete_report(report_id: int, db: Session = Depends(get_db), settings: Settings = Depends(get_settings)):
    r = _get_or_404(db, report_id)
    if r.status in ("queued", "processing"):
        raise HTTPException(409, "This video is still being processed; delete it when it has finished.")
    reports.delete(db, r, settings.media_dir)
    return Response(status_code=204)


@router.get("/stats", response_model=Stats)
def get_stats(db: Session = Depends(get_db)):
    return stats.compute(db)
