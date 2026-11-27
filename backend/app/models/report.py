"""Database tables. Units and coordinate conventions: see app/core/config.py."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def utcnow() -> datetime:
    """Naive UTC: SQLite has no time-zone type, so all stored times are UTC without tzinfo."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    media_type: Mapped[str] = mapped_column(String(10), index=True)            # image | video
    status: Mapped[str] = mapped_column(String(12), default="done", index=True)  # queued | processing | done | failed
    error: Mapped[str | None] = mapped_column(Text)
    original_filename: Mapped[str | None] = mapped_column(String(255))
    original_media_path: Mapped[str] = mapped_column(String(500))     # relative to media_dir
    annotated_media_path: Mapped[str | None] = mapped_column(String(500))
    width: Mapped[int | None] = mapped_column(Integer)                  # analysed image / video frame size, px
    height: Mapped[int | None] = mapped_column(Integer)

    latitude: Mapped[float | None] = mapped_column(Float)              # only after the user confirms it
    longitude: Mapped[float | None] = mapped_column(Float)
    location_source: Mapped[str | None] = mapped_column(String(10))    # exif | manual
    exif_latitude: Mapped[float | None] = mapped_column(Float)         # suggestion read from the photo
    exif_longitude: Mapped[float | None] = mapped_column(Float)

    litter_score: Mapped[str | None] = mapped_column(String(10), index=True)  # clean | moderate | dirty (images)
    coverage_percent: Mapped[float | None] = mapped_column(Float)
    coverage_method: Mapped[str | None] = mapped_column(String(10))     # mask | box
    item_count: Mapped[int | None] = mapped_column(Integer)            # images: detections; videos: unique tracks
    inference_time: Mapped[float | None] = mapped_column(Float)        # ms per image / per processed frame
    model_version: Mapped[str | None] = mapped_column(String(200))
    details: Mapped[dict | None] = mapped_column(JSON)                 # severity breakdown, video statistics
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)

    detections: Mapped[list["Detection"]] = relationship(
        back_populates="report", cascade="all, delete-orphan", passive_deletes=True, order_by="Detection.id")

    __table_args__ = (Index("ix_reports_location", "latitude", "longitude"),)


class Detection(Base):
    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    report_id: Mapped[int] = mapped_column(ForeignKey("reports.id", ondelete="CASCADE"), index=True)
    class_id: Mapped[int] = mapped_column(Integer)
    class_name: Mapped[str] = mapped_column(String(40), index=True)    # class key from configs/classes.yaml
    confidence: Mapped[float] = mapped_column(Float)                   # video: mean over the track
    bbox_x: Mapped[float] = mapped_column(Float)                       # top-left x, px
    bbox_y: Mapped[float] = mapped_column(Float)                       # top-left y, px
    bbox_width: Mapped[float] = mapped_column(Float)
    bbox_height: Mapped[float] = mapped_column(Float)
    mask_area: Mapped[int | None] = mapped_column(Integer)             # px; null for box-only models / videos
    polygon: Mapped[list | None] = mapped_column(JSON)                 # [[x, y], ...] px, outer contour
    tracking_id: Mapped[int | None] = mapped_column(Integer)           # videos only
    frames_seen: Mapped[int | None] = mapped_column(Integer)           # videos only

    report: Mapped[Report] = relationship(back_populates="detections")
