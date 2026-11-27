"""API request/response models. Units: see app/core/config.py."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class BBox(BaseModel):
    x: float = Field(description="top-left x, px")
    y: float = Field(description="top-left y, px")
    width: float
    height: float


class Recycling(BaseModel):
    recyclability: str
    recommendation: str


class DetectionOut(BaseModel):
    id: int
    class_id: int
    class_name: str
    display_name: str
    confidence: float
    bbox: BBox
    mask_area: int | None = None
    polygon: list[list[float]] | None = None
    tracking_id: int | None = None
    frames_seen: int | None = None
    recycling: Recycling


class Location(BaseModel):
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)


class ReportSummary(BaseModel):
    id: int
    media_type: Literal["image", "video"]
    status: str
    original_url: str
    annotated_url: str | None = None
    thumbnail_url: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    location_source: str | None = None
    litter_score: str | None = None
    coverage_percent: float | None = None
    item_count: int | None = None
    class_counts: dict[str, int] = {}
    created_at: datetime


class ReportOut(ReportSummary):
    original_filename: str | None = None
    error: str | None = None
    width: int | None = None
    height: int | None = None
    suggested_location: Location | None = Field(None, description="read from photo EXIF; not saved until confirmed")
    coverage_method: str | None = None
    inference_time: float | None = Field(None, description="ms per image, or per processed frame for videos")
    model_version: str | None = None
    details: dict | None = None
    detections: list[DetectionOut] = []


class ReportList(BaseModel):
    total: int
    items: list[ReportSummary]


class LocationUpdate(BaseModel):
    latitude: float | None = Field(None, ge=-90, le=90)
    longitude: float | None = Field(None, ge=-180, le=180)
    source: Literal["exif", "manual"] = "manual"

    @model_validator(mode="after")
    def both_or_neither(self):
        if (self.latitude is None) != (self.longitude is None):
            raise ValueError("give both latitude and longitude, or neither to remove the location")
        return self


class ModelStatus(BaseModel):
    loaded: bool
    version: str | None = None
    task: str | None = None
    path: str | None = None
    error: str | None = None


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    models: dict[str, ModelStatus]
    video_queue: int


class Stats(BaseModel):
    total_reports: int
    image_reports: int
    video_reports: int
    total_items: int
    average_coverage: float | None
    located_reports: int
    severity_distribution: dict[str, int]
    class_distribution: dict[str, int]
    reports_over_time: list[dict]
    hotspots: list[dict]
    recent: list[ReportSummary]
    note: str
