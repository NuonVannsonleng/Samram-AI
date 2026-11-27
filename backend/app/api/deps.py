from __future__ import annotations

from collections.abc import Iterator

from fastapi import HTTPException, Request
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.services.inference import ModelService
from app.services.video import VideoJobs


def get_db(request: Request) -> Iterator[Session]:
    with request.app.state.session_factory() as db:
        yield db


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_models(request: Request) -> ModelService:
    return request.app.state.models


def get_jobs(request: Request) -> VideoJobs:
    return request.app.state.jobs


def check_location(latitude: float | None, longitude: float | None) -> tuple[float, float] | None:
    if latitude is None and longitude is None:
        return None
    if latitude is None or longitude is None:
        raise HTTPException(422, "Give both latitude and longitude, or neither.")
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise HTTPException(422, "Latitude must be -90..90 and longitude -180..180.")
    return latitude, longitude
