"""Samram AI API.

Run from the repository root:
    uvicorn app.main:app --app-dir backend --reload
Interactive docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api import predict, reports, system
from app.core.config import Settings, get_settings
from app.core.database import Base, make_engine, make_session_factory
from app.models import report as _models  # noqa: F401  (registers the tables)
from app.services.inference import ModelService
from app.services.media import UploadError
from app.services.video import VideoJobs


def create_app(settings: Settings | None = None, models: ModelService | None = None) -> FastAPI:
    settings = settings or get_settings()
    engine = make_engine(settings.database_url)
    Base.metadata.create_all(engine)
    session_factory = make_session_factory(engine)
    preloaded = models is not None
    models = models or ModelService(settings)
    jobs = VideoJobs(session_factory, models, settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not preloaded:
            models.load()  # once, not per request
        jobs.recover()
        yield
        jobs.shutdown()

    app = FastAPI(title="Samram AI API", version="1.0.0", lifespan=lifespan,
                  description="Litter detection, segmentation, coverage scoring and video counting.")
    app.state.settings, app.state.session_factory, app.state.models, app.state.jobs = \
        settings, session_factory, models, jobs

    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"],
                       allow_headers=["*"])

    @app.exception_handler(UploadError)
    async def upload_error(_: Request, exc: UploadError):
        return JSONResponse(status_code=exc.status, content={"detail": exc.message})

    app.include_router(system.router)
    app.include_router(predict.router)
    app.include_router(reports.router)

    settings.media_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/media", StaticFiles(directory=settings.media_dir), name="media")
    app.mount("/files/plots", StaticFiles(directory=settings.experiments_dir / "plots", check_dir=False), name="plots")
    return app


app = create_app()
