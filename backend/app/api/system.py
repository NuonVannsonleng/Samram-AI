from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

import app.core.config  # noqa: F401
from app.api.deps import get_db, get_jobs, get_models, get_settings
from app.core.config import Settings
from app.schemas.report import Health
from app.services import performance
from app.services.classes import DISCLAIMER, classes
from app.services.inference import ModelService
from app.services.video import VideoJobs

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health", response_model=Health)
def health(db: Session = Depends(get_db), models: ModelService = Depends(get_models),
           jobs: VideoJobs = Depends(get_jobs)):
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:  # noqa: BLE001
        db_ok = False
    status = models.status()
    ok = db_ok and status.get("segmentation", {}).get("loaded", False)
    return {"status": "ok" if ok else "degraded", "database": db_ok, "models": status, "video_queue": jobs.pending}


@router.get("/classes", summary="The 8 waste classes with colours and recycling advice")
def get_classes():
    keep = ("id", "key", "name", "color", "description", "examples", "recyclability", "recommendation")
    return {"classes": [{k: (" ".join(str(c[k]).split()) if k == "recommendation" else c.get(k)) for k in keep}
                        for c in classes()],
            "disclaimer": DISCLAIMER}


@router.get("/config", summary="Settings the UI needs: upload limits, scoring thresholds")
def get_config(settings: Settings = Depends(get_settings)):
    import scoring

    return {"max_image_mb": settings.max_image_mb, "max_video_mb": settings.max_video_mb,
            "max_video_seconds": settings.max_video_seconds, "conf_threshold": settings.conf,
            "scoring": scoring.load_scoring_config()}


@router.get("/performance", summary="Measured experiment results from experiments/metrics and experiments/plots")
def get_performance(settings: Settings = Depends(get_settings)):
    return performance.collect(settings.experiments_dir)
