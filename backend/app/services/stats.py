"""Aggregated statistics, computed from the stored reports (so they always match the database)."""

from __future__ import annotations

from collections import Counter, defaultdict

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.models.report import Report
from app.services.reports import summary

NOTE = ("Reports are uploaded opportunistically by users. These numbers describe the submitted photos and "
        "videos only, not the cleanliness of Phnom Penh as a whole.")
HOTSPOT_CELL_DEG = 0.005   # ~550 m grid cells for grouping nearby reports


def compute(db: Session, recent_n: int = 8) -> dict:
    reports = db.scalars(select(Report).where(Report.status == "done")
                         .options(selectinload(Report.detections)).order_by(Report.created_at)).all()
    images = [r for r in reports if r.media_type == "image"]
    coverages = [r.coverage_percent for r in images if r.coverage_percent is not None]

    severity = Counter({"clean": 0, "moderate": 0, "dirty": 0})
    severity.update(r.litter_score for r in images if r.litter_score)
    classes = Counter(d.class_name for r in reports for d in r.detections)

    per_day: dict[str, dict] = defaultdict(lambda: {"reports": 0, "items": 0})
    for r in reports:
        day = r.created_at.date().isoformat()
        per_day[day]["reports"] += 1
        per_day[day]["items"] += r.item_count or 0

    cells: dict[tuple, list[Report]] = defaultdict(list)
    for r in reports:
        if r.latitude is not None and r.longitude is not None:
            cells[(round(r.latitude / HOTSPOT_CELL_DEG), round(r.longitude / HOTSPOT_CELL_DEG))].append(r)
    hotspots = []
    for rs in cells.values():
        cov = [r.coverage_percent for r in rs if r.coverage_percent is not None]
        hotspots.append({
            "latitude": round(sum(r.latitude for r in rs) / len(rs), 6),
            "longitude": round(sum(r.longitude for r in rs) / len(rs), 6),
            "reports": len(rs), "items": sum(r.item_count or 0 for r in rs),
            "average_coverage": round(sum(cov) / len(cov), 3) if cov else None,
            "dirty_reports": sum(1 for r in rs if r.litter_score == "dirty"),
            "report_ids": [r.id for r in rs],
        })
    hotspots.sort(key=lambda h: (-h["items"], -h["reports"]))

    return {
        "total_reports": len(reports),
        "image_reports": len(images),
        "video_reports": len(reports) - len(images),
        "total_items": sum(r.item_count or 0 for r in reports),
        "average_coverage": round(sum(coverages) / len(coverages), 3) if coverages else None,
        "located_reports": sum(1 for r in reports if r.latitude is not None),
        "severity_distribution": dict(severity),
        "class_distribution": dict(classes.most_common()),
        "reports_over_time": [{"date": d, **v} for d, v in sorted(per_day.items())],
        "hotspots": hotspots[:20],
        "recent": [summary(r) for r in reversed(reports[-recent_n:])],
        "note": NOTE,
    }
