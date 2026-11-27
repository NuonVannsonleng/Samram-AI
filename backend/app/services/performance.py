"""Measured experiment results for the Model Performance page.

Everything comes from the files the notebooks write to experiments/metrics and experiments/plots.
Nothing is hard-coded: a table or plot that has not been produced yet is simply absent.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

TABLES = {
    "dataset_statistics": "Dataset statistics per split and class",
    "classification_results": "Level 1 — classification results per run",
    "classification_per_class": "Level 1 — per-class precision / recall / F1",
    "detection_results": "Level 2 — detection results per run",
    "detection_per_class": "Level 2 — per-class AP",
    "detection_errors": "Level 2 — error analysis",
    "segmentation_errors": "Level 3 — error analysis (masks)",
    "segmentation_results": "Level 3 — segmentation results per run",
    "segmentation_per_class": "Level 3 — per-class mask AP",
    "coverage_summary": "Level 3 — coverage and severity vs ground truth",
    "tracking_results": "Level 4 — counting results per clip",
    "tracking_per_class": "Level 4 — per-class counts",
    "tracking_sensitivity": "Level 4 — sensitivity to min_track_frames",
    "tracking_speed": "Level 4 — processing speed",
}
PLOT_GROUPS = ("classification_curves", "confusion_matrices", "classification_examples", "detection_curves",
               "detection_examples", "segmentation_curves", "segmentation_examples", "coverage",
               "segmentation_overlays", "tracking")


def _value(v: str):
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f


def read_table(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = [{k: _value(v) for k, v in r.items()} for r in csv.DictReader(f)]
    return [r for r in rows if not str(r.get("run") or "").startswith("SMOKE")]


def collect(experiments_dir: Path, plots_url: str = "/files/plots") -> dict:
    metrics, plots = experiments_dir / "metrics", experiments_dir / "plots"
    tables = {}
    for name, title in TABLES.items():
        p = metrics / f"{name}.csv"
        if p.exists():
            tables[name] = {"title": title, "rows": read_table(p)}
    summary = None
    if (metrics / "dataset_summary.json").exists():
        summary = json.loads((metrics / "dataset_summary.json").read_text(encoding="utf-8"))

    groups: dict[str, list[dict]] = {}
    if plots.exists():
        top = [p for p in sorted(plots.glob("*.png"))]
        if top:
            groups["overview"] = top
        for g in PLOT_GROUPS:
            files = sorted((plots / g).glob("*.png")) if (plots / g).is_dir() else []
            if files:
                groups[g] = files
    plot_urls = {g: [{"name": f.stem, "url": f"{plots_url}/{f.relative_to(plots).as_posix()}"}
                     for f in files if "SMOKE" not in f.name] for g, files in groups.items()}
    return {"tables": tables, "dataset_summary": summary, "plots": plot_urls,
            "has_results": any(k != "dataset_statistics" for k in tables)}
