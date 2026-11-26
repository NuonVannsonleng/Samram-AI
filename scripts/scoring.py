"""Litter coverage and severity scoring (shared by evaluation and the backend).

coverage_percent(masks)          union of boolean masks / image pixels x 100
rasterize_polygons(polys, w, h)  pixel-coordinate polygons -> one boolean mask (their union)
severity(coverage, count)        {'level': 'clean'|'moderate'|'dirty', ...} using configs/scoring.yaml
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

LEVELS = ("clean", "moderate", "dirty")


def load_scoring_config() -> dict:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import load_yaml

    return load_yaml("scoring.yaml")


# ------------------------------------------------------------ coverage

def union_mask(masks: Iterable[np.ndarray], shape: tuple[int, int] | None = None) -> np.ndarray:
    """Logical OR of masks, so pixels covered by overlapping objects count once."""
    union = None
    for m in masks:
        m = np.asarray(m).astype(bool)
        if m.ndim != 2:
            raise ValueError(f"mask must be 2-D, got shape {m.shape}")
        if union is None:
            union = m.copy()
        elif m.shape != union.shape:
            raise ValueError(f"mask shapes differ: {m.shape} vs {union.shape}")
        else:
            union |= m
    if union is None:
        if shape is None:
            raise ValueError("no masks and no image shape given")
        return np.zeros(shape, dtype=bool)
    if shape is not None and union.shape != tuple(shape):
        raise ValueError(f"masks are {union.shape}, image is {tuple(shape)}: align masks to the original image first")
    return union


def coverage_percent(masks: Iterable[np.ndarray], shape: tuple[int, int] | None = None) -> float:
    u = union_mask(masks, shape)
    return float(u.sum()) / u.size * 100.0


# Pixel convention for both rasterisers: pixel (col i, row j) covers [i, i+1) x [j, j+1) and is
# inside a shape when its centre (i + 0.5, j + 0.5) is. This keeps areas exact (a 20x20 square is
# 400 px) — drawing libraries that also paint boundary pixels inflate tiny objects a lot.

def _first_center_index(v: float) -> int:
    return int(math.ceil(v - 0.5))


def rasterize_polygons(polygons: Iterable[Sequence[Sequence[float]]], width: int, height: int) -> np.ndarray:
    """Union of polygons given in pixel coordinates [(x, y), ...] as a (height, width) boolean mask."""
    from matplotlib.path import Path as MplPath

    m = np.zeros((height, width), dtype=bool)
    for poly in polygons:
        pts = np.asarray(poly, dtype=float).reshape(-1, 2)
        if len(pts) < 3:
            continue
        c1 = max(0, _first_center_index(pts[:, 0].min()))
        c2 = min(width, _first_center_index(pts[:, 0].max()) + 1)
        r1 = max(0, _first_center_index(pts[:, 1].min()))
        r2 = min(height, _first_center_index(pts[:, 1].max()) + 1)
        if c2 <= c1 or r2 <= r1:
            continue
        xs, ys = np.meshgrid(np.arange(c1, c2) + 0.5, np.arange(r1, r2) + 0.5)
        inside = MplPath(pts).contains_points(np.column_stack([xs.ravel(), ys.ravel()]))
        m[r1:r2, c1:c2] |= inside.reshape(r2 - r1, c2 - c1)
    return m


def rasterize_boxes(boxes: Iterable[Sequence[float]], width: int, height: int) -> np.ndarray:
    """Union of xyxy boxes (pixels) as a boolean mask — the bounding-box estimate of coverage."""
    m = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        c1, r1 = max(0, _first_center_index(x1)), max(0, _first_center_index(y1))
        c2, r2 = min(width, _first_center_index(x2)), min(height, _first_center_index(y2))
        if c2 > c1 and r2 > r1:
            m[r1:r2, c1:c2] = True
    return m


# ------------------------------------------------------------ severity

def _level(value: float, moderate_from: float, dirty_from: float) -> int:
    if value >= dirty_from:
        return 2
    if value >= moderate_from:
        return 1
    return 0


def severity(coverage: float, count: int, cfg: dict | None = None) -> dict:
    """Severity for one image. Thresholds and rule come from configs/scoring.yaml."""
    cfg = cfg or load_scoring_config()
    if not isinstance(coverage, (int, float, np.integer, np.floating)) or isinstance(coverage, bool) \
            or not math.isfinite(float(coverage)):
        raise ValueError(f"coverage must be a finite number, got {coverage!r}")
    if not 0.0 <= float(coverage) <= 100.0:
        raise ValueError(f"coverage must be between 0 and 100 percent, got {coverage}")
    if not isinstance(count, (int, float, np.integer, np.floating)) or isinstance(count, bool) \
            or not math.isfinite(float(count)) or int(count) != count or count < 0:
        raise ValueError(f"count must be a non-negative integer, got {count!r}")
    coverage, count = float(coverage), int(count)

    cc, oc = cfg["coverage_percent"], cfg["object_count"]
    cov_level = _level(coverage, cc["moderate_from"], cc["dirty_from"])
    cnt_level = _level(count, oc["moderate_from"], oc["dirty_from"])
    rule = cfg.get("rule", "max_of_two")
    if rule == "max_of_two":
        level = max(cov_level, cnt_level)
    elif rule == "original":
        if coverage < cc["moderate_from"] and count < oc["moderate_from"]:
            level = 0
        elif coverage < cc["dirty_from"] or count < oc["dirty_from"]:
            level = 1
        else:
            level = 2
    else:
        raise ValueError(f"unknown scoring rule {rule!r}")
    return {
        "level": LEVELS[level],
        "level_index": level,
        "coverage_level": LEVELS[cov_level],
        "count_level": LEVELS[cnt_level],
        "coverage_percent": round(coverage, 3),
        "count": count,
        "rule": rule,
    }
