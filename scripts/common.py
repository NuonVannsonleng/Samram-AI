"""Shared helpers: config loading, seeding, experiment IDs, paths."""

from __future__ import annotations

import os
import random
import re
from datetime import date
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")
RECYCLABILITY_LEVELS = {"usually", "sometimes", "rarely", "no"}


def load_yaml(name: str) -> dict[str, Any]:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_classes() -> list[dict[str, Any]]:
    classes = load_yaml("classes.yaml")["classes"]
    validate_classes(classes)
    return classes


def validate_classes(classes: list[dict[str, Any]]) -> None:
    ids = [c["id"] for c in classes]
    if ids != list(range(len(classes))):
        raise ValueError(f"Class IDs must be 0..{len(classes) - 1} in order, got {ids}")
    keys = [c["key"] for c in classes]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate class keys: {keys}")
    required = {"id", "key", "name", "color", "description", "recyclability", "recommendation"}
    for c in classes:
        missing = required - c.keys()
        if missing:
            raise ValueError(f"Class {c.get('id')} is missing {sorted(missing)}")
        if not HEX_COLOR.match(str(c["color"])):
            raise ValueError(f"Class {c['id']} has invalid colour {c['color']!r}")
        if str(c["recyclability"]) not in RECYCLABILITY_LEVELS:
            raise ValueError(f"Class {c['id']} has invalid recyclability {c['recyclability']!r}")


def class_names() -> dict[int, str]:
    """Mapping in the form Ultralytics data.yaml expects."""
    return {c["id"]: c["key"] for c in load_classes()}


def in_colab() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("google.colab") is not None
    except ModuleNotFoundError:
        return False


def set_seed(seed: int | None = None, deterministic: bool = False) -> int:
    """Seed Python, NumPy and PyTorch. Full determinism slows GPU training, so it is opt-in."""
    if seed is None:
        seed = load_yaml("training.yaml")["seed"]
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    return seed


def make_experiment_id(exp_id: str, model: str, data: str, imgsz: int | str, on: date | None = None) -> str:
    """e.g. make_experiment_id('D1', 'yolov8n', 'taco', 640) -> 'D1_yolov8n_taco_640_20261203'."""
    stamp = (on or date.today()).strftime("%Y%m%d")
    model = Path(str(model)).stem
    return f"{exp_id}_{model}_{data}_{imgsz}_{stamp}"


def paths() -> dict[str, Path]:
    """Persistent output locations: Google Drive in Colab, the repo folders locally."""
    if in_colab():
        cfg = load_yaml("training.yaml")["paths"]
        return {
            "data": Path(cfg["drive_data"]),
            "models": Path(cfg["drive_models"]),
            "experiments": Path(cfg["drive_experiments"]),
            "local_data": Path(cfg["colab_local_data"]),
        }
    return {
        "data": REPO_ROOT / "data",
        "models": REPO_ROOT / "models",
        "experiments": REPO_ROOT / "experiments",
        "local_data": REPO_ROOT / "data",
    }
