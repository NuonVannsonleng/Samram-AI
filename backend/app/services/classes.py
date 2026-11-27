"""Class names, colours and recycling advice from configs/classes.yaml (single source of truth)."""

from __future__ import annotations

from functools import lru_cache

import app.core.config  # noqa: F401  (puts scripts/ on sys.path)
from common import load_classes

DISCLAIMER = ("Recycling advice is general guidance. What is accepted in Phnom Penh depends on local "
              "collectors and buyers and has not been verified for this project.")


@lru_cache
def classes() -> list[dict]:
    return load_classes()


@lru_cache
def by_key() -> dict[str, dict]:
    return {c["key"]: c for c in classes()}


def class_info(key: str, class_id: int | None = None) -> dict:
    """Class entry by key; unknown keys (e.g. a model trained on other classes) get a neutral entry."""
    c = by_key().get(key)
    if c is not None:
        return c
    return {"id": class_id, "key": key, "name": key.replace("_", " ").capitalize(), "color": "#7F7F7F",
            "recyclability": "unknown", "recommendation": "No recycling guidance for this class."}


def recycling(key: str) -> dict:
    c = class_info(key)
    return {"recyclability": str(c["recyclability"]), "recommendation": " ".join(str(c["recommendation"]).split())}
