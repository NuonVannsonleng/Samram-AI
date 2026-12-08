"""Unit tests for the live-detection helpers (no camera or model needed)."""

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import live_detect as ld  # noqa: E402


def test_parse_source():
    assert ld.parse_source("0") == 0
    assert ld.parse_source("1") == 1
    assert ld.parse_source("clip.mp4") == "clip.mp4"
    assert ld.parse_source("http://192.168.1.5:8080/video") == "http://192.168.1.5:8080/video"


def test_item_counted_once_after_min_frames():
    c = ld.LiveCounter(min_frames=3)
    c.update([(1, 0)])
    c.update([(1, 0)])
    assert c.total == 0              # seen twice: not yet counted (could be a flicker)
    for _ in range(100):
        c.update([(1, 0)])
    assert c.total == 1              # 102 frames, still one item
    assert c.unique_by_class() == Counter({0: 1})


def test_several_tracks_and_flicker():
    c = ld.LiveCounter(min_frames=3)
    for _ in range(5):
        c.update([(1, 0), (2, 3)])
    c.update([(9, 5)])               # one-frame false positive
    assert c.total == 2
    assert c.unique_by_class() == Counter({0: 1, 3: 1})


def test_majority_class_and_tie_break():
    c = ld.LiveCounter(min_frames=1)
    c.update([(1, 2)])
    c.update([(1, 4)])
    c.update([(1, 4)])
    assert c.track_class(1) == 4
    d = ld.LiveCounter(min_frames=1)
    d.update([(7, 5)])
    d.update([(7, 3)])
    assert d.track_class(7) == 3     # tie -> lower class id (deterministic)


def test_invalid_min_frames():
    with pytest.raises(ValueError):
        ld.LiveCounter(min_frames=0)


def test_display_names_use_class_config():
    names = ld.display_names({0: "plastic_bottle", 5: "glass", 99: "some_thing"})
    assert names[0] == "Plastic bottle"
    assert names[5] == "Glass"
    assert names[99] == "Some thing"
