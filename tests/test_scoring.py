"""Unit tests for coverage and severity scoring.  Run:  python -m pytest tests -q"""

import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scoring import (  # noqa: E402
    coverage_percent,
    load_scoring_config,
    rasterize_boxes,
    rasterize_polygons,
    severity,
    union_mask,
)

CFG = load_scoring_config()
ORIGINAL = {**deepcopy(CFG), "rule": "original"}


def level(cov, n, cfg=CFG):
    return severity(cov, n, cfg)["level"]


# ---------------------------------------------------------------- config

def test_config_thresholds_match_documented_values():
    assert CFG["rule"] == "max_of_two"
    assert CFG["coverage_percent"] == {"moderate_from": 2.0, "dirty_from": 10.0}
    assert CFG["object_count"] == {"moderate_from": 3, "dirty_from": 10}


# ---------------------------------------------------------------- coverage boundaries

@pytest.mark.parametrize("cov, expected", [
    (0.0, "clean"), (1.999, "clean"), (2.0, "moderate"), (9.999, "moderate"), (10.0, "dirty"), (100.0, "dirty"),
])
def test_coverage_levels_with_no_objects_counted(cov, expected):
    assert severity(cov, 0, CFG)["coverage_level"] == expected
    assert level(cov, 0) == expected


@pytest.mark.parametrize("n, expected", [
    (0, "clean"), (2, "clean"), (3, "moderate"), (9, "moderate"), (10, "dirty"), (250, "dirty"),
])
def test_count_levels_with_zero_coverage(n, expected):
    assert severity(0.0, n, CFG)["count_level"] == expected
    assert level(0.0, n) == expected


# ---------------------------------------------------------------- combined rule

@pytest.mark.parametrize("cov, n, expected", [
    (1.0, 2, "clean"),
    (1.0, 3, "moderate"),      # count raises it
    (5.0, 1, "moderate"),      # coverage raises it
    (30.0, 2, "dirty"),        # large item(s): coverage decides
    (0.5, 12, "dirty"),        # many tiny items (cigarette butts): count decides
    (9.9, 9, "moderate"),
    (10.0, 9, "dirty"),
])
def test_max_of_two_takes_the_worse_level(cov, n, expected):
    assert level(cov, n) == expected


def test_original_rule_underrates_high_coverage_with_few_items():
    # The documented weakness of the first proposal: 30% coverage, 2 objects -> Moderate.
    assert level(30.0, 2, ORIGINAL) == "moderate"
    assert level(30.0, 2, CFG) == "dirty"


@pytest.mark.parametrize("cov, n, expected", [
    (1.0, 2, "clean"), (2.0, 2, "moderate"), (1.0, 3, "moderate"), (10.0, 10, "dirty"), (9.0, 50, "moderate"),
])
def test_original_rule_boundaries(cov, n, expected):
    assert level(cov, n, ORIGINAL) == expected


def test_result_fields():
    r = severity(4.25, 3, CFG)
    assert r == {"level": "moderate", "level_index": 1, "coverage_level": "moderate", "count_level": "moderate",
                 "coverage_percent": 4.25, "count": 3, "rule": "max_of_two"}


# ---------------------------------------------------------------- invalid input

@pytest.mark.parametrize("cov, n", [(-0.1, 0), (100.1, 0), (float("nan"), 0), (None, 0), (1.0, -1), (1.0, 2.5),
                                    (1.0, True), (True, 1), ("5", 1)])
def test_invalid_inputs_raise(cov, n):
    with pytest.raises((ValueError, TypeError)):
        severity(cov, n, CFG)


def test_unknown_rule_raises():
    with pytest.raises(ValueError):
        severity(1.0, 1, {**CFG, "rule": "average"})


# ---------------------------------------------------------------- masks

def test_overlapping_masks_are_not_double_counted():
    a = np.zeros((10, 10), bool)
    b = np.zeros((10, 10), bool)
    a[0:5, 0:5] = True   # 25 px
    b[3:8, 3:8] = True   # 25 px, 4 px overlap
    assert coverage_percent([a, b]) == pytest.approx(46.0)


def test_empty_image_has_zero_coverage():
    assert coverage_percent([], shape=(480, 640)) == 0.0


def test_full_mask_is_100_percent():
    assert coverage_percent([np.ones((4, 6), bool)]) == 100.0


def test_mask_shape_mismatch_raises():
    with pytest.raises(ValueError):
        union_mask([np.zeros((4, 4), bool), np.zeros((4, 5), bool)])
    with pytest.raises(ValueError):
        coverage_percent([np.zeros((4, 4), bool)], shape=(8, 8))


def test_no_masks_and_no_shape_raises():
    with pytest.raises(ValueError):
        coverage_percent([])


def test_polygon_rasterisation_area_is_exact():
    m = rasterize_polygons([[(10, 10), (30, 10), (30, 30), (10, 30)]], 100, 100)
    assert m.shape == (100, 100)
    assert m.sum() == 400  # 20 x 20, no boundary inflation


def test_square_polygon_and_box_give_the_same_pixels():
    poly = rasterize_polygons([[(12.3, 4.7), (40.2, 4.7), (40.2, 19.6), (12.3, 19.6)]], 64, 32)
    box = rasterize_boxes([(12.3, 4.7, 40.2, 19.6)], 64, 32)
    assert (poly == box).all()


def test_tiny_object_area_is_not_inflated():
    # 10 x 3 px object, e.g. a cigarette butt
    m = rasterize_polygons([[(100, 50), (110, 50), (110, 53), (100, 53)]], 200, 100)
    assert m.sum() == 30


def test_polygon_partly_outside_image_is_clipped():
    m = rasterize_polygons([[(-10, -10), (10, -10), (10, 10), (-10, 10)]], 50, 50)
    assert m.sum() == 100


def test_box_union_is_at_least_mask_union():
    poly = [(10, 10), (30, 10), (10, 30)]  # triangle inside the box 10..30
    mask = rasterize_polygons([poly], 50, 50)
    box = rasterize_boxes([(10, 10, 30, 30)], 50, 50)
    assert box.sum() >= mask.sum()
    assert box[mask].all()


def test_boxes_are_clipped_to_the_image():
    m = rasterize_boxes([(-5, -5, 5, 5), (45, 45, 60, 60)], 50, 50)
    assert m.sum() == 25 + 25
