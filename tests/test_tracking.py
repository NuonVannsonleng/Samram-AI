"""Unit tests for the Level 4 counting logic (no model or video needed)."""

import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tracking as tr  # noqa: E402


def rec(frame, tid, cls, conf=0.9, cx=50.0, cy=50.0, half=5.0):
    return {"frame": frame, "track_id": tid, "cls": cls, "conf": conf,
            "x1": cx - half, "y1": cy - half, "x2": cx + half, "y2": cy + half}


# ---------------------------------------------------------------- summarize / count

def test_summarize_groups_by_id_and_orders_frames():
    t = tr.summarize_tracks([rec(3, 1, 0), rec(1, 1, 0), rec(2, 2, 1)])
    assert set(t) == {1, 2}
    assert t[1]["frames"] == 2 and t[1]["first_frame"] == 1 and t[1]["last_frame"] == 3
    assert t[2]["frames"] == 1


def test_majority_class_vote():
    t = tr.summarize_tracks([rec(1, 1, 0), rec(2, 1, 2), rec(3, 1, 2)])
    assert t[1]["cls"] == 2


def test_majority_tie_goes_to_higher_confidence_then_lower_id():
    t = tr.summarize_tracks([rec(1, 1, 0, conf=0.3), rec(2, 1, 4, conf=0.8)])
    assert t[1]["cls"] == 4
    t = tr.summarize_tracks([rec(1, 1, 5, conf=0.5), rec(2, 1, 3, conf=0.5)])
    assert t[1]["cls"] == 3


def test_path_uses_box_centres():
    t = tr.summarize_tracks([rec(1, 7, 0, cx=10, cy=20), rec(2, 7, 0, cx=30, cy=40)])
    assert t[7]["path"] == [(10.0, 20.0), (30.0, 40.0)]


def test_min_frames_filter_removes_short_tracks():
    records = [rec(f, 1, 0) for f in range(5)] + [rec(0, 2, 0), rec(1, 2, 0)] + [rec(3, 3, 1)]
    t = tr.summarize_tracks(records)
    assert set(tr.counted_tracks(t, 1)) == {1, 2, 3}
    assert set(tr.counted_tracks(t, 2)) == {1, 2}
    assert set(tr.counted_tracks(t, 3)) == {1}
    with pytest.raises(ValueError):
        tr.counted_tracks(t, 0)


def test_same_object_in_many_frames_is_counted_once():
    """The core idea of Level 4: one bottle in 300 frames is 1 object, not 300."""
    records = [rec(f, 1, 0, cx=10 + f) for f in range(300)]
    kept = tr.counted_tracks(tr.summarize_tracks(records), 3)
    assert tr.count_by_class(kept) == Counter({0: 1})
    stats = tr.frame_count_stats([Counter({0: 1})] * 300)
    assert stats["frame_sum"] == 300 and stats["frame_max"] == 1


def test_count_by_class():
    t = tr.summarize_tracks([rec(1, 1, 0), rec(1, 2, 0), rec(1, 3, 5)])
    assert tr.count_by_class(t) == Counter({0: 2, 5: 1})


# ---------------------------------------------------------------- frame baselines

def test_frame_count_stats():
    frames = [Counter({0: 2, 1: 1}), Counter({0: 1}), Counter()]
    s = tr.frame_count_stats(frames)
    assert s["frame_sum"] == 4 and s["frame_max"] == 3
    assert s["frame_mean"] == pytest.approx(4 / 3)
    assert s["per_class_sum"] == Counter({0: 3, 1: 1})
    assert s["per_class_max"] == Counter({0: 2, 1: 1})


def test_frame_count_stats_empty():
    s = tr.frame_count_stats([])
    assert s["frame_sum"] == 0 and s["frame_max"] == 0 and s["frame_mean"] == 0.0


# ---------------------------------------------------------------- line crossing

H_LINE = (0.0, 100.0, 200.0, 100.0)  # horizontal line y = 100, x from 0 to 200


def track(points, tid=1):
    return {tid: {"path": points}}


def test_crossing_downwards_and_upwards():
    a, b = (0, 100), (200, 100)
    down = tr.segment_crosses_line((50, 90), (50, 110), a, b)
    up = tr.segment_crosses_line((50, 110), (50, 90), a, b)
    assert down != 0 and up != 0 and down == -up


def test_direction_convention_matches_the_documentation():
    # line drawn left -> right: moving down the image is "positive"
    assert tr.segment_crosses_line((5, 0), (5, 10), (0, 5), (10, 5)) == 1
    # line drawn top -> bottom: moving left is "positive"
    assert tr.segment_crosses_line((10, 5), (0, 5), (5, 0), (5, 10)) == 1


def test_no_crossing_when_staying_on_one_side():
    assert tr.segment_crosses_line((50, 10), (60, 90), (0, 100), (200, 100)) == 0


def test_no_crossing_outside_the_segment():
    # crosses y = 100 at x = 300, beyond the line's end at x = 200
    assert tr.segment_crosses_line((300, 90), (300, 110), (0, 100), (200, 100)) == 0


def test_crossing_at_segment_end_point_counts():
    assert tr.segment_crosses_line((200, 90), (200, 110), (0, 100), (200, 100)) != 0


def test_touching_the_line_and_returning_is_not_a_crossing():
    # A point exactly on the line belongs to the positive side (y > 100 here), so coming from
    # that side, touching the line and going back never changes side.
    pts = [(50, 110), (50, 100), (50, 110)]
    assert tr.line_crossings(track(pts), H_LINE) == {}


def test_track_crossing_back_and_forth_is_counted_once():
    pts = [(50, 90), (50, 110), (50, 90), (50, 110)]
    out = tr.line_crossings(track(pts), H_LINE)
    assert list(out) == [1]


def test_line_crossings_several_tracks():
    tracks = {1: {"path": [(10, 50), (10, 150)]}, 2: {"path": [(20, 50), (20, 60)]},
              3: {"path": [(30, 150), (30, 50)]}}
    out = tr.line_crossings(tracks, H_LINE)
    assert set(out) == {1, 3} and out[1] == -out[3]


def test_single_point_track_never_crosses():
    assert tr.line_crossings(track([(50, 100)]), H_LINE) == {}


def test_line_to_pixels_and_validation():
    assert tr.line_to_pixels([0, 0.75, 1, 0.75], 640, 480) == (0, 360, 640, 360)
    for bad in ([0, 0, 1], [0, 0, 1.5, 1], [0.5, 0.5, 0.5, 0.5], ["0", 0, 1, 1]):
        with pytest.raises(ValueError):
            tr.validate_line(bad)


# ---------------------------------------------------------------- errors

def test_count_error():
    e = tr.count_error(12, 10)
    assert e == {"error": 2, "abs_error": 2, "pct_error": 20.0}
    e = tr.count_error(7, 10)
    assert e["error"] == -3 and e["pct_error"] == 30.0


def test_count_error_with_zero_manual_count():
    e = tr.count_error(2, 0)
    assert e["abs_error"] == 2 and e["pct_error"] is None


def test_error_summary():
    rows = [{"tracking": 12, "manual_total": 10}, {"tracking": 7, "manual_total": 10},
            {"tracking": 1, "manual_total": 0}, {"tracking": 5, "manual_total": None}]
    s = tr.error_summary(rows, "tracking")
    assert s["n_videos"] == 3
    assert s["mae"] == pytest.approx((2 + 3 + 1) / 3)
    assert s["bias"] == pytest.approx((2 - 3 + 1) / 3)
    assert s["mape"] == pytest.approx(25.0)  # the 0-count video has no % error


def test_error_summary_without_manual_counts():
    assert tr.error_summary([{"tracking": 3, "manual_total": None}], "tracking")["mae"] is None


# ---------------------------------------------------------------- manual counts file

def write(tmp_path, text):
    p = tmp_path / "manual_counts.csv"
    p.write_text(text, encoding="utf-8")
    return p


def test_read_manual_counts(tmp_path):
    p = write(tmp_path, "video,total,line_total,plastic_bottle,can_metal,notes\n"
                        "a.mp4,5,3,2,3,ok\n"
                        "b.mp4,4,,,,only total counted\n")
    m = tr.read_manual_counts(p)
    assert m["a.mp4"] == {"total": 5, "line_total": 3, "classes": {"plastic_bottle": 2, "can_metal": 3}}
    assert m["b.mp4"] == {"total": 4, "line_total": None, "classes": {}}


def test_manual_counts_reject_bad_rows(tmp_path):
    with pytest.raises(ValueError, match="total is required"):
        tr.read_manual_counts(write(tmp_path, "video,total\na.mp4,\n"))
    with pytest.raises(ValueError, match="whole number"):
        tr.read_manual_counts(write(tmp_path, "video,total\na.mp4,2.5\n"))
    with pytest.raises(ValueError, match="duplicate"):
        tr.read_manual_counts(write(tmp_path, "video,total\na.mp4,1\na.mp4,2\n"))
    with pytest.raises(ValueError, match="add up"):
        tr.read_manual_counts(write(tmp_path, "video,total,glass,other\na.mp4,5,1,1\n"))


# ---------------------------------------------------------------- config

def test_buffer_frames():
    assert tr.buffer_frames(1.0, 30, 1) == 30
    assert tr.buffer_frames(1.0, 30, 2) == 15
    assert tr.buffer_frames(1.0, 0, 1) == 30   # unknown fps -> assume 30
    assert tr.buffer_frames(0.01, 30, 1) == 1  # never 0


def test_config_loads_and_experiment_overrides():
    assert tr.load_tracking_config()["tracker"]["tracker_type"] == "bytetrack"
    assert tr.load_tracking_config("T2")["frame_stride"] == 2
    with pytest.raises(KeyError):
        tr.load_tracking_config("T9")


def test_config_rejects_other_trackers():
    cfg = tr.load_tracking_config()
    bad = {**cfg, "tracker": {**cfg["tracker"], "tracker_type": "botsort"}}
    with pytest.raises(ValueError):
        tr.validate_config(bad)
