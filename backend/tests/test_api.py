"""API tests with fake models: validation, persistence, location flow, filters, statistics, video jobs."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.inference import ModelService
from app.services.video import VideoJobs
from conftest import FakeModels, gps_exif, jpeg, upload, wait_for


# ------------------------------------------------------------ health / config

def test_health_without_weights_is_degraded(settings):
    with TestClient(create_app(settings)) as c:
        h = c.get("/api/health").json()
        assert h["status"] == "degraded" and h["database"] is True
        assert h["models"]["segmentation"]["loaded"] is False
        assert "SAMRAM_SEG_WEIGHTS" in h["models"]["segmentation"]["error"]
        r = upload(c)
        assert r.status_code == 503 and "not loaded" in r.json()["detail"]


def test_health_with_models(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["models"]["segmentation"]["version"] == "fake-seg"


def test_classes_and_config(client):
    c = client.get("/api/classes").json()
    assert [x["key"] for x in c["classes"]][:2] == ["plastic_bottle", "plastic_bag_film"]
    assert len(c["classes"]) == 8 and "not been verified" in c["disclaimer"]
    cfg = client.get("/api/config").json()
    assert cfg["scoring"]["rule"] == "max_of_two" and cfg["conf_threshold"] == 0.25


# ------------------------------------------------------------ image prediction

def test_predict_image_response(client):
    r = upload(client)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["media_type"] == "image" and body["status"] == "done"
    assert body["width"] == 64 and body["height"] == 48
    assert body["item_count"] == 2 and body["coverage_percent"] == 25.0 and body["coverage_method"] == "mask"
    assert body["litter_score"] == "dirty"
    assert body["details"]["severity"]["coverage_level"] == "dirty"
    assert body["details"]["severity"]["count_level"] == "clean"
    assert body["inference_time"] == 12.5 and body["model_version"] == "fake-seg"
    assert body["latitude"] is None and body["suggested_location"] is None
    d0 = body["detections"][0]
    assert d0["class_name"] == "plastic_bottle" and d0["display_name"] == "Plastic bottle"
    assert d0["bbox"] == {"x": 0.0, "y": 0.0, "width": 32.0, "height": 24.0}
    assert d0["mask_area"] == 32 * 24
    assert d0["polygon"] == [[0, 0], [32, 0], [32, 24]]
    assert d0["recycling"]["recyclability"] == "usually"
    assert body["class_counts"] == {"plastic_bottle": 1, "glass": 1}
    for url in (body["original_url"], body["annotated_url"]):
        assert client.get(url).status_code == 200


def test_report_is_persisted(client):
    rid = upload(client).json()["id"]
    got = client.get(f"/api/reports/{rid}").json()
    assert got["id"] == rid and len(got["detections"]) == 2


@pytest.mark.parametrize("name,data,status", [
    ("notes.txt", b"hello", 415),
    ("photo", b"hello", 415),
    ("photo.jpg", b"this is not an image", 400),
    ("photo.jpg", b"", 400),
])
def test_invalid_files(client, name, data, status):
    r = upload(client, data, name=name)
    assert r.status_code == status and r.json()["detail"]


def test_file_too_large(settings):
    small = settings.model_copy(update={"max_image_mb": 0.0001})
    with TestClient(create_app(small, FakeModels(small))) as c:
        r = upload(c, jpeg(200, 200, color=(1, 2, 3)))
        assert r.status_code == 413 and "MB" in r.json()["detail"]


@pytest.mark.parametrize("form", [{"latitude": 11.5}, {"longitude": 104.9}, {"latitude": 95, "longitude": 104.9},
                                  {"latitude": 11.5, "longitude": 190}])
def test_invalid_location(client, form):
    assert upload(client, **form).status_code == 422


def test_manual_location_at_upload(client):
    body = upload(client, latitude=11.5564, longitude=104.9282).json()
    assert (body["latitude"], body["longitude"], body["location_source"]) == (11.5564, 104.9282, "manual")


def test_exif_rotation_and_resize(client):
    body = upload(client, jpeg(40, 20, exif=gps_exif(orientation=6))).json()
    assert (body["width"], body["height"]) == (20, 40)  # rotated 90 degrees as the phone showed it
    body = upload(client, jpeg(3000, 1000)).json()
    assert (body["width"], body["height"]) == (1280, 427)


# ------------------------------------------------------------ location flow

def test_exif_location_is_suggested_not_saved(client):
    body = upload(client, jpeg(exif=gps_exif())).json()
    assert body["suggested_location"] == {"latitude": 11.56, "longitude": 104.92}
    assert body["latitude"] is None
    assert client.get("/api/reports", params={"has_location": True}).json()["total"] == 0

    r = client.patch(f"/api/reports/{body['id']}/location", json={"latitude": 11.56, "longitude": 104.92, "source": "exif"})
    assert r.status_code == 200 and r.json()["location_source"] == "exif"
    assert client.get("/api/reports", params={"has_location": True}).json()["total"] == 1

    r = client.patch(f"/api/reports/{body['id']}/location", json={"latitude": None, "longitude": None})
    assert r.json()["latitude"] is None and r.json()["location_source"] is None


def test_southern_western_and_missing_gps(client):
    body = upload(client, jpeg(exif=gps_exif(lat_ref="S", lon_ref="W"))).json()
    assert body["suggested_location"] == {"latitude": -11.56, "longitude": -104.92}
    body = upload(client, jpeg(exif=gps_exif(lat=(0.0, 0.0, 0.0), lon=(0.0, 0.0, 0.0)))).json()
    assert body["suggested_location"] is None  # 0,0 is a GPS failure, not a place


@pytest.mark.parametrize("payload", [{"latitude": 11.5}, {"latitude": 91, "longitude": 1}, {"latitude": 1, "longitude": 1, "source": "gps"}])
def test_invalid_location_update(client, payload):
    rid = upload(client).json()["id"]
    assert client.patch(f"/api/reports/{rid}/location", json=payload).status_code == 422


# ------------------------------------------------------------ listing, filters, delete

def test_list_filters_and_pagination(client):
    ids = [upload(client).json()["id"] for _ in range(3)]
    all_ = client.get("/api/reports").json()
    assert all_["total"] == 3 and [r["id"] for r in all_["items"]] == ids[::-1]  # newest first
    page = client.get("/api/reports", params={"limit": 2, "offset": 2}).json()
    assert page["total"] == 3 and len(page["items"]) == 1
    assert client.get("/api/reports", params={"severity": "dirty"}).json()["total"] == 3
    assert client.get("/api/reports", params={"severity": "clean"}).json()["total"] == 0
    assert client.get("/api/reports", params={"class_name": "glass"}).json()["total"] == 3
    assert client.get("/api/reports", params={"class_name": "can_metal"}).json()["total"] == 0
    assert client.get("/api/reports", params={"media_type": "video"}).json()["total"] == 0
    today = date.today()
    assert client.get("/api/reports", params={"date_from": (today - timedelta(days=1)).isoformat()}).json()["total"] == 3
    assert client.get("/api/reports", params={"date_to": (today - timedelta(days=2)).isoformat()}).json()["total"] == 0
    assert client.get("/api/reports", params={"date_from": "2026-12-02", "date_to": "2026-12-01"}).status_code == 422
    assert client.get("/api/reports", params={"severity": "awful"}).status_code == 422
    assert client.get("/api/reports", params={"limit": 0}).status_code == 422


def test_get_and_delete(client, settings):
    body = upload(client).json()
    folder = settings.media_dir / Path(body["original_url"].removeprefix("/media/")).parent
    assert folder.exists()
    assert client.delete(f"/api/reports/{body['id']}").status_code == 204
    assert not folder.exists()
    assert client.get(f"/api/reports/{body['id']}").status_code == 404
    assert client.delete(f"/api/reports/{body['id']}").status_code == 404


# ------------------------------------------------------------ statistics

def test_stats_match_stored_reports(client):
    empty = client.get("/api/stats").json()
    assert empty["total_reports"] == 0 and empty["average_coverage"] is None
    upload(client, latitude=11.5564, longitude=104.9282)
    upload(client, latitude=11.5565, longitude=104.9283)   # same ~500 m cell -> same hotspot
    upload(client)
    s = client.get("/api/stats").json()
    assert s["total_reports"] == 3 and s["image_reports"] == 3 and s["video_reports"] == 0
    assert s["total_items"] == 6 and s["average_coverage"] == 25.0
    assert s["severity_distribution"] == {"clean": 0, "moderate": 0, "dirty": 3}
    assert s["class_distribution"] == {"plastic_bottle": 3, "glass": 3}
    assert s["located_reports"] == 2 and len(s["hotspots"]) == 1 and s["hotspots"][0]["reports"] == 2
    assert sum(d["reports"] for d in s["reports_over_time"]) == 3
    assert len(s["recent"]) == 3 and "not the cleanliness" in s["note"]
    listed = client.get("/api/reports").json()["items"]
    assert sum(r["item_count"] for r in listed) == s["total_items"]


# ------------------------------------------------------------ video

def tiny_video(path: Path, frames=10, fps=10) -> bytes:
    import cv2

    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(frames):
        f = np.zeros((48, 64, 3), np.uint8)
        f[:, : 6 * (i + 1)] = 200
        vw.write(f)
    vw.release()
    return path.read_bytes()


def post_video(client, data, name="clip.mp4", **form):
    return client.post("/api/predict/video", files={"file": (name, data, "video/mp4")},
                       data={k: str(v) for k, v in form.items()})


def test_video_job_success(client, tmp_path, monkeypatch):
    def fake_process(self, db, report, line):
        from app.models.report import Detection

        report.item_count = 1
        report.inference_time = 20.0
        report.details = {**report.details, "unique_by_class": {"can_metal": 1}, "line": line}
        report.detections.append(Detection(class_id=3, class_name="can_metal", confidence=0.8, bbox_x=1, bbox_y=2,
                                           bbox_width=3, bbox_height=4, tracking_id=7, frames_seen=9))

    monkeypatch.setattr(VideoJobs, "_process", fake_process)
    r = post_video(client, tiny_video(tmp_path / "a.mp4"), line="0,0.75,1,0.75")
    assert r.status_code == 202, r.text
    assert r.json()["status"] in ("queued", "processing", "done") and r.json()["thumbnail_url"]
    done = wait_for(client, r.json()["id"])
    assert done["status"] == "done" and done["item_count"] == 1
    assert done["detections"][0]["tracking_id"] == 7 and done["details"]["line"] == [0, 0.75, 1, 0.75]
    assert client.get(done["thumbnail_url"]).status_code == 200
    assert client.get("/api/stats").json()["video_reports"] == 1


def test_video_job_failure_is_reported(client, tmp_path, monkeypatch):
    def broken(self, db, report, line):
        raise RuntimeError("tracker exploded")

    monkeypatch.setattr(VideoJobs, "_process", broken)
    rid = post_video(client, tiny_video(tmp_path / "b.mp4")).json()["id"]
    done = wait_for(client, rid)
    assert done["status"] == "failed" and "tracker exploded" in done["error"]
    assert client.get("/api/stats").json()["total_reports"] == 0  # failed jobs are not statistics


def test_video_validation(client, settings, tmp_path):
    data = tiny_video(tmp_path / "c.mp4")
    assert post_video(client, data, name="clip.gif").status_code == 415
    assert post_video(client, b"not a video").status_code == 400
    assert post_video(client, data, line="0,0.5,1").status_code == 422
    assert post_video(client, data, line="0.5,0.5,0.5,0.5").status_code == 422
    assert post_video(client, data, line="0,0,2,1").status_code == 422
    short = settings.model_copy(update={"max_video_seconds": 0.5})
    with TestClient(create_app(short, FakeModels(short))) as c:
        r = post_video(c, data)
        assert r.status_code == 400 and "limit" in r.json()["detail"]
    assert not list((short.media_dir / "videos").glob("*/original.mp4"))  # rejected uploads are removed


def test_video_without_model(settings, tmp_path):
    with TestClient(create_app(settings, FakeModels(settings, video=False))) as c:
        assert post_video(c, tiny_video(tmp_path / "d.mp4")).status_code == 503


def test_unfinished_jobs_fail_after_restart(settings):
    from app.models.report import Report

    app = create_app(settings, FakeModels(settings))
    with app.state.session_factory() as db:
        db.add(Report(media_type="video", status="processing", original_media_path="videos/x/original.mp4"))
        db.commit()
    with TestClient(app) as c:  # start-up runs the recovery
        r = c.get("/api/reports", params={"status": "failed"}).json()
        assert r["total"] == 1


# ------------------------------------------------------------ performance page

def test_performance_reads_measured_files_only(client, settings):
    p = client.get("/api/performance").json()
    assert p["tables"] == {} and p["has_results"] is False
    metrics = settings.experiments_dir / "metrics"
    metrics.mkdir(parents=True)
    (metrics / "detection_results.csv").write_text(
        "run,test_map50,epochs\nSMOKE_D1,0.01,1\nD1_yolov8n_taco_640_20261203,0.4123,87\n", encoding="utf-8")
    plots = settings.experiments_dir / "plots" / "detection_curves"
    plots.mkdir(parents=True)
    (plots / "D1_results.png").write_bytes(b"\x89PNG fake")
    p = client.get("/api/performance").json()
    rows = p["tables"]["detection_results"]["rows"]
    assert rows == [{"run": "D1_yolov8n_taco_640_20261203", "test_map50": 0.4123, "epochs": 87}]
    assert p["has_results"] is True
    assert p["plots"]["detection_curves"][0]["url"] == "/files/plots/detection_curves/D1_results.png"


# ------------------------------------------------------------ real inference post-processing

class _Arr:
    def __init__(self, a):
        self.a = a

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class _Boxes:
    def __init__(self, xyxy, cls, conf):
        self.xyxy, self.cls, self.conf = np.array(xyxy, float), np.array(cls, float), np.array(conf, float)

    def cpu(self):
        return self

    def numpy(self):
        return self

    def __len__(self):
        return len(self.xyxy)


class _YOLO:
    def __init__(self, task, result):
        self.task, self.result = task, result

    def predict(self, *a, **k):
        return [self.result]


def test_model_service_postprocessing_segment(settings):
    h, w = 20, 40
    m = np.zeros((2, h, w), float)
    m[0, :10, :10] = 1
    m[1, 5:15, 5:15] = 1  # overlaps the first: union = 100 + 100 - 25 = 175 px
    res = type("R", (), {})()
    res.names = {0: "plastic_bottle", 3: "can_metal"}
    res.boxes = _Boxes([[0, 0, 10, 10], [5, 5, 15, 15]], [0, 3], [0.9, 0.4])
    res.masks = type("M", (), {"data": _Arr(m), "xy": [np.array([[0, 0], [10, 0], [10, 10], [0, 10]]), np.zeros((0, 2))]})()
    svc = ModelService(settings)
    svc.image_model = _YOLO("segment", res)
    out = svc.predict_image(np.zeros((h, w, 3), np.uint8))
    assert out.coverage_method == "mask"
    assert out.coverage_percent == pytest.approx(175 / 800 * 100, abs=1e-3)
    assert [d.class_name for d in out.detections] == ["plastic_bottle", "can_metal"]
    assert out.detections[0].polygon == [[0, 0], [10, 0], [10, 10], [0, 10]]
    assert out.detections[1].polygon is None


def test_model_service_postprocessing_detect_and_empty(settings):
    res = type("R", (), {})()
    res.names = {0: "plastic_bottle"}
    res.boxes = _Boxes([[0, 0, 20, 10]], [0], [0.8])
    res.masks = None
    svc = ModelService(settings)
    svc.image_model = _YOLO("detect", res)
    out = svc.predict_image(np.zeros((20, 40, 3), np.uint8))
    assert out.coverage_method == "box" and out.coverage_percent == 25.0 and out.detections[0].mask is None

    res.boxes = _Boxes(np.zeros((0, 4)), [], [])
    svc.image_model = _YOLO("segment", res)
    out = svc.predict_image(np.zeros((20, 40, 3), np.uint8))
    assert out.detections == [] and out.coverage_percent == 0.0 and out.coverage_method == "mask"


def test_startup_with_missing_weights_file(settings, tmp_path):
    """A wrong path in .env must not crash the server; health explains the problem."""
    bad = settings.model_copy(update={"seg_weights": tmp_path / "missing.pt", "det_weights": tmp_path / "missing_det.pt"})
    with TestClient(create_app(bad)) as c:
        h = c.get("/api/health").json()
        assert h["status"] == "degraded"
        assert "weights not found" in h["models"]["segmentation"]["error"]
        assert "weights not found" in h["models"]["video"]["error"]
        assert c.get("/api/stats").status_code == 200  # the rest of the app still works


def test_weights_version_names():
    from app.services.inference import weights_version

    assert weights_version(Path("runs/S1_yolov8n-seg_taco_640_20261203/weights/best.pt")) == "S1_yolov8n-seg_taco_640_20261203"
    assert weights_version(Path("models/segmentation/S1_x.pt")) == "S1_x"
