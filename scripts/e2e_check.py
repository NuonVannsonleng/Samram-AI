"""End-to-end check of a RUNNING Samram AI server (real models, real database).

  python scripts/e2e_check.py --api http://127.0.0.1:8000 --image photo.jpg [--video clip.mp4] [--keep]

Walks through the user workflows with HTTP requests: health, classes, invalid uploads, photo analysis,
location confirmation, filters, statistics consistency, optional video job, and deletion. Reports it
creates are deleted at the end unless --keep is given. Prints one PASS/FAIL line per check and writes
the results to report/results/e2e_results.json. Exit code 1 if any check fails.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class Client:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def call(self, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
        req = urllib.request.Request(self.base + path, data=body, method=method, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw and r.headers.get_content_type() == "application/json" else raw)
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                return e.code, json.loads(raw)
            except ValueError:
                return e.code, raw

    def get(self, path):
        return self.call("GET", path)

    def json(self, method, path, payload):
        return self.call(method, path, json.dumps(payload).encode(), {"Content-Type": "application/json"})

    def upload(self, path, filename, data: bytes, fields: dict | None = None):
        b = uuid.uuid4().hex
        parts = [f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in (fields or {}).items()]
        ctype = mimetypes.guess_type(filename)[0] or "application/octet-stream"
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                     f"Content-Type: {ctype}\r\n\r\n".encode() + data + b"\r\n")
        parts.append(f"--{b}--\r\n".encode())
        return self.call("POST", path, b"".join(parts), {"Content-Type": f"multipart/form-data; boundary={b}"})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", default="http://127.0.0.1:8000")
    p.add_argument("--image", required=True)
    p.add_argument("--video")
    p.add_argument("--keep", action="store_true", help="keep the reports created by the check")
    p.add_argument("--out", default=str(REPO_ROOT / "report" / "results" / "e2e_results.json"))
    a = p.parse_args()

    c = Client(a.api)
    results, created = [], []

    def check(name: str, ok: bool, detail: str = ""):
        results.append({"check": name, "passed": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
        return ok

    status, health = c.get("/api/health")
    if not check("API reachable and healthy", status == 200 and isinstance(health, dict) and health.get("status") == "ok",
                 f"status={health.get('status')}, database={health.get('database')}" if isinstance(health, dict) else str(status)):
        print("Start the backend with model weights first (see README).")
        return 1
    seg = health["models"]["segmentation"]
    check("segmentation model loaded", seg.get("loaded"), seg.get("version") or "")

    status, classes = c.get("/api/classes")
    check("8 classes with recycling advice", status == 200 and len(classes["classes"]) == 8
          and all(x["recommendation"] for x in classes["classes"]))

    status, before = c.get("/api/stats")
    check("statistics endpoint", status == 200)

    status, body = c.upload("/api/predict/image", "notes.txt", b"hello")
    check("wrong file type rejected (415)", status == 415, str(body.get("detail") if isinstance(body, dict) else body))
    status, body = c.upload("/api/predict/image", "broken.jpg", b"not an image")
    check("unreadable image rejected (400)", status == 400)
    status, body = c.upload("/api/predict/image", "x.jpg", b"x", {"latitude": "11.5"})
    check("latitude without longitude rejected (422)", status == 422)

    img = Path(a.image)
    t0 = time.perf_counter()
    status, rep = c.upload("/api/predict/image", img.name, img.read_bytes())
    wall = (time.perf_counter() - t0) * 1000
    if check("photo analysed (201)", status == 201, f"{wall:.0f} ms round trip"):
        created.append(rep["id"])
        dets = rep["detections"]
        check("response has the required fields", all(k in rep for k in (
            "id", "original_url", "annotated_url", "width", "height", "inference_time", "item_count",
            "coverage_percent", "litter_score", "latitude", "longitude", "detections")))
        check("item count equals number of detections", rep["item_count"] == len(dets), f"{len(dets)} items")
        check("coverage within 0-100 %", 0 <= rep["coverage_percent"] <= 100, f"{rep['coverage_percent']}%")
        check("severity is clean/moderate/dirty", rep["litter_score"] in ("clean", "moderate", "dirty"), rep["litter_score"])
        check("every detection has class, confidence, box, mask area and advice", all(
            d["class_name"] and 0 <= d["confidence"] <= 1 and d["bbox"]["width"] >= 0 and "mask_area" in d
            and d["recycling"]["recommendation"] for d in dets))
        check("boxes inside the image", all(
            d["bbox"]["x"] >= 0 and d["bbox"]["y"] >= 0 and d["bbox"]["x"] + d["bbox"]["width"] <= rep["width"] + 1
            and d["bbox"]["y"] + d["bbox"]["height"] <= rep["height"] + 1 for d in dets))
        s1, _ = c.get(rep["original_url"])
        s2, _ = c.get(rep["annotated_url"])
        check("original and annotated images are served", s1 == 200 and s2 == 200)
        check("no location saved without confirmation", rep["latitude"] is None)

        status, got = c.get(f"/api/reports/{rep['id']}")
        check("report persisted and readable", status == 200 and got["id"] == rep["id"] and len(got["detections"]) == len(dets))

        loc = rep["suggested_location"] or {"latitude": 11.5564, "longitude": 104.9282}
        src = "exif" if rep["suggested_location"] else "manual"
        status, upd = c.json("PATCH", f"/api/reports/{rep['id']}/location", {**loc, "source": src})
        check("location confirmed", status == 200 and upd["latitude"] == loc["latitude"], f"source={src}")
        status, lst = c.get("/api/reports?has_location=true&limit=500")
        check("located report listed for the map", status == 200 and any(r["id"] == rep["id"] for r in lst["items"]))
        status, lst = c.get(f"/api/reports?severity={rep['litter_score']}&limit=500")
        check("severity filter includes the report", any(r["id"] == rep["id"] for r in lst["items"]))

        status, after = c.get("/api/stats")
        check("statistics updated consistently",
              after["total_reports"] == before["total_reports"] + 1
              and after["total_items"] == before["total_items"] + rep["item_count"],
              f"reports {before['total_reports']}->{after['total_reports']}, items {before['total_items']}->{after['total_items']}")

    if a.video:
        v = Path(a.video)
        status, job = c.upload("/api/predict/video", v.name, v.read_bytes(), {"line": "0,0.75,1,0.75"})
        if check("video accepted as a job (202)", status == 202, job.get("status") if isinstance(job, dict) else str(job)):
            created.append(job["id"])
            t0 = time.time()
            while time.time() - t0 < 1800:
                _, job = c.get(f"/api/reports/{job['id']}")
                if job["status"] in ("done", "failed"):
                    break
                time.sleep(2)
            ok = check("video processed", job["status"] == "done", job.get("error") or f"{time.time() - t0:.0f} s")
            if ok:
                d = job["details"]
                check("unique count equals number of tracks", job["item_count"] == len(job["detections"]), f"{job['item_count']} tracks")
                check("tracking counts no more than the frame sum", job["item_count"] <= (d.get("frame_sum") or 0) or job["item_count"] == 0)
                check("every track has an ID", all(x["tracking_id"] is not None for x in job["detections"]))
                s, _ = c.get(job["annotated_url"])
                check("tracked video is served", s == 200)

    if not a.keep:
        for rid in created:
            status, _ = c.call("DELETE", f"/api/reports/{rid}")
            check(f"report {rid} deleted", status == 204)
        status, final = c.get("/api/stats")
        check("statistics back to the starting values", final["total_reports"] == before["total_reports"])

    passed = sum(r["passed"] for r in results)
    print(f"\n{passed}/{len(results)} checks passed")
    out = {"run_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "api": a.api,
           "model": seg.get("version"), "image": img.name, "video": Path(a.video).name if a.video else None,
           "passed": passed, "total": len(results), "checks": results}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
