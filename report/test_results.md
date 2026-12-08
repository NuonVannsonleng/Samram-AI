# Test Results

Everything below was actually run. Tests that still need the real trained models are listed
separately as **pending**, with a checklist to fill in.

Environment for the local runs (2026-11-27): Windows 11, Python 3.14.4, PyTorch 2.15 (CPU),
Ultralytics 8.4.219, FastAPI 0.165, SQLAlchemy 2.1, Node.js 24, React 18.3, Vite 5.4.

## 1. Automated tests

| Suite | Command | Tests | Result |
|---|---|---|---|
| Scoring (coverage, severity, rasterisation) | `python -m pytest tests/test_scoring.py` | 48 | all pass |
| Tracking and counting logic | `python -m pytest tests/test_tracking.py` | 28 | all pass |
| Live detection helpers (source parsing, unique counting, names) | `python -m pytest tests/test_live_detect.py` | 6 | all pass |
| Re-export of finished classification runs | `python -m pytest tests/test_classification_export.py` | 2 | all pass |
| Backend API (fake model) | `python -m pytest backend/tests` | 34 | all pass |
| Frontend utilities | `npm --prefix frontend test` | 6 | all pass |
| **Total** | `python -m pytest tests backend/tests -q` + `npm --prefix frontend test` | **124** | **all pass** |

What the backend tests cover:
- Responses: field completeness, coverage, severity, detections and recycling advice.
- Persistence, filters and pagination, delete.
- Statistics equal to the stored records.
- Validation: wrong type (415), too large (413), unreadable or empty (400), bad coordinates or counting line (422), missing model (503).
- Photo handling: EXIF rotation, resizing to 1280 px, the EXIF GPS suggestion versus a confirmed location, southern and western hemispheres, GPS (0, 0) ignored.
- Video jobs: success, failure and recovery after a restart.
- The performance-file reader.
- Post-processing of real Ultralytics outputs: union of overlapping masks, box fallback for detection-only models, empty results.
- Start-up: no weights, or a wrong weights path. The server still starts and `/api/health` explains the problem.

## 2. End-to-end test against the running server

`scripts/e2e_check.py` drives a running backend over HTTP the way the frontend does, then deletes what it created.

| Date | Models | Inputs | Result |
|---|---|---|---|
| 2026-11-27 | sample S1/D1 (5 epochs, CPU; **not** the final models) | 1 TACO photo, 3 s synthetic clip | **30/30 checks pass** ([e2e_results_sample_models.json](results/e2e_results_sample_models.json)) |

The 30 checks cover:
- health and model loading
- 8 classes with advice
- rejected inputs (415, 400, 422)
- photo analysis: response fields, item count = detections, coverage within 0–100 %, a valid severity, boxes inside the image, images served
- no location saved before confirmation; after confirmation the report is listed for the map
- severity filter
- statistics updated consistently (+1 report, +N items)
- video job: accepted with 202, processed, unique count = number of tracks, IDs present, tracked video served
- deletion, after which the statistics return to their starting values

The same video, processed through the app, gave exactly the same counts as `scripts/tracking.py` run directly (20 unique tracks, 6 line crossings). This shows the app and the Level 4 experiment count in the same way.

## 3. Manual browser tests (sample models, Chrome-based browser pane, 2026-11-27)

| Workflow | Result |
|---|---|
| Overview loads totals, recent reports and the model status | pass |
| Report page: statistics cards, severity explanation, masks/boxes overlay, annotated and side-by-side views, detection table with advice | pass |
| Photo with EXIF GPS: suggestion shown and not saved → "Use photo GPS" → marker on the map in the severity colour | pass |
| Video report: tracked H.264 video plays in the browser; unique counts per class; frame-sum and frame-max comparison | pass |
| Analytics charts render from the stored records | pass |
| Model performance page reads the metric CSVs and plots (tested with sample-run files) | pass |
| Browser console errors | none |
| Production build (`npm run build`) and type check | pass |

## 4. Pipeline and recovery tests (earlier phases, CPU, sample data)

| Test | Result |
|---|---|
| Data preparation on 40 TACO images + a simulated Cambodian export | valid dataset, no split leakage |
| Validator with 5 planted faults (class ID 9, coordinates not normalised, same image in train and test, identical file content across splits, test crop whose source image is in train) | all 5 detected |
| Classification training killed and restarted | continued from the saved checkpoint on Drive-style storage ("Resumed … after epoch N") instead of starting over |
| YOLO training killed after epoch 8 and resumed with `resume=True` | continued from epoch 9 to 12 |
| Detection/segmentation evaluation, coverage evaluation, tracking evaluation | completed; outputs written |
| Tracking cache after a "disconnect" (re-run of a processed clip) | saved tracks reused, identical counts |
| Video jobs interrupted by a server restart | marked "failed" with a clear message (automated test) |

## 5. Pending (needs the real trained models or the student's data)

- [ ] Run `scripts/e2e_check.py` with the final S1/D1 weights, a Cambodian photo and one recorded clip; save the output as `results/e2e_results_final.json`.
- [ ] Browser workflow with the final models, done by hand:

| # | Step | Expected | Result |
|---|---|---|---|
| 1 | Image analysis → drag a JPG from a phone | preview shown | |
| 2 | Analyse | masks, item count, coverage, severity, advice | |
| 3 | Photo without GPS → click the map → Save | marker appears on the Litter map | |
| 4 | Upload a .txt file | clear error, nothing saved | |
| 5 | Video analysis → clip with the bottom counting line | status updates, tracked video plays | |
| 6 | Map filters (severity, category, dates) | markers change accordingly | |
| 7 | Analytics totals vs the Overview totals | identical | |
| 8 | Model performance after copying the Colab results | real tables and figures | |
| 9 | Phone-width browser window | layout usable, menu button works | |
| 10 | Stop and restart the backend | reports still there; app usable | |

- [ ] Full Colab runs of notebooks 00–04, including one real disconnect and resume.

## 5b. Live detection (2026-12-08)

`scripts/live_detect.py` was run on a 3 s test clip with the pretrained COCO `yolov8n-seg.pt` (pipeline check only, not a litter model): boxes, outlines, class names, confidences, track IDs and the unique-item panel were drawn correctly; 90 frames, 6 unique objects (5 people, 1 bus), about 18 FPS on the laptop CPU. A live webcam and a phone stream still need to be tried with the trained model.

## 6. Not tested (known gaps)

Concurrent users, very long videos (> 2 min, blocked by the upload limit), Safari/iOS, files picked through the browser's file dialog in automated tests (the API upload path is tested), MySQL.
