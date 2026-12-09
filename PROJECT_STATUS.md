# Project Status

Last updated: 2026-11-27

## Current phase: results coming in — notebooks 00–03 done (C1–C3, C1-TN, C2-TN, D1, D2, D4, S1, S2; RQ1, RQ2, RQ4 answered); tracking (04) and Cambodian data (RQ3) pending

| Phase | Week | Status |
|---|---|---|
| 0 Planning & environment | 1 | Done, pending version pinning |
| 1 Dataset preparation & EDA | 1 | Code done and tested on a sample; full Colab run pending |
| 2 Level 1 Classification | 2 | Code done and tested on a sample; Colab training pending |
| 3 Level 2 Detection | 3–4 | Code done and tested on a sample; Colab training pending |
| 4 Level 3 Segmentation & scoring | 5 | Code done and tested on a sample; Colab training pending |
| 5 Level 4 Tracking | 6 | Code done and tested on synthetic clips; own clips + manual counts pending |
| 6 Web application | 7 | Done; tested locally with the sample models; real weights pending |
| 7 Testing & analysis | 8 | Tooling, tests and validity analysis done; final numbers wait for the Colab runs |
| 8 Report & presentation | 8 | Drafted (report, slides, notes, demo script, defence Q&A); results pending |

## Phase 0 checklist

- [x] Dataset shortlist with licences (DATASETS.md)
- [x] Repository structure
- [x] `configs/classes.yaml` (8 classes, colours, recycling guidance)
- [x] `configs/training.yaml` (seed, paths, starting hyperparameters, experiment plan)
- [x] README, .gitignore, requirements.txt
- [x] `scripts/common.py`, `scripts/check_environment.py`
- [x] `notebooks/colab_environment_check.ipynb`
- [x] Colab notebook run: Drive mounted, GPU detected, imports OK — reported "All checks passed" (2026-11-26)
- [ ] Package versions pinned from the Colab run (needs cell 6 output → requirements.txt)
- [ ] Clarification questions answered

## Phase 1 checklist

- [x] TACO annotations inspected (1,500 images, 4,784 objects, 60 categories, no crowd/RLE masks)
- [x] 60 → 8 class mapping (`configs/taco_mapping.yaml`), decisions in DATASET_DECISIONS.md
- [x] `scripts/download_taco.py`, `scripts/prepare_data.py`, `scripts/validate_dataset.py`
- [x] Splits + statistics from annotations (`data/splits/taco_split.csv`, `experiments/metrics/`, `experiments/plots/class_distribution.png`)
- [x] Pipeline tested locally: 40 TACO images + simulated Cambodian export → VALID; validator catches 5 planted faults
- [x] `notebooks/00_data_preparation.ipynb`
- [ ] Full run of notebook 00 in Colab, outputs copied back to the repo (student)
- [x] Ambiguous mapping decisions approved (2026-11-26)
- [ ] Cambodian photos: collect, annotate, export (student, ongoing)

## Phase 2 checklist

- [x] `scripts/classification.py`: custom CNN, MobileNetV2, EfficientNet-B0; two-stage fine-tuning; class-weighted loss; AMP; early stopping on val macro-F1; resume from Drive; metrics, curves, confusion matrices, example grids
- [x] Tested locally on 69 sample crops: all 3 architectures + TrashNet path, kill-and-resume, early stopping, plots
- [x] `notebooks/01_classification.ipynb`
- [x] Methodology notes: `report/methodology_notes.md`
- [ ] Run C1 and C2 in Colab (P0); C3, C1-TN, C2-TN if time (student)
- [ ] Paste results; analyse overfitting, confusion, RQ1

## Phase 3 checklist

- [x] `scripts/yolo_experiments.py`: train (resume from Drive, smoke mode) and evaluate D/S runs — mAP, per-class AP, COCO AP by object size, error analysis, GPU/CPU latency, plots, comparison table
- [x] Tested locally (CPU, Ultralytics 8.4): 4-epoch training, kill-and-resume, evaluation on TACO and Cambodian test lists
- [x] `notebooks/02_detection.ipynb`
- [x] Methodology notes for Phase 3
- [ ] Run D1 (P0) and D2 (P1) in Colab; D3 when Cambodian data exists (P1); D4 if time (P2)
- [ ] Choose the detector for the app from measured accuracy and latency

## Phase 4 checklist

- [x] `configs/scoring.yaml` + `scripts/scoring.py`: union coverage, exact pixel-centre rasterisation, severity (`max_of_two` default, `original` kept for comparison)
- [x] `tests/test_scoring.py`: 48 boundary/validation tests, all passing
- [x] `scripts/evaluate_models.py`: coverage, count and severity vs ground truth (masks vs boxes, RQ4), plots, overlays
- [x] Segmentation experiments S1 (TACO), S2 (optional), S3 (TACO + Cambodian) in `training.yaml`
- [x] Tested locally: YOLOv8n-seg training, mask evaluation, coverage on seg and detect models
- [x] `notebooks/03_segmentation.ipynb`, methodology notes
- [ ] Run S1 in Colab (P0); S2 / S3 if time / data
- [ ] Confirm severity rule choice with the lecturer if they have a preference

## Phase 5 checklist

- [x] `configs/tracking.yaml`: ByteTrack thresholds, 1 s track buffer, `min_track_frames` 3, optional counting line, T1/T2
- [x] `scripts/tracking.py`: detector + ByteTrack per frame (tracker built explicitly, so always ByteTrack in any Ultralytics 8.x), unique-ID counts with majority-vote class, frame-sum / frame-max baselines, line crossing, errors vs manual counts, `min_track_frames` sensitivity from saved tracks, CPU/GPU speed, annotated video, plots, resume from saved tracks
- [x] `tests/test_tracking.py`: 28 tests (counting, class vote, line crossing and direction, errors, manual-count file validation, config) — 76 tests total, all passing
- [x] Tested locally on two synthetic panning clips (COCO yolov8n and the sample D1 model): cache, frame stride, line, CLI, speed benchmark
- [x] `notebooks/04_tracking.ipynb`, video capture + manual counting rules (DATASET_DECISIONS.md §6), methodology notes
- [x] `lap` added to requirements (ByteTrack's matching; otherwise Ultralytics auto-installs it and asks for a runtime restart)
- [ ] Record 8–15 clips, count them by hand **before** running the model (student)
- [ ] Run T1 in Colab (P0); T2 if time

## Phase 6 checklist

- [x] FastAPI backend (`backend/app`): models loaded and warmed up once at start-up; segmentation model for photos, detector + ByteTrack for videos (background job queue, one worker)
- [x] Endpoints: `POST /api/predict/image`, `POST /api/predict/video`, `GET /api/reports`, `GET /api/reports/{id}`, `GET /api/stats`, `GET /api/health`, plus `PATCH /api/reports/{id}/location`, `DELETE /api/reports/{id}`, `GET /api/classes`, `GET /api/config`, `GET /api/performance`
- [x] SQLite via SQLAlchemy: `reports` and `detections` (foreign key with cascade, indexes on media type, status, severity, date, location, report_id, class); conventions and units in `backend/app/core/config.py`
- [x] Validation: file type (415), size (413), unreadable files (400), video length (400), coordinates and counting line (422), missing model (503), CORS
- [x] Scoring, classes and tracking reuse `scripts/` (same rules as the experiments); EXIF orientation applied; images resized to 1280 px like the training data
- [x] Location: EXIF GPS is only a suggestion; saved after the user confirms it or picks a point; no location is ever invented
- [x] 32 backend tests (`backend/tests`), all passing; 6 frontend unit tests (Vitest)
- [x] React + TypeScript + Vite + Tailwind frontend: Overview, Image analysis (drag-and-drop, masks/boxes overlay, original vs annotated, detections, recycling advice, location confirmation), Video analysis (job status, tracked video, unique counts per class, optional counting line), Litter map (Leaflet, severity colours, filters, hotspot areas), Analytics (Chart.js), Model performance (reads `experiments/` files only), report detail page
- [x] Tested end to end locally with the 5-epoch sample S1/D1 models: photo with EXIF GPS → confirm → map marker; video job → H.264 tracked video, same counts as `scripts/tracking.py`; no browser console errors
- [ ] Run with the real trained weights once notebooks 02–03 are done (student)
- [ ] Browser file-picker upload not covered by automated tests (the API upload path is)

## Phase 7 checklist

- [x] `scripts/final_analysis.py`: the 8 required comparisons → `experiments/metrics/final_comparison.csv`; RQ1–RQ5 evidence, class imbalance, failure analysis, paired bootstrap / McNemar / Wilcoxon tests where per-item data exists → `final_results.json`; figures → `report/figures/`; tables → `report/results/results_tables.md`. Missing runs are marked "pending", never estimated
- [x] Run now on the real dataset statistics: class imbalance 4.2:1 (other plastic 1,063 vs glass 254 objects), 91% of cigarette butts tiny; figure `fig_dataset_classes_sizes.png`. All 39 comparison rows pending (no trained models yet)
- [x] Tested on the sample-run metrics (scratch copy) including the statistical tests and every figure
- [x] `scripts/e2e_check.py`: 30 end-to-end checks against the running server — 30/30 pass with the sample models
- [x] Start-up tests (no weights / wrong path), restart recovery; 124 automated tests pass in total (incl. 6 for live detection, 2 for result re-export)
- [x] `report/test_results.md`, `report/limitations.md` (threats to validity, model/data/system limits, ethics)
- [ ] After the Colab runs: copy `experiments/` outputs and classification `test_predictions.csv` files, re-run `python scripts/final_analysis.py --predictions <folder>`, write the RQ answers from `final_results.json`
- [ ] Run `scripts/e2e_check.py` with the final weights; complete the manual browser checklist
- [ ] Record the final demonstration video (student)

## Phase 8 checklist

- [x] `report/Final_Report.md` → `.docx` + `.pdf` (46 pages): cover, acknowledgments, abstract, contents, lists of figures/tables, abbreviations, chapters 1–7, 23 references, appendices A–E
- [x] References checked: only papers and datasets that exist; two uncertain ones (Majchrowska et al. 2022, Thung & Yang 2016) verified online; pLitterStreet author list left for the student to complete
- [x] Design diagrams (four levels, architecture, data flow, use cases, ERD) and the real dataset figure
- [x] `report/presentation/Samram_AI.pptx` (22 slides, theme + layouts, speaker notes on every slide) and `speaker_notes.md`
- [x] `report/demo_script.md` (timed 3–5 min), `report/defense_questions.md` (20 questions, explained answers)
- [x] Build tools in `report/tools/` (Node: docx 9.0.2, pptxgenjs 3.12.0; Word/PowerPoint export scripts)
- [ ] Fill every PENDING marker from `experiments/metrics/final_results.json` after the Colab runs; rebuild
- [ ] Team names, lecturer, date, acknowledgments; Cambodian data numbers; app screenshots; one local waste statistic with source
- [ ] Ask the lecturer whether a specific report template is required
- [ ] Record the demo video; rehearse with the defence questions

## Scope

**Minimum (must pass the course)**
Dataset prep · custom CNN + one transfer-learning classifier · YOLOv8n detection (D1) · YOLOv8n-seg + coverage + severity · basic ByteTrack counting on own clips · image-analysis web page · report and slides.

**Target**
Cambodian dataset and D1 vs D3 comparison · D2 (YOLOv8s) · map · database · analytics and model-performance pages · video upload.

**Stretch**
EfficientNet-B0 · D4 (1024 px) · webcam · clustering · MySQL · Khmer UI · public deployment.

## Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Colab free GPU limits / disconnects | Lost training time | Checkpoints to Drive every 10 epochs, `resume=True`, short smoke tests first |
| Google Drive free space (15 GB) | Can't store pLitterStreet (13.7 GB) + weights | Download big sets to Colab disk, keep only used subsets on Drive |
| TACO is small and imbalanced (few glass / cigarette images) | Low per-class AP | Merge into 8 classes, report per-class AP, add MTA cigarette butts |
| Cambodian data collection + annotation is slow | D3 comparison late | Start photos in week 1; annotate in Roboflow with model-assisted labels |
| Ambiguous class mappings (TACO, MTA) | Label noise | Document every mapping decision in Phase 1 |
| Local Python is 3.14 | Some ML packages lag | Use a 3.11/3.12 venv for backend |
| No public tracking ground truth | Can't measure counting error | Record own clips and hand-count unique items |

## Open questions

See the Phase 0 summary in chat; answers will be recorded here.
