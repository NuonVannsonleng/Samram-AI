# Project Status

Last updated: 2026-11-27

## Current phase: 6 — Web application (Phases 1–5 code ready; Colab runs pending)

| Phase | Week | Status |
|---|---|---|
| 0 Planning & environment | 1 | Done, pending version pinning |
| 1 Dataset preparation & EDA | 1 | Code done and tested on a sample; full Colab run pending |
| 2 Level 1 Classification | 2 | Code done and tested on a sample; Colab training pending |
| 3 Level 2 Detection | 3–4 | Code done and tested on a sample; Colab training pending |
| 4 Level 3 Segmentation & scoring | 5 | Code done and tested on a sample; Colab training pending |
| 5 Level 4 Tracking | 6 | Code done and tested on synthetic clips; own clips + manual counts pending |
| 6 Web application | 7 | Not started |
| 7 Testing & analysis | 8 | Not started |
| 8 Report & presentation | 8 | Not started |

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
