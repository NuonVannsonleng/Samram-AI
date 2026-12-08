# Samram AI (សំរាម AI)

**An Intelligent Computer Vision System for Litter Detection, Segmentation, Tracking and Environmental Mapping**

Royal University of Phnom Penh · IT Engineering · Introduction to AI and Machine Learning

Samram AI analyses photos and videos of litter in Phnom Penh. It is built in four progressive AI levels, each with its own experiments and results:

| Level | Task | Question | Input → Output |
|---|---|---|---|
| 1 | Image classification | What is this object? | One litter crop → class |
| 2 | Object detection | Where are the objects? | Street image → classes + boxes |
| 3 | Instance segmentation | How much area is covered? | Street image → masks, coverage, severity |
| 4 | Video tracking | How many unique objects? | Video → track IDs, counts |

The levels feed a full-stack app (FastAPI + React) for upload, analysis, mapping and analytics.

> Status: **all 8 phases built; first results in** (classification and detection measured, see EXPERIMENT_LOG.md) — data preparation, the four AI levels, the web app, final analysis and testing, report and slides. Segmentation, tracking and the Cambodian data are still to run; results not yet measured are marked PENDING in the report and slides. See [PROJECT_STATUS.md](PROJECT_STATUS.md).

## Waste classes

Eight classes, defined once in [configs/classes.yaml](configs/classes.yaml):
0 Plastic bottle · 1 Plastic bag & film · 2 Other plastic · 3 Can & metal · 4 Paper & cardboard · 5 Glass · 6 Cigarette butt · 7 Other

## Datasets

See [DATASETS.md](DATASETS.md) for sources and [DATASET_DECISIONS.md](DATASET_DECISIONS.md) for class mapping, splits and preprocessing. Build everything with [notebooks/00_data_preparation.ipynb](notebooks/00_data_preparation.ipynb). Core: TACO (detection + segmentation), TrashNet (classification benchmark), pLitterStreet and Malaysian Trash Annotation (Southeast Asian supplements), plus an original Cambodian dataset collected for this project.
Datasets and model weights are **not** stored in Git. They live on Google Drive under `MyDrive/samram-ai/`.

## Repository layout

```
configs/        class definitions and training settings
data/           datasets (git-ignored, kept on Drive)
notebooks/      one Colab notebook per AI level
scripts/        data preparation, validation, evaluation, shared helpers
models/         trained weights (git-ignored, kept on Drive)
experiments/    metrics (CSV/JSON), plots, sample predictions
backend/        FastAPI service
frontend/       React + TypeScript dashboard
report/         report, figures, slides
```

## Environment

### Google Colab (training)

1. The notebooks clone https://github.com/NuonVannsonleng/Samram-AI automatically (or copy the folder to `MyDrive/samram-ai/repo` and clear `REPO_URL`).
2. Open [notebooks/colab_environment_check.ipynb](notebooks/colab_environment_check.ipynb) in Colab.
3. *Runtime → Change runtime type → T4 GPU*, then run all cells.

Colab already ships PyTorch with CUDA. **Do not** `pip install torch` there; install only the extra packages.

### Local (data scripts, backend, frontend)

Use Python 3.11 or 3.12 for the ML and backend environment (wider package support than 3.14).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/check_environment.py
```

## Live detection (webcam, phone camera or video)

Shows trash with its name, confidence and a track ID in real time, plus a running count of unique items per class.

```powershell
python scripts/live_detect.py --weights models/detection/D1_yolov8n_taco_640_YYYYMMDD.pt
```

- `--source 0` laptop webcam (default; try `1` for a second camera)
- `--source http://<phone-ip>:8080/video` phone camera, e.g. with the Android app "IP Webcam" on the same Wi-Fi
- `--source clip.mp4 --save result.mp4` a recorded video, saving the annotated result
- a segmentation model (`S1_...pt`) also draws each item's outline
- keys: `q` quit, space pause, `s` screenshot (saved to `experiments/predictions/live/`)

The window needs the full OpenCV package: `pip install opencv-python` (the `-headless` build in requirements.txt has no window support; use `--no-show --save out.mp4` there).

## Web application

FastAPI backend (`backend/`) + React/TypeScript dashboard (`frontend/`). Pages: Overview, Image analysis, Video analysis, Litter map, Analytics, Model performance.

**1. Model weights.** Download the trained weights from `MyDrive/samram-ai/models/` into `models/` (git-ignored), copy `.env.example` to `.env` and set:

```
SAMRAM_SEG_WEIGHTS=models/segmentation/S1_yolov8n-seg_taco_640_YYYYMMDD.pt
SAMRAM_DET_WEIGHTS=models/detection/D1_yolov8n_taco_640_YYYYMMDD.pt
```

Without weights the app still starts; `/api/health` reports the missing model and analysis requests return 503.

**2. Backend** (from the repository root, in the virtual environment):

```powershell
pip install -r requirements.txt -r backend/requirements.txt
```

```powershell
uvicorn app.main:app --app-dir backend --port 8000
```

API docs: http://127.0.0.1:8000/docs. Data is stored in `backend/data/samram.db` (SQLite) and `backend/media/`.

**3. Frontend** (Node.js 18+):

```powershell
npm --prefix frontend install
```

```powershell
npm --prefix frontend run dev
```

Open http://localhost:5173. The dev server forwards `/api` and `/media` to the backend.

**4. Model performance page:** copy `experiments/metrics` and `experiments/plots` from the Colab result zips into the repository; the page reads them directly.

## Report and presentation

| File | What it is |
|---|---|
| [report/Final_Report.md](report/Final_Report.md) | Report source (edit this) |
| report/Final_Report.docx / .pdf | Built report: cover, contents, lists of figures and tables, 7 chapters, references, appendices |
| report/presentation/Samram_AI.pptx | 22 slides with speaker notes ([speaker_notes.md](report/presentation/speaker_notes.md)) |
| [report/demo_script.md](report/demo_script.md) | 3–5 minute demo video script |
| [report/defense_questions.md](report/defense_questions.md) | 20 likely lecturer questions with explained answers |
| [report/test_results.md](report/test_results.md), [report/limitations.md](report/limitations.md) | Testing record; threats to validity |

Yellow **PENDING** markers show every place that needs a measured result or your team's details. To rebuild after editing (needs Node.js; the PDF export needs Microsoft Word/PowerPoint):

```powershell
npm --prefix report/tools install
```

```powershell
node report/tools/build_report.mjs; node report/tools/build_slides.mjs
```

```powershell
powershell -ExecutionPolicy Bypass -File report/tools/export_pdf.ps1 report/Final_Report.docx
```

Diagrams: `python report/tools/make_diagrams.py`.

## Final analysis

After copying the Colab outputs into `experiments/`:

```powershell
python scripts/final_analysis.py --predictions <folder with *_test_predictions.csv>
```

It writes `experiments/metrics/final_comparison.csv`, `final_results.json`, the figures in `report/figures/` and `report/results/results_tables.md`. With the backend running: `python scripts/e2e_check.py --image <photo> --video <clip>`.

## Tests

```powershell
python -m pytest tests backend/tests -q
```

```powershell
npm --prefix frontend test
```

## Reproducibility

- Global seed `42`, set by `scripts/common.py:set_seed`.
- Every run has an ID like `D1_yolov8n_taco_640_20261203` and an entry in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).
- Validation data selects models; the test split is used once per final model.
- Checkpoints are written to Drive so a disconnected Colab session can resume.

## Licence and data

Third-party datasets keep their own licences (listed in DATASETS.md). Photos in the Cambodian dataset avoid identifiable faces and licence plates.
