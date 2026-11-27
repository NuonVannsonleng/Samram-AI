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

> Status: **Phases 1–5 code ready** (data preparation, classification, detection, segmentation and scoring, video tracking and counting). No models have been trained yet. See [PROJECT_STATUS.md](PROJECT_STATUS.md).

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

## Tests

```powershell
python -m pytest tests -q
```

## Reproducibility

- Global seed `42`, set by `scripts/common.py:set_seed`.
- Every run has an ID like `D1_yolov8n_taco_640_20261203` and an entry in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).
- Validation data selects models; the test split is used once per final model.
- Checkpoints are written to Drive so a disconnected Colab session can resume.

## Licence and data

Third-party datasets keep their own licences (listed in DATASETS.md). Photos in the Cambodian dataset avoid identifiable faces and licence plates.
