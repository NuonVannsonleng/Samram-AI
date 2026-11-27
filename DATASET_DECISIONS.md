# Dataset Decisions (Phase 1)

Every data decision that affects results, with the reason. Numbers come from the official TACO
`annotations.json` (1,500 images, 4,784 objects, 60 categories), computed by `scripts/prepare_data.py`.

## 1. TACO → 8-class mapping

Full table: [configs/taco_mapping.yaml](configs/taco_mapping.yaml) and `experiments/metrics/taco_category_mapping.csv`.

| Class | Objects | Main TACO sources |
|---|---|---|
| 0 Plastic bottle | 335 | Clear plastic bottle 285, Other plastic bottle 50 |
| 1 Plastic bag & film | 850 | Plastic film 451, Other plastic wrapper 260, Carrier bag 61 |
| 2 Other plastic | 1,063 | Other plastic 273, Plastic bottle cap 209, Straw 157, Styrofoam 112, Cup 104 |
| 3 Can & metal | 544 | Drink can 229, Pop tab 99, Metal bottle cap 80, Foil 62 |
| 4 Paper & cardboard | 497 | Other carton 93, Normal paper 82, Paper cup 67, Corrugated carton 64 |
| 5 Glass | 254 | Broken glass 138, Glass bottle 104 |
| 6 Cigarette butt | 667 | Cigarette 667 |
| 7 Other | 574 | Unlabeled litter 517, Rope 29 |

### Ambiguous decisions (approved by the student, 2026-11-26)

| TACO category | Objects | Mapped to | Reason | Alternative |
|---|---|---|---|---|
| Unlabeled litter | 517 | Other | Dropping it would teach the model that real litter is background | — (keep) |
| Plastic bottle cap | 209 | Other plastic | A cap is not a bottle; "plastic bottle" should mean the bottle | Plastic bottle |
| Drink carton | 45 | Paper & cardboard | Master brief lists cartons under paper; it is really a paper/plastic/aluminium composite | Other |
| Paper cup | 67 | Paper & cardboard | Master brief lists paper cups under paper; usually plastic-lined | — |
| Tissues | 42 | Paper & cardboard | Master brief lists tissues under paper; not recyclable (handled in advice) | Other |
| Crisp packet | 39 | Plastic bag & film | Flexible packaging; often metallised | Other |
| Six pack rings | 5 | Plastic bag & film | Flexible LDPE | Other plastic |
| Squeezable tube | 7 | Other plastic | Mostly plastic; sometimes laminate | Other |
| Aerosol | 10 | Can & metal | Metal can; hazardous when not empty | Other |
| Blister packs, gloves, battery | 13 | Other | Mixed materials / hazardous | — |

Effect on results: the mapping makes **Other** a noisy class (90% "Unlabeled litter"). Expect lower precision for it, and say so in the report.

## 2. Splits

- **Unit:** whole images. Every object, polygon and classification crop from one image stays in that image's split, which prevents leakage between detection and classification.
- **Ratios:** 70 / 20 / 10 (train / val / test) by image count.
- **Method:** 500 seeded shuffles (seed 42); the one whose per-class object shares are closest to 70/20/10 is kept. Only labels are used, never model results, so this is not tuning on the test set.
- **Result (TACO):** 1,050 / 300 / 150 images; 3,328 / 934 / 522 objects.
- **Manifest:** `data/splits/taco_split.csv` (committed) lists the split of every image.

### Cambodian photos
- Grouped by **site/session**, taken from the filename: `rupp01_0003.jpg` → group `rupp01`. Photos from the same spot are near-duplicates, so a whole group goes to one split.
- Ratios 55 / 15 / 30 — a larger test share, because the Cambodian test set answers RQ3.
- The Cambodian test set is reported separately (`test_cambodia.txt`) and is never in any training list.
- Validation uses TACO val + Cambodian val for every experiment, so D1 and D3 are selected on identical data.

## 3. Preprocessing

| Step | Choice | Why |
|---|---|---|
| EXIF rotation | Applied, then size checked against the annotation | Phone photos store rotation as metadata; a mismatch would put labels in the wrong place. Mismatched images are excluded and counted |
| Resize | Long side ≤ 1280 px, JPEG q92 | TACO originals are ~2448×3264. 1280 still allows the 1024 px experiment (D4) and cuts storage ~5× |
| Label format | One YOLO **polygon** per object | Same files serve detection (Ultralytics derives the box) and segmentation, so D and S experiments see identical objects |
| Multi-part masks | 114 objects (2.4%) have 2+ polygons; joined with Ultralytics' `merge_multi_segment` (largest part if unavailable) | YOLO allows one polygon per object |
| Classification crops | Box + 10% context, skip if < 16 px, max 384 px | Context helps tiny objects; very small crops carry no usable pixels |
| TrashNet | Kept as its own 6-class benchmark, stratified 70/20/10 per class | Its "plastic" cannot be split into bottle vs other plastic |

Augmentation is applied **only during training** (Ultralytics does this automatically; classification transforms are defined in notebook 01). Validation and test images are only resized.

## 4. What the data tells us (from the annotations)

- **Class imbalance:** Other plastic (1,063) has 4.2× more objects than Glass (254).
- **Tiny objects:** 610 of 667 cigarette butts (91%) cover less than 0.1% of the image. Expect cigarette butts to be the hardest class to detect; this is the motivation for the 1024 px experiment (D4).
- **Glass is clustered:** 254 glass objects appear in only 95 images (broken glass comes in groups). Only 6 test images contain glass, so glass test metrics will be noisy.
- **Domain gap:** TACO was not collected in Cambodia and includes close-ups and some indoor scenes (e.g. cans on a table in the previews). Phnom Penh streets look different, which is why the Cambodian test set (RQ3) matters.
- **No empty scenes in TACO:** every image has litter. Clean scenes must come from the Cambodian photos, otherwise the model never learns "no litter here".

## 5. Cambodian data — capture and export rules

**Capture**
- Name files `<site><nn>_<number>.jpg`, e.g. `rupp01_0001.jpg`, `market02_0014.jpg`. A new site or a new day = a new prefix.
- Include clean scenes (target ~10–15%), varied light, angles, distances, overlapping and partly hidden litter.
- Avoid faces and licence plates; blur them before uploading if they appear.

**Annotate (Roboflow)**
- Project type: Instance Segmentation. Class names must be exactly the 8 class keys or names from `configs/classes.yaml`.
- Draw polygons, not boxes.

**Export**
- Generate a version with **no resize** (keep Auto-Orient), **no augmentation**, and **all images in one split** (our script makes the splits).
- Export as *COCO Segmentation*, unzip to `MyDrive/samram-ai/data/cambodia/` so it contains `_annotations.coco.json` and an `images/` folder (move the images into `images/` if Roboflow puts them next to the JSON).

## 6. Video clips (Level 4)

Clips are **test data only**: they are never used to train or tune a model. They measure how well counting works.

**Record**
- 10–30 s per clip, 1080p at 30 fps (phone default). Landscape or portrait, but keep one orientation per clip.
- Either walk slowly forward with the camera pointing down at the ground ahead (about 1 step per second), or stand and pan slowly across a scene. Note which one in `notes`.
- Aim for 8–15 clips from at least 3 different sites, including one clip with no litter and one with many overlapping items.
- Name files `<site><nn>_<what>.mp4`, e.g. `rupp01_walk.mp4`, `market02_pan.mp4`.
- Avoid faces and licence plates in focus; do not publish clips that show identifiable people.

**Store**: `MyDrive/samram-ai/data/videos/` (not in Git).

**Count by hand** (before running the model, so the model cannot influence the count): watch each clip twice and fill one row of
`manual_counts.csv` (template in `data/videos/manual_counts.csv`, copied to Drive by notebook 04):
`total` = number of different litter items visible at any time; `line_total` only when a counting line is used;
per-class columns optional (empty = not counted). If two people count, record both; their difference is the human error level.

## 7. Known limitations

- Mapping noise in "Other" and the ambiguous categories above.
- Classification crops of overlapping objects include parts of neighbouring objects.
- TrashNet photos may include several shots of the same object; we cannot group them (no metadata), so its test accuracy may be optimistic.
- TACO's official images are relatively few (1,500); per-class test counts are small (e.g. 32 glass, 36 bottle objects).
