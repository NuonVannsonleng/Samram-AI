# Samram AI — Dataset Shortlist

Researched 2026-11-26. Facts below were read from each dataset's own page (GitHub, Zenodo, UCI, Hugging Face, Mendeley).
Items marked **unverified** could not be confirmed from the source page. Check them before you rely on them.

Kaggle pages could not be read automatically (they load with JavaScript), so their licenses are unverified.
For the report, cite and download from the **original source** rather than a Kaggle re-upload.

---

## Recommended set (by AI level)

| Level | Primary dataset | Supporting dataset(s) | Why |
|---|---|---|---|
| 1 · Classification | **TACO object crops** (8 project classes) | **TrashNet** (6-class benchmark), RealWaste (optional) | TACO crops match the 8 classes directly. TrashNet is the standard benchmark for comparing to published work |
| 2 · Detection | **TACO** | **pLitterStreet** (Thailand / Vietnam / Sri Lanka street images) | pLitterStreet is the closest public data to Phnom Penh streets |
| 3 · Segmentation | **TACO** (polygon masks) | **Malaysian Trash Annotation (MTA)** | MTA is Southeast Asian, has polygon masks and a cigarette-butt class |
| 4 · Tracking | **Your own videos** + manual counts | Banjarmasin river frames (detection only) | No public litter dataset with tracking IDs was found |
| Local test | **Your Cambodian photos** | — | Still the main original contribution |

---

## 1. TACO — Trash Annotations in Context (core dataset, Levels 1–3)

- **Source:** https://github.com/pedropro/TACO · Zenodo DOI [10.5281/zenodo.3587843](https://doi.org/10.5281/zenodo.3587843) (TACO.zip, ~2.7 GB)
- **Size:** ~1,500 images, 4,784 annotations (paper, arXiv:2003.06975); 28 super-categories / 60 categories
- **Annotations:** COCO JSON, bounding boxes **and** segmentation polygons
- **License:** repository is MIT. Images are hosted on Flickr, so check per-image terms at tacodataset.org before redistributing images
- **Extra data:** `data/annotations_unofficial.json` — crowd-submitted, **not reviewed**, may have poor masks. Keep it out of val/test
- **Download:**
  ```
  git clone https://github.com/pedropro/TACO.git
  cd TACO && pip install -r requirements.txt
  python download.py
  ```
- **Kaggle / Roboflow copies:** YOLO-format re-uploads exist (Kaggle "TACO YOLO", many Roboflow Universe copies). They usually have different class merges and their own splits. Use the official COCO file so your 8-class mapping and splits are yours and documented.

## 2. pLitterStreet — street-level litter, Mekong region (Level 2)

- **Source:** Zenodo [10.5281/zenodo.8288500](https://zenodo.org/records/8288500) · GitHub https://github.com/gicait/pLitter · paper arXiv:2401.14719
- **Made by:** Geoinformatics Center, Asian Institute of Technology (Bangkok)
- **Locations:** Pathumthani, Ubon Ratchathani, Chiang Rai (Thailand); Can Tho (Vietnam); Hanwella & Mawanella (Sri Lanka)
- **Size:** >13,000 images from vehicle-mounted cameras pointed at the street sides
- **Annotations:** COCO JSON, **bounding boxes only** (no masks)
- **License:** CC BY 4.0
- **Files:** `annotations.zip` (8.8 MB), `images.zip` (**13.7 GB**)
- **Class names:** **unverified** — not stated on Zenodo, GitHub or the abstract
- **Pretrained weights:** YOLOv5 weights in the GitHub releases (reported AP50 0.77)

**Action before committing to it:** download only `annotations.zip` (8.8 MB) and read the `categories` list. If the classes cannot be mapped to our 8 classes (e.g. a single "plastic" class), use it only for a class-agnostic "litter vs background" experiment or skip it.

**Storage warning:** 13.7 GB is nearly all of a free Google Drive (15 GB). Download it into the Colab runtime disk, extract, and keep only the subset you use on Drive.

## 3. Malaysian Trash Annotation (MTA) — Southeast Asian segmentation (Level 3)

- **Source:** https://huggingface.co/datasets/larmkaixian/malaysia-trash-annotation · Zenodo DOI 10.5281/zenodo.17862878
- **Size:** 1,532 images (train ~1,070 / val 306 / test 154), 2.72 GB
- **Annotations:** polygon masks (instance segmentation). Export format (COCO vs YOLO) **unverified**
- **License:** CC BY 4.0
- **Settings:** supermarkets (clean), roadside (weathered), food courts (occluded / deformed), Malaysia; 5 phone cameras
- **14 classes:** m-composite, m-glass, m-metal, m-paper, m-plastic-film, m-plastic-rigid, s-e-waste, s-hazardous, s-ikat-tepi, s-litter, s-organic, s-other, s-textile, s-cigarette-butt
- **Paper status:** under review (dataset build 2026-04-18), so cite the Zenodo DOI

### Proposed mapping to Samram AI classes (needs your approval)

| MTA class | → Samram class | Note |
|---|---|---|
| m-glass | 5 Glass | |
| m-metal | 3 Can & metal | |
| m-paper | 4 Paper & cardboard | |
| m-plastic-film | 1 Plastic bag & film | |
| m-plastic-rigid | **0 or 2 — ambiguous** | Mixes bottles with cups/containers. Cannot be split automatically |
| m-composite | **ambiguous** | e.g. drink cartons; check examples before deciding (4 or 7) |
| s-cigarette-butt | 6 Cigarette butt | Useful — TACO has few of these |
| s-ikat-tepi | **unknown** | Meaning not documented on the card; inspect images |
| s-organic, s-textile, s-e-waste, s-hazardous, s-other, s-litter | 7 Other | |

Because `m-plastic-rigid` breaks the bottle / other-plastic split, the safest uses are: (a) relabel those instances yourself in Roboflow, or (b) use MTA only for classes that map cleanly.

## 4. TrashNet — classification benchmark (Level 1)

- **Source:** https://github.com/garythung/trashnet · https://huggingface.co/datasets/garythung/trashnet
- **Size:** 2,527 images, resized to 512×384: glass 501, paper 594, cardboard 403, plastic 482, metal 410, trash 137
- **License:** MIT
- **Kaggle copy:** kaggle.com/datasets/feyzazkefe/trashnet (license **unverified**)
- **Limitation:** single objects on a plain white background — very different from street scenes. "plastic" cannot be mapped to "plastic bottle". Keep it as a **separate 6-class benchmark**, as the master brief already says.

## 5. RealWaste — optional second classification benchmark (Level 1)

- **Source:** UCI ML Repository id 908, https://archive.ics.uci.edu/dataset/908/realwaste (DOI 10.24432/C5SS4G), `realwaste.zip` 656.6 MB
- **Size:** 4,752 images at 524×524, from a landfill in Wollongong, Australia
- **Classes:** Cardboard 461, Food Organics 411, Glass 420, Metal 790, Miscellaneous Trash 495, Paper 500, Plastic 921, Textile Trash 318, Vegetation 436
- **License:** CC BY 4.0
- **Paper:** Single, Iranmanesh & Raad (2023), *Information* 14(12):633, DOI 10.3390/info14120633
- **Use:** P2 only — a harder, real-world classification benchmark if time allows.

## 6. Video data for Level 4 (tracking)

No public litter dataset with **tracking IDs** was found. Options:

- **Record your own clips (recommended):** 5–10 short clips (20–60 s) in Phnom Penh — fixed camera over a drain or riverside, plus a slow walk-through of a street. Count unique items by hand for each clip; that count is your ground truth for counting error. This is what the master brief already plans.
- **Floating Waste and Aquatic Vegetation (Banjarmasin, Indonesia):** https://data.mendeley.com/datasets/j26w4m645z — 1,577 frames from 24 river videos, YOLO boxes, 2 classes (floating waste, river vegetation), CC BY 4.0. Raw videos not included, no track IDs. Useful only as an extra river detection test.
- **RoLID-11K** (https://github.com/xq141839/RoLID-11K): 11,565 dashcam frames, 1 class "litter" — **unverified** (came from a secondary summary).

## 7. Considered and not recommended

| Dataset | Reason |
|---|---|
| Kaggle "Garbage Classification (12 classes)" (mostafaabla) | Household items, reportedly web-scraped; license unverified |
| Kaggle "garbage-classification-v2" (sumn2u) | Same issues; classes don't match ours |
| ZeroWaste | Recycling-plant conveyor belt, CC BY-NC 4.0 — wrong domain |
| UAVVaste, DroneWaste, AquaPlasticWaste | Drone/aerial view — wrong viewpoint for phone photos |
| PlastOPol (Zenodo 5829156) | Single "litter" class, boxes only |
| Cigarette-butt synthetic set (Immersive Limit) | Synthetic composites; non-commercial educational license |
| APLASTIC-Q (Zenodo 4552389) | Cambodian, but aerial 100×100 tiles — not comparable to street photos. Worth citing in the literature review |
| Thailand Litter Detection (Roboflow) | Page could not be read; license and classes unknown |

---

## Next steps

1. Approve the set above (or change it).
2. Download TACO (official) and TrashNet first — both are small.
3. Download pLitterStreet `annotations.zip` only and check its classes.
4. Decide the MTA mapping for `m-plastic-rigid`, `m-composite`, `s-ikat-tepi`.
5. Start Cambodian photo collection now — it takes the longest.

## Sources

- TACO: https://github.com/pedropro/TACO · https://zenodo.org/records/3587843 · https://arxiv.org/abs/2003.06975
- pLitterStreet: https://zenodo.org/records/8288500 · https://github.com/gicait/pLitter · https://arxiv.org/abs/2401.14719
- MTA: https://huggingface.co/datasets/larmkaixian/malaysia-trash-annotation
- TrashNet: https://github.com/garythung/trashnet · https://huggingface.co/datasets/garythung/trashnet
- RealWaste: https://archive.ics.uci.edu/dataset/908/realwaste
- Banjarmasin river: https://data.mendeley.com/datasets/j26w4m645z
- APLASTIC-Q: https://zenodo.org/records/4552389
- Waste dataset survey: https://github.com/AgaMiko/waste-datasets-review
