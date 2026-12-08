# Methodology Notes (draft material for the report)

Running notes per phase. Only completed experiments are described as completed; anything marked
*pending* has not been run yet.

---

## Phase 1 — Data preparation

See [../DATASET_DECISIONS.md](../DATASET_DECISIONS.md) for the full list of decisions.

- **Sources:** TACO (1,500 images, 4,784 objects, 60 categories, COCO polygons), TrashNet (2,527 images, 6 classes), Cambodian photos (*collection in progress*).
- **Label harmonisation:** 60 TACO categories merged into 8 project classes; ambiguous cases documented and approved.
- **Splitting:** whole images, 70/20/10, seeded search for class balance; crops inherit the split of their source image (prevents leakage); Cambodian photos grouped by site.
- **Preprocessing:** EXIF orientation applied and checked against annotation size; resize to ≤1280 px; one YOLO polygon per object.
- **Observations (from annotations):** class imbalance 4.2:1; 91% of cigarette butts cover <0.1% of the image; glass concentrated in 95 images; no empty scenes in TACO.

Suggested figures: `experiments/plots/class_distribution.png`, two annotation previews, the mapping table.

---

## Phase 2 — Level 1: Image classification

**Task.** Input: one cropped litter object. Output: one of 8 classes (TACO crops) or 6 classes (TrashNet).

**Concepts used**
- *Supervised learning*: each crop (features = pixels) has a label; the model learns a function from pixels to label.
- *CNN*: convolution filters slide over the image and respond to local patterns (edges → textures → parts). Pooling halves spatial size; deeper layers see larger regions.
- *Softmax + cross-entropy*: softmax turns 8 scores into probabilities; cross-entropy is small when the true class gets high probability.
- *Gradient descent / Adam*: weights move a small step (learning rate) against the gradient of the loss, one mini-batch (32 images) at a time; one epoch = one pass over the training set.
- *Transfer learning*: start from weights learned on ImageNet (1.28 M photos, 1,000 classes). Stage 1 trains only the new classifier layer (backbone frozen, used as a feature extractor); stage 2 fine-tunes the last blocks with a 10× smaller learning rate so the pretrained features are adjusted, not destroyed.
- *Overfitting*: training loss keeps falling while validation loss rises. Countered with augmentation, dropout, weight decay and early stopping on validation macro-F1.
- *Class imbalance*: inverse-frequency class weights in the loss; macro-F1 (every class counts equally) is the selection and headline metric, not accuracy.

**Models**

| | Custom CNN | MobileNetV2 | EfficientNet-B0 |
|---|---|---|---|
| Weights | random (from scratch) | ImageNet | ImageNet |
| Parameters | 1.21 M | 2.23 M | 4.02 M |
| Trainable, stage 1 / 2 | 1.21 M | head only / 1.54 M | head only / 3.17 M |
| Schedule | up to 40 epochs, lr 1e-3 | 5 head + 15 fine-tune epochs, lr 1e-3 → 1e-4 | same as MobileNetV2 |

Custom CNN layer by layer (input 3×224×224):

| Layer | Output | Params |
|---|---|---|
| Block 1: 2×(conv3×3, BN, ReLU) + max-pool | 32×112×112 | 10,208 |
| Block 2 | 64×56×56 | 55,552 |
| Block 3 | 128×28×28 | 221,696 |
| Block 4 | 256×14×14 | 885,760 |
| Global average pool | 256 | 0 |
| Dropout 0.5 → Linear 256→128 → ReLU → Dropout → Linear 128→8 | 8 logits | 33,928 |

**Fair-comparison controls.** Same splits, image size (224), preprocessing (pad-to-square, ImageNet normalisation), training-only augmentation (flip, ±15° rotation, colour jitter), class-weighted loss, batch size, optimiser family, early-stopping rule and seed for every model. Model selection uses validation macro-F1; the test set is evaluated once per final model.

**Measured outputs per run:** test accuracy, macro precision / recall / F1, per-class F1, confusion matrix, learning curves, correct/incorrect examples, parameters, model size, training time, inference time (GPU and CPU, batch 1).

**Status:** code tested on a 69-crop sample (CPU) — training, two-stage fine-tuning, early stopping, checkpoint resume and all plots work. *Full experiments C1, C2 (C3, C1-TN, C2-TN optional) pending in Colab.* No accuracy figures exist yet.

**Expected discussion points (to confirm or reject with real results)**
- RQ1: does transfer learning beat the from-scratch CNN on ~3,300 training crops? Measure, don't assume.
- Which classes are confused (e.g. plastic bottle vs other plastic, paper vs other)? Read from the confusion matrix.
- Cigarette-butt crops are tiny; check their per-class F1.
- TrashNet results are on a different, cleaner 6-class problem and are not directly comparable with TACO 8-class results.

**Likely lecturer questions**
1. *Why macro-F1 instead of accuracy?* With imbalanced classes a model can score high accuracy by favouring big classes; macro-F1 averages each class equally.
2. *What does freezing the backbone mean?* Its weights receive no gradient updates; only the new classifier layer learns. We also keep its BatchNorm statistics fixed.
3. *Why a smaller learning rate when fine-tuning?* Large steps would overwrite useful pretrained features.
4. *Is MobileNetV2 your own network?* No — the architecture and ImageNet weights are from torchvision; we replaced and trained the classifier and fine-tuned the last blocks. The custom CNN is our own design trained from scratch.
5. *Why pad instead of resizing directly?* Stretching changes the shape of long objects (straws, cigarettes), which is a key visual cue.

Suggested figures: CNN layer table, learning curves for C1 and C2 side by side, both confusion matrices, results table.

---

## Phase 3 — Level 2: Object detection

**Task.** Input: a full scene image. Output: for every litter object, a class, a confidence score and a bounding box.

**Concepts used**
- *Detection vs classification*: classification gives one label for a centred object; detection must also find *where* and *how many* objects are in a cluttered scene.
- *Bounding box & IoU*: IoU = overlap area / union area of two boxes. A prediction is a true positive when IoU with a same-class ground-truth box ≥ 0.5.
- *YOLOv8*: a single network pass (“you only look once”). Backbone (CSPDarknet/C2f) extracts features; neck (FPN+PAN) merges fine and coarse feature maps; an anchor-free head predicts class scores and box coordinates at three scales (strides 8/16/32). Loss = classification (BCE) + box (CIoU + distribution focal loss).
- *NMS*: removes overlapping duplicate boxes for the same object (keeps the most confident; IoU threshold 0.7).
- *Precision / recall / AP / mAP*: precision = correct detections / all detections; recall = found objects / all objects. AP = area under the precision–recall curve for one class; mAP = mean over classes. mAP50 uses IoU 0.5; mAP50-95 averages IoU 0.50–0.95 and rewards tight boxes.
- *Transfer learning*: start from COCO-pretrained YOLOv8 weights; the 80-class head is replaced by our 8 classes.

**Experimental design (controlled comparisons, one factor changed at a time)**

| Run | Model | Data | Img size | Batch | Compared with D1 to measure |
|---|---|---|---|---|---|
| D1 | YOLOv8n (3.1 M params with 8 classes) | TACO | 640 | 16 | — (baseline) |
| D2 | YOLOv8s | TACO | 640 | 16 | model size / accuracy–speed trade-off (RQ2) |
| D3 | YOLOv8n | TACO + Cambodian | 640 | 16 | effect of local data (RQ3) |
| D4 | YOLOv8n | TACO | 1024 | 8 | image resolution, esp. small objects |

Shared settings: SGD, lr0 0.01, momentum 0.937, weight decay 5e-4, nominal batch 64 (gradient accumulation keeps D4's effective batch equal), ≤100 epochs, early stopping patience 20 on validation fitness, seed 42, AMP. Training-only augmentation: mosaic (off for last 10 epochs), scale 0.5, translate 0.1, horizontal flip, HSV jitter. Validation/test images are only letterboxed.
The same validation set selects the checkpoint for every run; final numbers come from the fixed TACO test split and, separately, the Cambodian test split.

**Measured per run:** box mAP50, mAP50-95, precision, recall, per-class AP; COCO AP for small/medium/large objects; error breakdown at confidence 0.25 (background false positives, wrong class, poor localisation, duplicates; recall by object size); batch-1 latency and FPS on GPU and CPU; parameters; model size; training time.

**Status:** pipeline tested locally on CPU with a 30-image sample (training, kill-and-resume, evaluation on both test sets, COCO size AP, error analysis, plots). *Experiments D1–D4 pending in Colab; no detection results exist yet.*

**What to look for when results arrive**
- D1 vs D2: how much mAP does ~3× more parameters buy, and at what latency cost?
- D1 vs D3 on the Cambodian test set (RQ3): does local data help on local scenes, without hurting TACO test?
- D1 vs D4: does 1024 px raise AP-small and cigarette-butt recall (91% of butts are < 0.1% of the image)?
- Error types: many background FPs → confusion with leaves/stones; many wrong-class FPs → class definitions overlap (e.g. bottle vs other plastic).

**Likely lecturer questions**
1. *How does YOLO learn to detect objects?* For each grid location it predicts boxes and class scores; the loss compares them with the ground-truth boxes assigned to that location (task-aligned assignment); gradient descent reduces box and class errors over many images.
2. *Why mAP and not accuracy?* Detection has no fixed number of predictions; accuracy is undefined. AP summarises the precision–recall trade-off over all confidence thresholds.
3. *Why does D4 use batch 8?* 1024 px images need ~2.5× the memory; nominal batch 64 accumulates gradients so the optimiser sees the same effective batch as D1.
4. *Isn't the model just pretrained YOLO?* The architecture and COCO weights are Ultralytics'; we built the dataset (class mapping, splits, Cambodian data), fine-tuned it to 8 litter classes, ran controlled experiments and the error analysis.

Suggested figures: D1 training curves, PR curve, normalised confusion matrix, example grid (typical vs hardest), comparison bar chart of mAP50 and latency for D1–D4.

---

## Phase 4 — Level 3: Instance segmentation, coverage and severity

**Task.** Input: a full scene image. Output: a pixel mask per litter object, plus per-image item count, visible coverage (%) and a severity level.

**Concepts used**
- *Semantic vs instance segmentation*: semantic labels pixels by class only (touching objects merge); instance gives each object its own mask, so objects can be both counted and measured.
- *YOLOv8-seg*: the detector plus a mask branch. A prototype network predicts 32 image-wide mask patterns; each detection predicts 32 coefficients; its mask is the weighted sum, cropped to its box and thresholded at 0.5. Extra loss: per-pixel binary cross-entropy between predicted and ground-truth masks.
- *Mask mAP*: AP where IoU is computed between masks instead of boxes.

**Coverage.** coverage = |union of predicted masks| / (image width × height) × 100, on masks at the original image resolution (Ultralytics `retina_masks`). The union counts overlapping pixels once. Ground truth uses the same formula on the annotated polygons. Rasterisation rule: a pixel is inside a shape when its centre is — this keeps areas exact; a drawing routine that also paints boundary pixels inflated a 10×3 px object by ~45% in testing.

**Severity (configs/scoring.yaml).** Coverage level: clean < 2%, moderate 2–<10%, dirty ≥ 10%. Count level (objects with confidence ≥ 0.25): clean 0–2, moderate 3–9, dirty ≥ 10. Final level = the worse of the two (`max_of_two`).
The first proposal (Clean if coverage < 2% AND count < 3; Moderate if coverage < 10% OR count < 10; else Dirty) rates a photo with 30% coverage and 2 objects as Moderate; it is kept as `rule: original` and a unit test documents the difference. Thresholds are configurable. This is a proposed heuristic describing one photo, not a validated environmental pollution index, and coverage depends on camera distance and angle.

**Unit tests** (`tests/test_scoring.py`, 48 tests, all passing): every threshold boundary (1.999/2.0/9.999/10.0 %, 2/3/9/10 objects), combined cases, the original-rule weakness, invalid inputs (negative, >100%, NaN, non-numeric, non-integer counts), overlapping masks not double-counted, exact areas for squares and tiny objects, clipping at image borders, mask/image shape mismatch.

**Experiments**

| Run | Model | Data | Purpose |
|---|---|---|---|
| S1 | YOLOv8n-seg | TACO | main segmentation model (P0) |
| S2 | YOLOv8s-seg | TACO | model size (optional) |
| S3 | YOLOv8n-seg | TACO + Cambodian | local data (when collected) |

Same shared YOLO settings, splits and test sets as Phase 3.

**RQ4 evaluation (segmentation vs boxes).** On every test image: ground-truth coverage from annotated polygons; estimated coverage from predicted masks, from predicted boxes of the same model, and from the D1 detector's boxes. Reported: coverage MAE and bias (percentage points), Pearson correlation, pixel IoU of the litter region, plus the inherent box overestimate (ground-truth boxes vs ground-truth masks). Also count MAE/bias and severity agreement with a 3×3 confusion matrix.

**Status:** pipeline tested locally on CPU with the sample dataset (training, mask/box evaluation, coverage, overlays; box-only path with D1). *S1–S3 pending in Colab; no segmentation or coverage results exist yet.* A 5-epoch sample model predicted one huge background mask on two images — a reminder to inspect overlays, not only averages.

**Likely lecturer questions**
1. *Why use the union of masks?* Overlapping objects would otherwise be counted twice and coverage could exceed 100%.
2. *Why are boxes worse for coverage?* A box includes background around non-rectangular objects (bottles lying diagonally, bags); the ground-truth box-vs-mask error measures this even for perfect boxes.
3. *How accurate is your coverage?* Answer with the measured MAE and bias on the test set and the overlay examples; note it measures visible area in the photo, not the physical amount of litter.
4. *Why these thresholds?* They are the project brief's proposal, chosen for interpretability; they are configurable and not validated against field surveys — a stated limitation.
5. *What if one big object covers 30%?* Under `max_of_two` it is Dirty because coverage alone reaches the dirty level.

Suggested figures: polygon → mask → coverage illustration, coverage scatter (masks vs boxes vs ground truth), coverage-error bar chart, severity confusion matrix, segmentation overlays.

---

## Phase 5 — Level 4: Video tracking and counting

**Task.** Input: a short video. Output: a track ID per object across frames, a per-class count of unique items, an annotated video, and processing speed. Question: how many *different* litter items appear in the clip?

**Why tracking is needed.** A detector works on single frames. A bottle visible for 10 s at 30 fps is detected up to 300 times, so adding frame counts (`frame_sum`) over-counts by orders of magnitude. Taking the busiest frame (`frame_max`) under-counts when the camera moves and the items are never all in view together. Tracking links detections of the same object over time, so each object is counted once.

**Concepts used**
- *Multi-object tracking by detection*: detect in every frame, then associate detections with existing tracks.
- *Kalman filter*: predicts each track's next box from its past motion (constant velocity) and corrects the prediction with the matched detection; it bridges short gaps.
- *IoU association + Hungarian algorithm*: the cost of pairing a track with a detection is 1 − IoU (fused with the detection score); the Hungarian algorithm finds the cheapest one-to-one assignment. Pairs with cost above `match_thresh` (0.8) are rejected.
- *ByteTrack* (Zhang et al., 2022): associates in two stages. High-score detections (≥ 0.25) are matched first; the remaining tracks are then matched to **low-score** detections (0.10–0.25), which are often partly hidden objects that other trackers discard. Only high-score detections (≥ 0.25) can start a new track. Lost tracks are kept for 1 s (`track_buffer`), then deleted. ByteTrack has no learned weights.
- *Tracking errors*: an **ID switch / fragmentation** gives one object two IDs (over-count); a **merge** gives two objects one ID (under-count).

**Design decisions**
- The tracker is built explicitly from `configs/tracking.yaml` instead of `model.track()`: Ultralytics 8.4 defaults to a different tracker, and versions before 8.4 scale the track buffer with frame rate differently. This keeps the method ByteTrack with identical settings in every 8.x version, and gives the raw detections for the frame-by-frame baseline from the same inference.
- The detector runs at conf 0.10 (ByteTrack's low threshold); the frame-by-frame baselines use conf ≥ 0.25, the same threshold as the image pipeline.
- A track is counted only if seen in ≥ 3 processed frames (removes one-frame false positives). Its class is the majority vote over its frames (tie → higher summed confidence → lower class ID). This value was fixed before any real clip was processed; the sensitivity table (1–12 frames) is computed afterwards from saved tracks, without re-running the model, and is reported as analysis, not used to pick the value.
- Optional counting line: a track is counted once when its box centre crosses the line segment (each track at most once, direction recorded).
- Speed = detector + tracker time per frame, excluding video decoding and drawing; the first 3 frames are excluded as warm-up.

**Evaluation.** Reference = manual count of unique items per clip (recorded before running the model; protocol in DATASET_DECISIONS.md §6). For each method (tracking, frame_sum, frame_max, line): absolute error, % error per clip, and MAE, bias and MAPE over clips. Per-class errors where per-class manual counts exist. Speed on T4 GPU and on CPU. With fewer than ~10 clips every clip is reported individually and conclusions are stated cautiously. Clips are test data only.

**Experiments**

| Run | Detector | Frames | Purpose |
|---|---|---|---|
| T1 | best Level 2 detector (D3 if trained, else D1) | every frame | main result (P0) |
| T2 | same | every 2nd frame | speed vs accuracy (P2) |

**Unit tests** (`tests/test_tracking.py`, 28 tests): one object over 300 frames counts once; min-frames filter; majority vote and tie-breaks; line crossing up/down, outside the segment, at the end point, touching without crossing, back-and-forth counted once, direction convention; error metrics including a 0-item clip; manual-count file validation (missing total, decimals, duplicates, class columns not adding up); config validation.

**Status:** pipeline tested locally on CPU with two synthetic panning clips made from still images (pipeline checks only, not results). *No real clips recorded or counted yet; T1/T2 pending in Colab.*

**Likely lecturer questions**
1. *Why not just count detections in each frame?* The same object appears in many frames; the frame-sum vs tracking comparison measures exactly this.
2. *What does ByteTrack add over simple IoU matching?* Motion prediction (Kalman filter) and the second matching stage with low-score boxes, which keeps partly hidden objects on the same ID.
3. *What happens when the camera moves?* Everything in the frame moves together; ByteTrack's constant-velocity Kalman filter copes with smooth, slow motion, which is why the capture protocol asks for slow walking or panning. Fast or shaky motion causes ID switches (over-count).
4. *How do you know the count is right?* Only by comparison with the manual count, reported per clip with MAE and bias; human counting is itself imperfect, so a second counter's difference is the noise floor.
5. *Why min 3 frames?* A fixed, simple rule against one-frame false positives; the sensitivity table shows how much the result depends on it.
6. *Can it run without a GPU?* Answer with the measured CPU FPS; if too slow, process every 2nd frame (T2) or a smaller image size.

Suggested figures: detections-per-frame vs cumulative unique tracks (timeline plot), counts per clip (manual vs tracking vs frame max vs frame sum), sensitivity of `min_track_frames`, one annotated frame with IDs and trails, CPU vs GPU FPS table.

---

## Phase 6 — Web application

**Architecture.** Browser (React + TypeScript, Vite, Tailwind, Leaflet, Chart.js) → FastAPI REST API → YOLO inference and post-processing (Ultralytics) → SQLite database (SQLAlchemy) and media folder → JSON results and annotated images/videos.

**Model serving.** Weights are loaded once when the server starts and warmed up with one dummy prediction, so the first user request is not slow (with the sample model on CPU: ~2.4 s for a cold first request, ~60 ms after warm-up). Photos use the selected segmentation model directly (the Level 1 classifier is an academic experiment and is not in the pipeline). Videos use the detector with ByteTrack from `scripts/tracking.py`, so the app and the Level 4 experiment count in exactly the same way. Video processing is a background job (one worker): the upload returns immediately with status `queued` and the page polls until `done` or `failed`.

**Consistency with the experiments.** Severity, coverage and class information come from the same code and config files as the evaluation (`scripts/scoring.py`, `configs/scoring.yaml`, `configs/classes.yaml`, `configs/tracking.yaml`). Photos are EXIF-rotated and resized to at most 1280 px, the same preprocessing as the training data. The confidence threshold is 0.25 as in the evaluation.

**Database.** `reports` (one per photo/video: media paths, image size, confirmed latitude/longitude and their source, EXIF suggestion, severity, coverage %, item count, inference time in ms, model version, details JSON, UTC timestamp, job status) and `detections` (class, confidence, box as top-left x/y + width/height in pixels, mask area in pixels, simplified polygon, tracking ID and frames seen for videos). Foreign key `detections.report_id → reports.id` with cascade delete; indexes on the fields used for filtering. MySQL is possible by changing `SAMRAM_DATABASE_URL`.

**Location policy.** EXIF GPS is returned as a *suggestion* and stored separately; a report gets a location only when the user confirms it or picks a point on the map. Photos without GPS are never given a position, so the map shows only real, confirmed locations. GPS (0, 0) is treated as a missing fix.

**Statistics.** Computed from the stored records on every request, so the dashboard always matches the database. Hotspots group located reports into ~550 m grid cells. The pages state that uploaded reports are an opportunistic sample, not a measurement of the whole city.

**Model performance page.** Reads only the CSV/JSON/PNG files written by the notebooks to `experiments/`; nothing is typed in. Before the Colab runs it shows "not run yet".

**Testing.** 32 API tests with a fake model (no weights needed): response fields, coverage and severity, persistence, invalid files/sizes/types/coordinates/lines, EXIF rotation, resizing, EXIF GPS suggestion vs confirmed location, filters and pagination, delete, statistics equal to stored records, video job success/failure/restart recovery, the performance file reader, and the real post-processing of Ultralytics outputs (union coverage of overlapping masks, box fallback for detectors, empty results). Manually tested end to end in a browser with the sample models.

**Likely lecturer questions**
1. *Why load the model at start-up?* Loading takes seconds; per-request loading would make every analysis slow.
2. *Why a background job for video?* Tracking a 30 s clip can take minutes on a CPU; an HTTP request would time out.
3. *How do you avoid fake locations?* EXIF is only suggested; saving needs user confirmation; no default or random coordinates are stored.
4. *Do the dashboard numbers match the database?* Yes — computed from the records on each request; a test checks it.
5. *Why is the classifier not used in the app?* Detection/segmentation already gives the class for every object; a second classifier would add latency and was a separate research question (RQ1).

---

## Addendum — Live detection mode

`scripts/live_detect.py` runs the trained detector or segmentation model on a live source (laptop webcam, phone camera stream, or a video file) and draws, in real time, each item's box (and outline for the segmentation model), class name, confidence and track ID. It uses the same ByteTrack settings as Level 4 (`configs/tracking.yaml`). A side panel counts *unique* items per class: tracks seen in at least 3 frames, with the class decided by majority vote. Detections between 0.10 and 0.25 confidence are used by the tracker to keep IDs stable but are not drawn. This is a demonstration feature; counting accuracy is measured offline in Level 4 (T1), not in live mode. Tested on a recorded clip with a pretrained COCO model (pipeline check); the live frame rate with the final model is still to be measured.
