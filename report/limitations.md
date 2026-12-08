# Limitations and Threats to Validity

Written before the final results exist, so it describes risks in the design, not observed failures.
After the Colab runs, add the measured evidence for each point (e.g. per-class AP for rare classes)
from `experiments/metrics/final_results.json`.

## 1. Threats to validity

### Internal validity (is the measured difference caused by what we changed?)
- **One run per configuration.** Each experiment is trained once with seed 42. Differences smaller
  than the run-to-run variation of deep learning training (often 1–2 mAP points) may be noise. If time
  allows, repeat D1 with two more seeds to estimate this variation.
- **Same training budget, not equal tuning.** All YOLO runs share the same hyperparameters, and all
  classifiers share the same schedule. A model may do better with its own tuning. This is fair as a
  controlled comparison, but it is not "each model at its best".
- **Image size comparison (D4).** Uses batch 8 instead of 16 because of GPU memory. `nbs=64`
  accumulates gradients to keep the effective batch the same, but batch-norm statistics still differ.
- **Early stopping and checkpoint selection** use the validation split only. The test split is used once per final model.

### External validity (does it generalise to Phnom Penh?)
- **TACO is mostly European scenes**, photographed close up. Phnom Penh streets have different
  litter types, lighting, ground surfaces and clutter. TACO test scores are likely higher than real use.
- The **Cambodian subset is small** and comes from a few sites chosen by the team. A result on it
  describes those sites, not the city.
- **Videos** are short clips filmed by the team under the capture protocol (slow walking or panning).
  Counting accuracy on shaky, fast or crowded footage will be worse.
- **App reports** are uploaded opportunistically. Statistics and hotspots describe the uploads, not
  where litter actually is (the app states this).

### Construct validity (do the metrics measure what we claim?)
- **Coverage** is the share of image *pixels* covered by visible litter. It depends on camera distance,
  angle and zoom, and it ignores hidden litter. It is not the amount of litter on the ground.
- **Severity** combines coverage and count with thresholds proposed in the project brief. It has not
  been validated against human judgements or field surveys.
- **mAP** rewards localisation quality. A detector can find most litter yet score low because of strict
  IoU thresholds (mAP50-95) or annotation differences in TACO. This is why we also report mAP50,
  recall by object size and error types.
- **Manual counts** are the reference for counting, but people also miscount. A second counter's
  difference gives the human error level.
- **Class mapping**: 60 TACO categories were merged into 8 classes by hand (DATASET_DECISIONS.md).
  Ambiguous mappings (e.g. "Other plastic", "Other") add label noise.

### Statistical conclusion validity
- **Small test sets**: 150 TACO test images; some classes have fewer than 40 test objects (glass 32,
  plastic bottle 36). Per-class scores for these classes are uncertain.
- **Intervals and tests** are computed where per-item data exists: a paired bootstrap and a McNemar
  test for classification, a paired bootstrap and a Wilcoxon test for per-image coverage error, and a
  Wilcoxon test for per-clip counts when there are at least 6 clips. **mAP differences have no
  confidence interval**: that would need a per-image bootstrap of the whole evaluation, which is out
  of scope.
- **Few clips** (8–15 planned): counting results are reported per clip and conclusions are kept modest.
- **Several comparisons** are made; a single p-value near 0.05 should not be over-interpreted.

## 2. Model limitations

- **Measured:** D1 found 4.1% of tiny objects and 22% of small ones, against 43% of medium and large ones; cigarette butt and glass recall were 1.9% and 3.1%. 48% of its false positives were the right object with the wrong class.

- **Tiny objects**: 91% of cigarette butts and 44% of glass objects cover less than 0.1% of the image.
  Detection at 640 px struggles with them; D4 (1024 px) tests whether resolution helps.
- **Class imbalance**: 4.2:1 between the most frequent class (other plastic, 1,063 objects) and the least
  frequent (glass, 254). Class-weighted loss is used for classification; YOLO has no class weighting.
- **Visually similar classes**: plastic film vs paper, glass vs plastic bottles, "other plastic" vs "other".
- **Transparent and crushed items** and litter partly covered by leaves, water or sand.
- **No empty scenes in TACO**: every TACO image contains litter, so false positives on clean ground
  are not measured on TACO. The Cambodian clean scenes partly address this.
- **Tracking**: ID switches when the camera moves fast, objects leave and re-enter the frame, or
  detections flicker. Each switch adds a count. One-frame false positives are filtered by `min_track_frames`.
- **CPU speed**: the app runs on a laptop CPU. Video processing is slower than real time for long clips.

## 3. Data limitations

- **One duplicated image across splits (measured).** The validator of the full run found one image file with identical content in two splits. TACO likely contains the same photo twice under different names. It can affect at most one of 150 test images; a hash-based de-duplication before splitting would remove it.

- TACO: 1,500 images; licence CC BY 4.0. Annotations are crowd-sourced and contain inconsistencies.
- TrashNet: single objects on a white background, so it is an easy benchmark. Several photos of the same object
  may fall into different splits (no metadata to group them), which can make test accuracy optimistic.
- Cambodian data: few sites, annotated by the team (one annotator per image, no agreement measured).

## 4. System limitations

- SQLite with a single video worker: suitable for a demo, not for many simultaneous users.
- No user accounts or authentication; anyone with access to the server can upload and delete reports.
- Locations are only as accurate as the phone's GPS or the user's click on the map.
- Recycling advice is general guidance, not verified with Phnom Penh collectors (the app says so).

## 5. Ethical and privacy considerations

- Photos and videos can show people, faces and number plates. The capture protocol asks to avoid
  them, and clips with identifiable people are not published.
- Uploaded files are stored on the server; there is no automatic expiry.
- Hotspot maps could stigmatise neighbourhoods if presented as official measurements. The app labels
  them as user reports.
