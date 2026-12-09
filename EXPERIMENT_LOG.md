# Experiment Log

One entry per training or evaluation run. Only record results that were actually measured.
Machine-readable copies go to `experiments/metrics/*.csv`.

ID format: `<id>_<model>_<data>_<imgsz>_<YYYYMMDD>` (C = classification, D = detection, S = segmentation, T = tracking).

## Planned experiments

| ID | Level | Model | Training data | Img size | Compares | Priority |
|---|---|---|---|---|---|---|
| C1 | 1 | Custom CNN (scratch) | TACO crops, 8 classes | 224 | baseline | P0 |
| C2 | 1 | MobileNetV2 (ImageNet) | TACO crops, 8 classes | 224 | transfer vs C1 | P0 |
| C3 | 1 | EfficientNet-B0 (ImageNet) | TACO crops, 8 classes | 224 | vs C2 | P2 |
| C1-TN / C2-TN | 1 | same as C1 / C2 | TrashNet, 6 classes | 224 | external benchmark | P1 |
| D1 | 2 | YOLOv8n | TACO | 640 | baseline | P0 |
| D2 | 2 | YOLOv8s | TACO | 640 | model size vs D1 | P1 |
| D3 | 2 | YOLOv8n | TACO + Cambodian | 640 | local data vs D1 | P1 |
| D4 | 2 | YOLOv8n | TACO | 1024 | resolution vs D1 | P2 |
| S1 | 3 | YOLOv8n-seg | TACO | 640 | main seg model | P0 |
| S2 | 3 | YOLOv8s-seg | TACO | 640 | vs S1 | P2 |
| S3 | 3 | YOLOv8n-seg | TACO + Cambodian | 640 | local data vs S1 | P1 |
| T1 | 4 | best detector (D1/D3) + ByteTrack, every frame | — (own clips are test only) | 640 | tracking vs frame counting | P0 |
| T2 | 4 | same, every 2nd frame | — | 640 | speed vs accuracy vs T1 | P2 |

All D/S experiments are evaluated on the same fixed test split, with the Cambodian test subset reported separately.

## Entry template

```
### <experiment id>
- Date / hardware: 
- Model / pretrained weights: 
- Dataset version and counts (train / val / test): 
- Seed / img size / batch / epochs / lr / optimizer: 
- Augmentation: 
- Software versions: 
- Training time: 
- Results (val): 
- Results (test): 
- Checkpoint location: 
- Observations: 
```

## Runs

All runs on Google Colab (Tesla T4 GPU), seed 42, settings from `configs/training.yaml`. Numbers from
`experiments/metrics/*.csv` (copied from the notebook result zips on 2026-12-08). Test = TACO test split
(150 images / 517 crops) unless stated.

### Dataset (notebook 00, 2026-11-28)
- TACO: 1,500 images, 4,784 objects → 8 classes; split 1,050 / 300 / 150 images; crops 3,251 / 914 / 517
  (102 objects too small for a crop, 114 multi-part objects merged). TrashNet: 1,769 / 505 / 253.
- Validation: **not VALID** — 1 image file with identical content appears in two splits (TACO duplicate).
  Affects at most 1 of 150 test images; documented in report §6.1 and limitations.md.

### C2_mobilenet_v2_taco8_224_20261129
- MobileNetV2, ImageNet; 5 epochs head + 15 fine-tuning (best epoch 17); 6.7 min; 2.23 M params.
- Val macro-F1 0.623 · test accuracy 0.607 · **test macro-F1 0.587** · CPU 32.2 ms/crop.
- Observation: clear overfitting in fine-tuning (train acc 0.92 vs val 0.65; val loss rising after epoch ~8).

### C3_efficientnet_b0_taco8_224_20261129
- EfficientNet-B0, ImageNet; 19 epochs (best 12, early stop in fine-tuning); 6.8 min; 4.02 M params.
- Val macro-F1 0.688 · test accuracy 0.698 · **test macro-F1 0.674** · CPU 34.4 ms/crop.
- Weakest classes: glass F1 0.45 (confused with other / cigarette butt), other 0.52, paper & cardboard 0.53.

### C1-TN_custom_cnn_trashnet6_224_20261129
- Custom CNN from scratch on TrashNet; 40 epochs (best 36); 10.3 min.
- Test accuracy 0.668 · **test macro-F1 0.642** · CPU 80.7 ms/image.

### C2-TN_mobilenet_v2_trashnet6_224_20261129
- MobileNetV2, ImageNet, on TrashNet; 20 epochs (best 17); 4.8 min.
- Test accuracy 0.850 · **test macro-F1 0.832** · CPU 24.1 ms/image.

### C1_custom_cnn_taco8_224_20261128
- Custom CNN from scratch; **trained on a Colab CPU runtime** (no GPU available; no AMP); 22 epochs (best 15,
  early stop) in 684 min.
- Val macro-F1 0.277 · test accuracy 0.296 · **test macro-F1 0.242** · CPU 148.6 ms/crop (CPU-only machine).
- Per class F1: cigarette butt 0.54, bag & film 0.40, other 0.28, bottle 0.27, other plastic 0.22, paper 0.17,
  can & metal 0.05, glass 0.00. Over-predicts plastic bottle (91 predictions, 36 true).
- Source: `result.json` in its Drive run folder, read on 2026-12-08: the row had been dropped from the exported
  table by a Colab restart, because finished runs were not re-exported. Fixed in `scripts/classification.py`.
- Logged `epochs_run` was 40 (the planned count, a logging bug, now fixed); the true count of 22 follows from
  early stopping (patience 7 after best epoch 15). C3's logged 20 is likewise 19.

### D1_yolov8n_taco_640_20261201
- YOLOv8n (COCO), 640 px, batch 16; 93 epochs (best 65, early stop); 50 min; 3.14 M params.
- **Test mAP50 0.181 · mAP50-95 0.122** · P 0.253 · R 0.244 · COCO AP small 0.094 / medium 0.082 / large 0.194.
- Latency batch 1: GPU 12.3 ms, CPU 95.4 ms.
- Errors (conf 0.25): FP 48% wrong class, 41% background; recall tiny 4.1%, small 22.0%, medium 42.7%, large 42.9%.

### D2_yolov8s_taco_640_20261201
- YOLOv8s (COCO), 640 px; 46 epochs (best 26, early stop); 26 min; 11.14 M params.
- **Test mAP50 0.190 · mAP50-95 0.130** · AP small 0.077 · GPU 14.4 ms, CPU 226.6 ms.

### D4_yolov8n_taco_1024_20261201
- YOLOv8n, 1,024 px, batch 8 (nbs 64); 93 epochs (best 54); 83 min.
- **Test mAP50 0.222 · mAP50-95 0.159** · AP small 0.109 · GPU 16.7 ms, CPU 210.8 ms.
- Largest gains on tiny-object classes (cigarette butt AP50 0.025 → 0.069, glass 0.013 → 0.070).

### S1_yolov8n-seg_taco_640_20261208
- YOLOv8n-seg (COCO), 640 px, batch 16; 100 epochs (best 100: still improving); 54 min; 3.39 M params.
- **Test mask mAP50 0.199 · mask mAP50-95 0.129** · box mAP50 0.210 · GPU 15.1 ms, CPU 122.2 ms.
- Coverage vs ground truth (150 test images): **MAE 1.45 pp** (boxes of the same model 3.50, D1 boxes 5.14;
  GT boxes vs GT masks 3.30); bias −0.85; pixel IoU 0.63; Pearson 0.91; severity agreement 71.3% (boxes 64.0%).
  Paired difference mask − box: −2.05 pp, 95% CI −2.94 … −1.32, Wilcoxon p < 0.001; masks better on 72% of images.
- Count MAE 2.07 (bias −1.29: under-counts). Errors: 0% recall for cigarette butts, 6% glass.

### S2_yolov8s-seg_taco_640_20261208
- YOLOv8s-seg, 640 px; 100 epochs (best 82); 59 min; 11.79 M params.
- Test mask mAP50 0.208 · mask mAP50-95 0.142 · GPU 16.4 ms, **CPU 361.0 ms** (3× S1).
- Coverage MAE 1.61 pp (boxes 3.52); severity agreement 76.0% (boxes 68.0%); count MAE 1.78.

### Pending
D3 (needs Cambodian data), S3 (needs Cambodian data), T1/T2 (notebook 04 + clips). Optional: re-run notebook 01
(CPU runtime is enough) to export the per-crop predictions for the RQ1 confidence intervals.
