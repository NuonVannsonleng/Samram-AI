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

_No runs yet._
