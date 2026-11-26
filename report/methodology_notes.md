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
