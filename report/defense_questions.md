# Project Defence — Likely Questions and How to Answer Them

Each answer has an **Idea** (understand this, don't memorise it) and an **In our project** part (point to
what you actually did). Where the answer needs a measured number, it says *[measured]*. Take it from
`experiments/metrics/final_results.json`, and never guess.

---

### 1. Why is this an AI and machine learning project?
**Idea:** In ML, a system learns a task from examples instead of following hand-written rules. Nobody can write rules for what a crushed bottle looks like under every light and angle.
**In our project:** Every model learned from labelled examples: crops for classification, polygons for detection and segmentation. We measured how well they generalise to images they never saw, which is the core of ML.

### 2. Why did you choose CNNs?
**Idea:** Images have a local structure: nearby pixels belong together, and the same pattern (an edge, a bottle cap) can appear anywhere. A convolution reuses one small filter across the whole image. It therefore needs far fewer parameters than a fully connected network, and it finds a pattern wherever it is.
**In our project:** All our models are CNNs: our 1.2 M-parameter custom network, MobileNetV2, EfficientNet-B0, and the YOLOv8 backbone.

### 3. How does convolution work?
**Idea:** Slide a small grid of weights (for example 3 × 3) over the image. At each position, multiply the weights by the pixels under them and add the results. That sum is one output value. A filter that looks like an edge gives a large output where the image has that edge. Stacking layers (with ReLU between them, and pooling to shrink the size) builds from edges to textures, to parts, to objects.
**In our project:** Each block of our custom CNN is two 3 × 3 convolutions (with batch normalisation and ReLU) followed by max pooling. The image goes from 224 × 224 to 14 × 14, then global average pooling and the classifier.

### 4. What does a loss function do?
**Idea:** It turns "how wrong is the model?" into one number. Training changes the weights a little in the direction that lowers this number (gradient descent, with gradients computed by back-propagation).
**In our project:**
- *Classification:* cross-entropy, weighted so that mistakes on rare classes cost more.
- *YOLO:* a classification loss, a box loss (CIoU, which compares box overlap) and distribution focal loss.
- *Segmentation:* an extra per-pixel mask loss.

### 5. What is transfer learning?
**Idea:** Start from a network already trained on millions of images (ImageNet or COCO). Its early layers already detect edges and textures that are useful for any image. We replace the final layer and train on our small dataset. This needs less data and less time, and usually generalises better.
**In our project:**
1. Train the new head only, with the backbone frozen (5 epochs).
2. Unfreeze the last blocks and fine-tune with a 10× smaller learning rate, so the pretrained features are not destroyed.

RQ1 compares this with the same task trained from scratch: *[measured difference in macro-F1, with its CI]*.

### 6. Why did you choose YOLO?
**Idea:** YOLO is a one-stage detector: one pass gives every box and class, so it is fast enough for a laptop CPU and for video. YOLOv8 is well documented, supports detection, segmentation and tracking in one library, and comes pretrained on COCO.
**In our project:** The nano size was our baseline because the app runs on a CPU. RQ2 measured what the bigger model and the bigger input buy: *[measured mAP and latency]*.

### 7. How does YOLO learn to detect objects?
**Idea:** The image is divided into grids at three scales. For every grid point, the head predicts class scores and the distance to the four edges of a box. During training, an assigner decides which predictions should match which real objects (those that overlap well and score well). The loss pushes those predictions toward the true box and class, and pushes the others toward "background". At test time, non-maximum suppression keeps the best box per object.
**In our project:** Ultralytics YOLOv8, fine-tuned for up to 100 epochs, keeping the checkpoint with the best validation score.

### 8. What is the difference between classification and detection?
**Idea:** Classification gives one label for a whole image. Detection finds *every* object and gives each one a box and a label.
**In our project:** Level 1 classifies one cropped object. Level 2 finds all litter in a street photo.

### 9. What is the difference between detection and segmentation?
**Idea:** A box is a rectangle, so it includes background (think of a diagonal bottle or a crumpled bag). Instance segmentation gives each object its exact pixel outline.
**In our project:** Exact outlines let us measure the *area* covered. RQ4 measured how much boxes overestimate coverage: *[measured MAE masks vs boxes]*. Even perfect ground-truth boxes overestimate by *[measured]*.

### 10. What does mAP mean?
**Idea:**
- *Precision:* of the boxes the model drew, how many are correct.
- *Recall:* of the real objects, how many it found.
- *AP:* lower the confidence threshold step by step and plot precision against recall. AP is the area under that curve.
- *mAP:* AP averaged over the classes.
- *mAP50:* a box counts as correct if it overlaps the true box by at least 50% (IoU ≥ 0.5).
- *mAP50-95:* averaged over stricter thresholds too, so it also rewards precise boxes.

**In our project:** Our D1 test mAP50 is *[measured]* and mAP50-95 is *[measured]*. We also report recall by object size, because tiny objects are our weakest case.

### 11. How does ByteTrack work?
**Idea:** It follows objects from frame to frame:
1. A Kalman filter predicts where each tracked object will be next.
2. The new detections are matched to those predictions by box overlap (IoU). The Hungarian algorithm finds the best one-to-one pairing.
3. ByteTrack's special step: tracks still unmatched get a second chance with *low-confidence* detections. These are often partly hidden objects, so they keep their ID instead of being lost.
4. Only confident detections can start a new track. A track that is lost for more than one second is ended.

**In our project:** We count a track only if it lasts at least 3 frames. RQ5 compares this with counting frame by frame: *[measured MAE]*.

### 12. How did you prevent data leakage?
**Idea:** Leakage means the test data influenced training, directly or through near-duplicates. The test score then looks better than real performance.
**In our project:**
1. Splits are made by *image*: all objects of a photo stay in the same split.
2. Classification crops inherit their image's split.
3. Cambodian photos are grouped by *site and session*, so near-identical shots stay together.
4. A validator checks for the same image in two splits, by path and by file hash, and for crops whose source image is in another split. It caught all 5 faults we planted on purpose.
5. Models are selected on validation; the test split is used once per model.

### 13. How did you address class imbalance?
**Idea:** If one class has 4 times more examples, a model can score well by favouring it. Accuracy hides this.
**In our project:**
- We measured the imbalance: 4.2 : 1, other plastic vs glass.
- The split search keeps class proportions similar in every split.
- The classifier uses a class-weighted loss.
- We select and report with **macro-F1**, which treats every class equally, plus per-class AP.
- We checked whether per-class AP follows class frequency: *[measured Spearman ρ]*.

We are honest that YOLO itself does not reweight classes.

### 14. Did Cambodian data improve the model?
**Idea:** We compare two models that differ only in whether Cambodian photos were in training (D1 vs D3). Both are tested on the same Cambodian test photos, which come from sites neither model trained on.
**In our project:** *[measured mAP50 on the Cambodian test set, D1 vs D3, and the TACO test result to show nothing was lost]*. The Cambodian test set is small, so we present the result with caution.

### 15. Why did you choose these litter score thresholds?
**Idea:** We need a rule that is simple, transparent and testable. 2% and 10% coverage, and 3 and 10 items, come from the project proposal. They separate "a little" from "a lot" in a way people can understand.
**In our project:** We take the worse of the coverage level and the count level. The original rule called a photo with 30% coverage but two items only "moderate". We say clearly that this is a heuristic, not validated against field surveys. The thresholds are configurable, and 48 unit tests check every boundary.

### 16. How accurate is your coverage estimation?
**Idea:** Compare predicted coverage with coverage computed from the human-drawn polygons on the same test images.
**In our project:** The MAE is *[measured]* percentage points, with a bias of *[measured]*; boxes give *[measured]*. Coverage measures the *visible* share of the photo, so it depends on camera distance and angle. It is not the weight of the litter.

### 17. What happens when the model meets unknown litter?
**Idea:** A closed-set classifier must choose one of its known classes. It may put an unknown object in the nearest class, or miss it if the confidence is below the threshold.
**In our project:** The "other" class catches some unusual items. Low-confidence detections (below 0.25) are not shown. The error analysis shows how often the model confuses classes versus detecting background: *[measured]*. Better handling would need more classes and data.

### 18. What are your model's limitations?
Small and mostly European training data; small objects such as cigarette butts; classes that look alike (film vs paper, glass vs plastic bottles); one training run per setting; counting that depends on slow filming; and a severity rule that is not validated. See `report/limitations.md`.

### 19. What did you contribute beyond using pretrained models?
- The 60 → 8 class mapping with documented decisions, and the leakage-proof data pipeline and validator.
- A Cambodian dataset and a separate Cambodian test.
- Controlled experiments for five research questions, with statistical tests where possible.
- A custom CNN baseline.
- The coverage and severity method: exact pixel-centre areas (we found and fixed a bug that made small objects 45% too large), with 48 tests.
- The ByteTrack counting method with majority-vote classes and line crossing, with 28 tests.
- A full web application that uses exactly the evaluated code.

### 20. How could this system be improved?
More Cambodian data from more places, annotated by two people with their agreement measured; several training seeds and bootstrapped mAP; tiling or higher resolution for tiny objects; validating the severity score with clean-up volunteers; a mobile app; automatic face blurring and user accounts before any public use.

---

## Quick facts to know by heart (from the real data)

- TACO: 1,500 images, 4,784 objects; 60 categories mapped to 8 classes; split 1,050 / 300 / 150 images.
- Imbalance 4.2 : 1 (other plastic 1,063 vs glass 254); 91.5% of cigarette butts and 44.5% of glass objects are tiny (< 0.1% of the image).
- Seed 42; classification at 224 px, YOLO at 640 px (D4 at 1,024 px); confidence threshold 0.25.
- Tests: 122 automated tests, plus 30/30 end-to-end checks.
