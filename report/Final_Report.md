---
title: "Samram AI: An Intelligent Computer Vision System for Litter Detection, Segmentation, Tracking and Environmental Mapping"
khmer: "សំរាម AI"
course: "Introduction to Artificial Intelligence and Machine Learning"
department: "Department of Information Technology Engineering, Faculty of Engineering"
university: "Royal University of Phnom Penh"
authors: "[[PENDING: team member names and student IDs]]"
lecturer: "[[PENDING: lecturer name]]"
date: "[[PENDING: submission date]]"
---

# Acknowledgments {front}

[[PENDING: thank the lecturer, classmates who helped with data collection and annotation, and anyone else who supported the project.]]

We acknowledge the creators of the open datasets used in this work: the TACO dataset (Proença and Simões) and the TrashNet dataset (Thung and Yang). We also thank the developers of the open-source software the project relies on, in particular PyTorch, Ultralytics YOLOv8, ByteTrack, FastAPI and React.

# Abstract {front}

Visible litter on streets, markets and riverbanks is a daily environmental problem in Phnom Penh, but there is little data on where it accumulates and what it consists of. This project, Samram AI, builds and evaluates a computer vision system that analyses photos and short videos of litter. The work is organised as four progressive AI levels, each answering a harder question: image classification of single litter objects (a custom convolutional neural network trained from scratch compared with transfer learning from MobileNetV2 and EfficientNet-B0), object detection with YOLOv8, instance segmentation with YOLOv8-seg to measure the share of the image covered by litter and derive a severity level, and multi-object tracking with ByteTrack to count each litter item in a video only once. Models are trained on the public TACO dataset, mapped from 60 to 8 waste classes, and complemented by a locally collected Cambodian dataset that is used to test whether local data improves performance in Cambodian scenes. All data splits are group-aware to prevent leakage, and every experiment is logged with a fixed seed and configuration. The trained models are deployed in a full-stack web application (FastAPI and React) with image and video analysis, a map of user-confirmed report locations, an analytics dashboard and a page that displays the measured experiment results. On TACO litter crops, transfer learning raised the test macro-F1 from 0.242 (CNN trained from scratch) to 0.587 (MobileNetV2) and 0.674 (EfficientNet-B0); on the cleaner TrashNet photos the gain was smaller (0.642 to 0.832). The YOLOv8n detector reached a test mAP50 of 0.181; a larger input (1,024 px) raised it to 0.222 at 2.2 times the CPU latency, while the larger YOLOv8s model gained less than 0.01. Tiny objects such as cigarette butts and glass fragments were almost never detected. Instance segmentation estimated the visible litter coverage with a mean absolute error of 1.45 percentage points, against 3.50 for bounding boxes from the same model (paired 95% CI of the difference 1.32–2.94, p < 0.001), and rated 71% of test photos at the same severity as the ground truth. [[PENDING: counting results (RQ5).]] The report discusses the limitations of the data, the metrics and the severity heuristic, and outlines how the system could support community clean-up efforts in Cambodia.

**Keywords:** computer vision, deep learning, litter detection, YOLOv8, instance segmentation, ByteTrack, transfer learning, Cambodia

# List of Abbreviations {front}

| Abbreviation | Meaning |
|---|---|
| AI | Artificial Intelligence |
| AMP | Automatic Mixed Precision |
| AP | Average Precision |
| API | Application Programming Interface |
| BN | Batch Normalisation |
| CNN | Convolutional Neural Network |
| COCO | Common Objects in Context (dataset and evaluation protocol) |
| CPU / GPU | Central / Graphics Processing Unit |
| EXIF | Exchangeable Image File Format (photo metadata) |
| FN / FP / TP | False Negative / False Positive / True Positive |
| FPS | Frames Per Second |
| GPS | Global Positioning System |
| IoU | Intersection over Union |
| MAE | Mean Absolute Error |
| mAP | mean Average Precision |
| ML | Machine Learning |
| MOT | Multi-Object Tracking |
| ORM | Object-Relational Mapping |
| REST | Representational State Transfer |
| RQ | Research Question |
| SGD | Stochastic Gradient Descent |
| TACO | Trash Annotations in Context (dataset) |
| YOLO | You Only Look Once (detector family) |

# Chapter 1 — Introduction

## 1.1 Background

Plastic and other solid waste that escapes collection ends up on streets, in drains and in rivers, and a large share of land-based plastic waste eventually reaches the ocean [1]. Cambodia's cities have grown quickly, and waste collection and recycling have not always kept pace. In Phnom Penh, litter is a familiar sight around markets, roadsides and riverbanks. [[PENDING: add one or two local statistics on waste generation or collection in Phnom Penh with a reliable source, e.g. a government, UNEP or World Bank report.]]

Knowing *what* litter is present and *where* it accumulates helps clean-up groups, schools and local authorities decide where to act. Today this information is mostly collected by hand, if at all. Computer vision, the branch of artificial intelligence that extracts information from images, can recognise objects in photos and videos automatically. Phones with good cameras are everywhere, so an AI system that analyses citizen photos could make litter monitoring cheaper and more systematic.

## 1.2 Problem Statement

Manual litter surveys are slow, subjective and rarely repeated, so there is little consistent data on litter in Phnom Penh. Existing AI litter datasets and models were mostly built from images taken in Europe and North America [2], and it is unclear how well they work on Cambodian streets. A single image classifier is not enough either: a street photo contains many objects of different types and sizes, people want to know how much of the scene is covered, and a video shows the same object in many frames, so naive counting overestimates.

## 1.3 Project Motivation

The project combines a real local environmental problem with the core techniques of the course: supervised learning, convolutional neural networks, transfer learning, model evaluation and deployment. Building the system in four levels lets us study each technique on its own, compare alternatives with controlled experiments, and see how the pieces fit into a usable application.

## 1.4 Research Objectives

1. Prepare a clean, documented litter dataset with eight waste classes and leakage-free splits, and collect a small Cambodian dataset.
2. Compare a CNN trained from scratch with transfer-learning classifiers for single litter objects.
3. Train and evaluate YOLOv8 detectors and study the trade-off between accuracy and speed, model size and input resolution.
4. Train an instance segmentation model, compute visible litter coverage and a severity level, and compare mask-based with box-based coverage.
5. Count unique litter items in videos with ByteTrack and compare with frame-by-frame counting.
6. Deploy the models in a web application with image and video analysis, mapping, analytics and an evaluation page.

## 1.5 Research Questions

- **RQ1:** How does transfer learning affect litter classification performance compared with a CNN trained from scratch?
- **RQ2:** What is the trade-off between detection accuracy and computational efficiency?
- **RQ3:** Does adding locally collected Cambodian data improve detection performance on Cambodian environments?
- **RQ4:** Does instance segmentation provide more accurate visible litter coverage estimates than bounding boxes?
- **RQ5:** How effectively can object tracking reduce repeated counting in video footage?

## 1.6 Scope

In scope: eight waste classes; still photos and short videos (up to two minutes) taken with a phone; training on Google Colab's free GPU; a locally hosted web application for demonstration. Out of scope: physical waste quantities (weight or volume), underwater or aerial imagery, real-time city-wide deployment, user accounts, and validation of the severity level against official surveys.

## 1.7 Significance of the Project

The project delivers (1) a reproducible pipeline from raw annotations to deployed models, (2) controlled comparisons that answer five research questions with measured evidence, (3) a small Cambodian test set that measures how well public-data models transfer to local scenes, and (4) a working prototype that shows how citizen photos could feed a litter map. All code, configurations and experiment logs are in the project repository.

# Chapter 2 — Literature Review

## 2.1 Artificial Intelligence and Machine Learning

Artificial intelligence is the broad field of building systems that perform tasks normally requiring human intelligence. Machine learning is the part of AI in which a system learns a task from data instead of following hand-written rules. In supervised learning, which this project uses throughout, the model sees inputs together with correct outputs (labels), measures its error with a *loss function*, and adjusts its parameters to reduce that error, usually with gradient descent [3].

## 2.2 Deep Learning

Deep learning uses neural networks with many layers. Each layer transforms its input, and the network learns a hierarchy of features: early layers respond to edges and colours, later layers to shapes and object parts [4]. The parameters are learned with back-propagation and stochastic gradient descent. Deep networks need large amounts of data and computation, which is why pretrained models and GPUs are central to this project.

## 2.3 Computer Vision

Computer vision tasks differ in how much detail they output. Image *classification* assigns one label to a whole image. Object *detection* finds every object and returns a bounding box and class for each. *Semantic segmentation* labels every pixel with a class, and *instance segmentation* separates individual objects at pixel level. Multi-object *tracking* links detections of the same object across video frames. The four levels of Samram AI follow exactly this sequence.

## 2.4 Convolutional Neural Networks

A convolutional neural network (CNN) applies small learned filters (kernels) that slide over the image. Each filter computes a weighted sum of a small neighbourhood, so the same pattern is detected wherever it appears (weight sharing), and the number of parameters is far smaller than in a fully connected network. Pooling layers reduce the spatial size, and stacking layers increases the receptive field. AlexNet showed in 2012 that deep CNNs trained on GPUs greatly outperform earlier methods on ImageNet [5][6]. Batch normalisation and ReLU activations, used in our custom CNN, make deep networks train faster and more stably.

## 2.5 Transfer Learning

Transfer learning reuses a network trained on a large dataset (usually ImageNet [6]) as the starting point for a new task. Features learned in early layers are general and transfer well, while later layers are more task-specific [7]. A common recipe, used here, is to replace the final classification layer, train only that new head first, and then fine-tune the last blocks with a smaller learning rate. MobileNetV2 uses inverted residual blocks with depthwise separable convolutions to be fast on mobile devices [8]; EfficientNet scales depth, width and resolution together for a better accuracy-efficiency balance [9].

## 2.6 Object Detection and the YOLO Architecture

Two-stage detectors first propose candidate regions and then classify them; one-stage detectors predict boxes and classes in a single pass. YOLO ("You Only Look Once") framed detection as one regression problem over a grid and made real-time detection practical [10]. YOLOv8, released by Ultralytics, is a recent one-stage, anchor-free member of the family with a CSP-style backbone, a feature-pyramid neck and a decoupled head that predicts class scores and box coordinates separately [11]. It is available in sizes from nano (n) to extra-large (x). Detectors are evaluated with average precision (AP) at Intersection-over-Union thresholds, following the PASCAL VOC and COCO protocols [12][13].

## 2.7 Instance Segmentation

YOLACT introduced a fast way to add masks to a one-stage detector: the network predicts a small set of image-wide *prototype masks*, and for every detected object a vector of coefficients; the object's mask is the coefficient-weighted sum of the prototypes, cropped to its box [14]. YOLOv8-seg follows this idea, so masks add little computation on top of detection. Masks are evaluated with mask AP, which computes IoU between pixel masks instead of boxes.

## 2.8 Object Tracking

Tracking-by-detection runs a detector on every frame and associates the detections over time. SORT predicts each track's motion with a Kalman filter [15] and matches predictions with detections by IoU using the Hungarian algorithm [16][17]. ByteTrack improves association by also using *low-confidence* detections: after matching high-score boxes, unmatched tracks are matched again with low-score boxes, which often belong to partly hidden objects; this recovers objects and reduces fragmented tracks [18].

## 2.9 Existing Litter Detection Research

TACO (Trash Annotations in Context) provides 1,500 images with 4,784 polygon annotations in 60 categories, photographed in diverse outdoor settings [2]. TrashNet contains 2,527 photos of single objects on a white background in six classes and is a common classification benchmark [19]. Majchrowska et al. combined several public datasets into unified benchmarks and used a two-stage approach (EfficientDet for localisation, EfficientNet for classification), reporting up to 70% average precision for waste detection [20]. Studies on Southeast Asian street litter are fewer; pLitterStreet provides street-level plastic litter images from Asian cities [21]. To our knowledge no public dataset covers Phnom Penh, which motivates our local test set.

# Chapter 3 — Research Methodology

## 3.1 Research Design

The project is an experimental, quantitative study. Each research question is answered by a controlled comparison in which only one factor changes (architecture, model size, training data, input size, area estimate or counting method) while data splits, seed, training budget and evaluation stay the same. Every run has an identifier of the form `D1_yolov8n_taco_640_20261203` and an entry in the experiment log. Models are selected on the validation split; the test split is used once per final model.

![The four progressive AI levels of Samram AI](figures/diagram_four_levels.png)

## 3.2 Dataset Selection

TACO was chosen as the main dataset because it has polygon annotations (needed for segmentation), outdoor scenes with context, and an open licence. TrashNet is used as an external classification benchmark. Other candidates (pLitterStreet, Malaysian Trash Annotation, RealWaste and several Kaggle sets) were reviewed for licence, annotation type and relevance; the shortlist and licence notes are in `DATASETS.md`.

TACO's 60 categories were mapped to eight classes that matter for disposal: plastic bottle, plastic bag and film, other plastic, can and metal, paper and cardboard, glass, cigarette butt, and other. Ambiguous categories (for example "Plastic bottle cap", "Paper cup", which is usually plastic-lined, "Drink carton" and "Unlabeled litter") were documented and the decisions approved before training. The class list, colours and recycling guidance are defined once in `configs/classes.yaml` and reused by training, evaluation and the application.

## 3.3 Local Data Collection

[[PENDING: describe the Cambodian data collection as actually carried out — number of photos, number of sites and their types (campus, market, street, riverbank), dates, phone models, and the share of clean scenes.]]

Capture rules (from `DATASET_DECISIONS.md`): files are named `<site><nn>_<number>.jpg` so photos from the same site and session can be grouped; scenes vary in light, angle, distance and clutter; about 10–15% clean scenes are included; faces and number plates are avoided or blurred. Video clips for Level 4 are 10–30 s long, filmed while walking or panning slowly, and are used only for testing.

## 3.4 Annotation Methodology

Cambodian photos are annotated in Roboflow as instance segmentation polygons using exactly the eight class names. Exports use no resizing, auto-orientation, no augmentation and a single split, so that the project's own script makes the splits. [[PENDING: number of annotated objects, who annotated, and any quality check (e.g. a second person reviewing 10% of images).]]

For videos, the reference is a manual count of unique litter items per clip, done by watching each clip twice *before* running the model, so the model cannot influence the count.

## 3.5 Data Preprocessing

- **Orientation and size check.** EXIF orientation is applied and the image size is checked against the annotation.
- **Resizing.** Images are reduced so the longer side is at most 1,280 px (JPEG quality 92). This keeps enough detail for the 1,024 px experiment while fitting in Colab storage.
- **Labels.** COCO polygons are converted to YOLO polygon labels with coordinates normalised to 0–1. Ultralytics derives boxes from the polygons, so detection and segmentation use the same labels. Objects made of several separate parts are merged into one polygon; if that is not possible, the largest part is kept.
- **Classification crops.** For Level 1, each object is cropped from its box with 10% context padding. Crops smaller than 16 px are skipped and the longer side is capped at 384 px. At training time, crops are padded to a square (so objects are not stretched) and resized to 224 × 224.
- **Validation.** A validator checks class IDs, coordinate ranges, polygon areas, file existence, split overlap (by path and by file content hash) and crop leakage. It found all five faults planted in a test copy of the data.

## 3.6 Data Augmentation

Augmentation is applied to the training split only; validation and test images are only resized.

- **Classification:** horizontal flip (p = 0.5), rotation of ±15°, and colour jitter of 0.2 in brightness, contrast and saturation.
- **YOLO:** the Ultralytics defaults, written out in the configuration so they can be cited:
  - HSV jitter: hue 0.015, saturation 0.7, value 0.4
  - translation 0.1 and scale 0.5
  - horizontal flip 0.5
  - mosaic 1.0, switched off for the last 10 epochs so the final epochs see images like the test set

## 3.7 Dataset Splitting

TACO images are split 70/20/10 into train, validation and test (1,050 / 300 / 150 images; 3,328 / 934 / 522 objects). The split is *group-aware*: all objects and crops from one image stay in the same split. Among 500 seeded random splits (seed 42), the one whose class proportions are closest to the target ratios is kept, so rare classes appear in every split. Cambodian photos are grouped by site and session (the filename prefix) and split 55/15/30. The larger test share is used because this subset answers RQ3. The Cambodian test images are never used for training and are reported separately.

## 3.8 Model Selection

- **Level 1:**
  - a custom CNN trained from scratch (baseline)
  - MobileNetV2, ImageNet-pretrained (the main transfer model)
  - EfficientNet-B0, ImageNet-pretrained (optional)
- **Level 2:** YOLOv8n (nano), pretrained on COCO, as the baseline; YOLOv8s (small) for the size comparison.
- **Level 3:** YOLOv8n-seg.
- **Level 4:** the best Level 2 detector with ByteTrack.

Lightweight models were preferred because training runs on the free Colab GPU and the application runs on a laptop CPU.

## 3.9 Training Configurations

Table: Training settings shared by all runs of each family (configs/training.yaml)

| Setting | Classification | YOLO detection / segmentation |
|---|---|---|
| Seed | 42 | 42 |
| Input size | 224 × 224 | 640 (D4: 1,024) |
| Batch size | 32 | 16 (D4: 8; nominal batch 64) |
| Optimiser | Adam | SGD, momentum 0.937 |
| Learning rate | 1e-3 (scratch, head); 1e-4 (fine-tuning) | lr0 0.01 |
| Weight decay | 1e-4 | 5e-4 |
| Epochs | 40 (scratch); 5 head + 15 fine-tune | 100, early stop after 20 without improvement |
| Selection | best validation macro-F1, early stop after 7 | best validation fitness (Ultralytics) |
| Loss | class-weighted cross-entropy | box, class and distribution-focal losses (+ mask loss) |
| Other | AMP, dropout 0.5 / 0.2 | AMP, checkpoints every epoch to Google Drive |

Training runs on Google Colab (T4 GPU). Checkpoints are saved to Google Drive after every epoch, and an interrupted run resumes from its last checkpoint. Each notebook runs a short smoke test (one epoch on 10% of the data) before full training.

## 3.10 Experimental Design

Table: Planned experiments and the factor each one changes

| ID | Model | Training data | Image size | Compared with | Answers |
|---|---|---|---|---|---|
| C1 | Custom CNN (scratch) | TACO crops | 224 | — | RQ1 baseline |
| C2 | MobileNetV2 (ImageNet) | TACO crops | 224 | C1 | RQ1 |
| C3 | EfficientNet-B0 (ImageNet) | TACO crops | 224 | C2 | RQ1 (optional) |
| C1-TN / C2-TN | as C1 / C2 | TrashNet | 224 | each other | external benchmark |
| D1 | YOLOv8n | TACO | 640 | — | baseline |
| D2 | YOLOv8s | TACO | 640 | D1 | RQ2 |
| D3 | YOLOv8n | TACO + Cambodian | 640 | D1 | RQ3 |
| D4 | YOLOv8n | TACO | 1,024 | D1 | RQ2 |
| S1 | YOLOv8n-seg | TACO | 640 | boxes of S1 and D1 | RQ4 |
| S2 | YOLOv8s-seg | TACO | 640 | S1 | model size (optional) |
| S3 | YOLOv8n-seg | TACO + Cambodian | 640 | S1 | RQ3 |
| T1 | best detector + ByteTrack | — (own clips, test only) | 640 | frame-by-frame counting | RQ5 |

## 3.11 Evaluation Metrics

- **Accuracy, precision, recall, F1.** Precision = TP / (TP + FP) and recall = TP / (TP + FN); F1 is their harmonic mean. *Macro*-F1 averages F1 over classes, so rare classes count as much as frequent ones. It is the main classification metric because the classes are imbalanced.
- **IoU.** Area of overlap divided by area of union of a predicted and a true box (or mask).
- **mAP50 and mAP50-95.** AP is the area under the precision-recall curve of one class. mAP averages AP over classes. mAP50 counts a detection as correct at IoU ≥ 0.5; mAP50-95 averages over IoU thresholds 0.50 to 0.95 and also rewards precise localisation [13]. COCO AP for small, medium and large objects is also reported.
- **Error analysis.** At confidence 0.25 and IoU 0.5, false positives are split into background, wrong class, poor localisation and duplicates, and recall is measured by object size: tiny (< 0.1% of the image area), small (< 1%), medium (< 10%) and large.
- **Coverage error.** Coverage = |union of masks| / (W × H) × 100. Error = estimated − ground-truth coverage per test image. We report the mean absolute error (MAE, in percentage points), the bias (mean signed error), Pearson correlation and the pixel IoU of the litter region.
- **Counting error.** For each clip, |count − manual count|, then MAE, bias and mean absolute percentage error over clips.
- **Speed.** Batch-1 latency in milliseconds (or frames per second) on the T4 GPU and on CPU.
- **Uncertainty.** Paired bootstrap 95% confidence intervals (2,000 resamples) and paired tests where per-item data exists: McNemar for classification, Wilcoxon signed-rank for per-image coverage and per-clip counts [22][23].

## 3.12 Ethical Considerations

Photos and videos may show people, faces and vehicles. The capture protocol avoids them, clips with identifiable people are not published, and faces are blurred where needed. Dataset licences are respected and cited. The application never invents a location: GPS data from a photo is only suggested, and a report gets a location only after the user confirms it. Statistics are labelled as user reports, not as official measurements, to avoid stigmatising neighbourhoods. Recycling advice is presented as general guidance, because local acceptance has not been verified.

# Chapter 4 — AI Model Development

## 4.1 Level 1: Image Classification

The classifier receives one cropped litter object and predicts one of the eight classes. Crops come from the annotated boxes and inherit the split of their source image, so a crop and its image can never be in different splits.

### 4.1.1 Custom CNN Architecture

The baseline network has about 1.21 million parameters:

- **Feature extractor:** four blocks. Each block is two 3 × 3 convolution layers (each with batch normalisation and ReLU) followed by 2 × 2 max pooling. The blocks have 32, 64, 128 and 256 filters, and reduce a 224 × 224 input to 14 × 14 feature maps.
- **Pooling:** global average pooling turns each of the 256 feature maps into one number.
- **Classifier:** dropout (0.5), a 128-unit fully connected layer with ReLU, dropout again and an 8-way output layer.

It is trained from random initialisation with Adam (learning rate 0.001) for up to 40 epochs. The loss is cross-entropy weighted by inverse class frequency, so mistakes on rare classes cost more.

### 4.1.2 Transfer Learning

MobileNetV2 (about 2.23 M parameters with the new head) and EfficientNet-B0 (about 4.02 M) start from ImageNet weights. Their final classifier is replaced with dropout and an 8-way linear layer, and training has two stages:

1. **Head only (5 epochs, learning rate 0.001).** The pretrained backbone is frozen. Its batch-normalisation layers are kept in evaluation mode, so their ImageNet statistics are not disturbed.
2. **Fine-tuning (15 epochs, learning rate 0.0001).** The last four (MobileNetV2) or three (EfficientNet-B0) blocks are unfrozen and trained together with the head.

The checkpoint with the best validation macro-F1 is kept.

## 4.2 Level 2: Object Detection

YOLOv8n and YOLOv8s are fine-tuned from COCO-pretrained weights on the eight-class TACO data. The network divides the image into grids at three scales; for every location the head predicts class probabilities and the distances from that point to the four box edges (anchor-free). During training, a task-aligned assigner matches predictions to ground-truth objects. The loss combines classification (binary cross-entropy), box regression (Complete-IoU loss) and distribution focal loss. At inference, non-maximum suppression (IoU 0.7) removes duplicate boxes. Evaluation uses confidence 0.001 for mAP (the full precision-recall curve) and 0.25 for error analysis and the application.

## 4.3 Level 3: Instance Segmentation

YOLOv8n-seg adds a prototype branch that produces 32 mask prototypes, and each detection predicts 32 coefficients. The object mask is the weighted sum of the prototypes, cropped to the box and thresholded at 0.5. The extra loss is the per-pixel binary cross-entropy between predicted and ground-truth masks. Masks are produced at the original image resolution (`retina_masks`) so that the coverage is measured on the real pixel grid.

### 4.3.1 Coverage Calculation

Visible litter coverage = |M₁ ∪ M₂ ∪ … ∪ Mₙ| / (W × H) × 100, where Mᵢ are the predicted masks of all objects with confidence ≥ 0.25.

- **Union.** Pixels where objects overlap are counted once, so coverage can never exceed 100%.
- **Ground truth.** Computed the same way from the annotated polygons.
- **Pixel rule.** A pixel belongs to a shape when its *centre* is inside it. A standard polygon-drawing routine also fills boundary pixels; in our tests it made a 10 × 3 pixel object about 45% too large, so it was replaced. Unit tests check exact areas.
- **Boxes, for RQ4.** The same formula applied to boxes gives a box-based coverage. It always includes some background around non-rectangular objects.

### 4.3.2 Litter Scoring

The severity of one photo combines two levels (configs/scoring.yaml):

Table: Severity thresholds

| Level | Coverage | Item count |
|---|---|---|
| Clean | < 2% | 0–2 |
| Moderate | 2% to < 10% | 3–9 |
| Dirty | ≥ 10% | ≥ 10 |

The final level is the *worse* of the coverage level and the count level (`max_of_two`). An earlier rule ("Clean if coverage < 2% and count < 3; Moderate if coverage < 10% or count < 10; otherwise Dirty") rated a photo with 30% coverage but only two large objects as Moderate. The new rule rates it Dirty. The earlier rule is kept as an option, and a unit test documents the difference. The thresholds are a proposed heuristic for describing one photo, not a validated pollution index. Forty-eight unit tests check every boundary (for example 1.999%, 2.0%, 9.999% and 10.0%, and 2, 3, 9 and 10 items) and invalid inputs.

## 4.4 Level 4: Video Tracking

A detector alone sees the same bottle in every frame; adding up the per-frame counts would count it hundreds of times. Level 4 links detections over time with ByteTrack and counts track IDs:

1. **Detection.** The detector runs on every frame (or every second frame in T2) at confidence 0.10, ByteTrack's lower threshold.
2. **Prediction.** A Kalman filter predicts where each existing track moves (a constant-velocity model).
3. **First matching.** High-score detections (≥ 0.25) are matched to the predicted tracks by IoU with the Hungarian algorithm. Pairs with a matching cost above 0.8 are rejected.
4. **Second matching.** Tracks still unmatched are matched with the low-score detections (0.10–0.25), which keeps partly hidden objects on their track.
5. **Track life cycle.** Unmatched high-score detections (≥ 0.25) start new tracks. Lost tracks are kept for one second, then deleted.

The tracker is built directly from these settings rather than through Ultralytics' default tracking call. This guarantees ByteTrack with the same parameters in every library version.

How the counts are made:

- **Counting rule.** A track is counted if it was seen in at least three processed frames, which removes most one-frame false positives. Its class is the majority vote over its frames.
- **Counting line (optional).** A track can also be counted once when its box centre crosses a line drawn across the frame.
- **Baselines.** Two frame-by-frame counts are computed from the same detections: the sum over all frames, and the busiest single frame.

Twenty-eight unit tests cover:

- counting: an object seen in 300 frames is counted once
- the majority class vote
- line crossings, including the direction of crossing and touching the line without crossing it
- error metrics and the validation of the manual-count file

# Chapter 5 — System Design and Implementation

## 5.1 System Requirements

Functional:

- Analyse a photo: classes, masks, item count, coverage, severity and recycling advice.
- Analyse a video: unique counts per class, with an optional counting line.
- Store reports.
- Confirm a location and show reports on a map.
- Show statistics.
- Display the measured model results.

Non-functional:

- Run on a laptop CPU and respond within a few seconds for a photo.
- Validate all inputs and give clear errors.
- Never invent locations.
- Use the same scoring rules as the experiments.

## 5.2 System Architecture

![System architecture](figures/diagram_architecture.png)

The browser application (React and TypeScript, built with Vite and styled with Tailwind CSS) talks to a FastAPI REST API over HTTP and JSON. The API validates every upload and runs the AI services. It stores reports in a SQLite database through SQLAlchemy, and keeps the original and annotated media in a media folder. Model weights are loaded once at start-up and warmed up with one dummy prediction, so the first user request is not slow. Severity, coverage, class information and tracking come from the same modules and configuration files as the experiments (`scripts/scoring.py`, `scripts/tracking.py`, `configs/*.yaml`). The application therefore scores exactly as it was evaluated.

## 5.3 AI Inference Pipeline

![Photo analysis data flow](figures/diagram_dataflow.png)

For a photo, the API:

1. checks the file type, size and readability
2. applies the EXIF orientation and resizes to at most 1,280 px (the same preprocessing as the training data)
3. reads any GPS position as a *suggestion*
4. runs YOLOv8n-seg at confidence 0.25
5. computes the union coverage and the severity
6. draws masks and labels on a copy of the image
7. saves the report with one row per detection

The detection rows store the box in pixels (top-left x and y, width, height), the mask area in pixels and a simplified polygon. Videos are processed as background jobs: the upload returns immediately with the status "queued", and a single worker runs the Level 4 tracker. It re-encodes the annotated video to H.264 so browsers can play it, and stores one detection row per counted track.

## 5.4 Use Case Diagram

![Use cases of the web application](figures/diagram_usecase.png)

## 5.5 Database ERD

![Entity-relationship diagram](figures/diagram_erd.png)

The `reports` table holds one row per photo or video:

- media paths and image size
- the confirmed latitude and longitude, and where they came from (EXIF or the map)
- the EXIF suggestion, kept separately
- severity, coverage, item count, inference time and model version
- a JSON field with the severity breakdown or the video statistics
- a UTC timestamp and the job status

The `detections` table holds one row per object or track and references its report with a foreign key that deletes the detections together with the report. Indexes cover the fields used by the filters: media type, status, severity, date, location and class.

## 5.6 API Design

Table: REST API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | /api/predict/image | Analyse a photo (multipart upload; optional latitude and longitude) |
| POST | /api/predict/video | Upload a clip (optional counting line); returns a queued job |
| GET | /api/reports | List reports with filters (type, severity, class, dates, location, status) and pagination |
| GET | /api/reports/{id} | One report with all detections |
| PATCH | /api/reports/{id}/location | Save a confirmed location, or remove it |
| DELETE | /api/reports/{id} | Delete a report and its files |
| GET | /api/stats | Aggregated statistics computed from the stored records |
| GET | /api/health | Database and model status |
| GET | /api/classes, /api/config | Classes and recycling advice; upload limits and scoring thresholds |
| GET | /api/performance | Measured experiment results from the metric files |

Errors use standard status codes with a readable message:

- 415: unsupported file type
- 413: file too large
- 400: unreadable or empty file, or a video that is too long
- 422: invalid coordinates or counting line
- 404: unknown report
- 503: model not loaded

## 5.7 Backend Implementation

The backend is organised into layers:

- `api/`: routes and validation of the request parameters
- `schemas/`: Pydantic models that define the response format
- `models/`: SQLAlchemy tables
- `services/`: inference, annotation, media handling, reports, statistics, video jobs and performance files
- `core/`: settings, read from environment variables, and the database connection

Video jobs that were unfinished when the server stopped are marked as failed at the next start, so the user interface never waits forever. Thirty-four automated API tests use a fake model, so they run without trained weights. They cover:

- the response fields, persistence, filters and statistics
- validation of every kind of input
- EXIF rotation and GPS handling
- video jobs
- the real post-processing of Ultralytics outputs

## 5.8 Frontend Implementation

The frontend has six pages:

1. **Overview:** totals, recent reports and hotspots.
2. **Image analysis:**
   - drag-and-drop upload
   - masks and boxes drawn over the photo, highlighted on hover
   - original and annotated images side by side
   - the detection list with recycling advice
   - a severity explanation
   - the location panel
3. **Video analysis:** job status, the tracked video, unique counts per class and the optional counting line.
4. **Litter map:** Leaflet with OpenStreetMap tiles, markers coloured green, orange or red by severity, filters by date, severity and category, and optional hotspot areas.
5. **Analytics:** Chart.js charts of categories, reports over time, severity and hotspots.
6. **AI model performance:** tables and figures read from the experiment files.

API calls are kept in one service module, and every page handles loading, empty and error states.

For demonstrations there is also a live mode (`scripts/live_detect.py`). It reads a laptop webcam, a phone camera stream or a video file and draws each litter item's box (and outline with the segmentation model), its class name, confidence and track ID in real time. ByteTrack follows items between frames, and a panel shows how many *different* items of each class have been seen. It uses the same tracker settings as Level 4. [[PENDING: frame rate on the laptop CPU with the final model.]]

## 5.9 Geographic Visualisation

A report appears on the map only after the user confirms a location, either the photo's own GPS position or a point clicked on the map. A GPS position of (0, 0) is treated as missing. Nearby reports are grouped into hotspot cells of about 550 m. The map shows how many of the matching reports have a location, so it is clear that unlocated reports are not shown.

## 5.10 Application Screenshots

[[PENDING: insert screenshots taken with the final trained models — Overview, Image analysis result with masks, location confirmation, Video analysis result, Litter map with markers, Analytics, and Model performance. Suggested: run the app as described in README.md and capture each page at full width.]]

# Chapter 6 — Results and Discussion

All numbers in this chapter come from `experiments/metrics/` and `experiments/metrics/final_results.json`, generated by the notebooks and `scripts/final_analysis.py`. Results that have not been measured yet are marked as pending.

## 6.1 Dataset Statistics

![Objects per class and split, and object size distribution (TACO, 8 classes)](figures/fig_dataset_classes_sizes.png)

Table: Annotated objects per class and split, and share of tiny objects (TACO after mapping)

| Class | Total | Train | Val | Test | Tiny (< 0.1% of image) |
|---|---|---|---|---|---|
| Plastic bottle | 335 | 235 | 64 | 36 | 8.1% |
| Plastic bag & film | 850 | 570 | 151 | 129 | 9.2% |
| Other plastic | 1,063 | 742 | 213 | 108 | 29.6% |
| Can & metal | 544 | 369 | 115 | 60 | 24.8% |
| Paper & cardboard | 497 | 343 | 105 | 49 | 6.8% |
| Glass | 254 | 179 | 43 | 32 | 44.5% |
| Cigarette butt | 667 | 464 | 150 | 53 | 91.5% |
| Other | 574 | 426 | 93 | 55 | 52.8% |
| **Total** | **4,784** | **3,328** | **934** | **522** | |

Two properties of the data shape every later result:

- **Imbalance.** The most frequent class (other plastic, 1,063 objects) has 4.2 times as many objects as the least frequent (glass, 254). Glass and plastic bottle have fewer than 40 test objects each, so their per-class test scores are uncertain.
- **Object size.** 91.5% of cigarette butts and 44.5% of glass objects cover less than 0.1% of the image. These are the hardest objects for any detector at 640 px.

TACO also contains no image without litter, so false alarms on clean ground can only be measured on the Cambodian clean scenes.

For Level 1, 4,682 object crops were cut from the boxes (3,251 train / 914 validation / 517 test). 102 objects were too small for a useful crop (shorter side under 16 px) and were skipped, and 114 objects drawn as several separate polygon parts were merged into one outline. TrashNet was split 1,769 / 505 / 253 images.

The dataset validator reported one problem in the full run: one image file has identical content in two different splits. TACO most likely contains the same photo twice under two names, and our split is made by file. With 150 test images, this can affect at most one test image (0.7%). We report it rather than hide it; a hash-based de-duplication step before splitting would remove it in a future run.

[[PENDING: Cambodian dataset statistics — images, objects per class, sites, and split counts.]]

## 6.2 Classification Results (RQ1)

Table: Level 1 test results (TACO crops, 8 classes, 517 test crops; trained on a T4 GPU)

| Run | Model | Params (M) | Epochs (best) | Val macro-F1 | Test accuracy | Test macro-F1 | CPU ms / image |
|---|---|---|---|---|---|---|---|
| C1 | Custom CNN (scratch) | 1.21 | 22 (15) | 0.277 | 0.296 | 0.242 | 148.6\* |
| C2 | MobileNetV2 (ImageNet) | 2.23 | 20 (17) | 0.623 | 0.607 | 0.587 | 32.2 |
| C3 | EfficientNet-B0 (ImageNet) | 4.02 | 19 (12) | 0.688 | 0.698 | 0.674 | 34.4 |

\*C1 was trained on a Colab CPU runtime, because no GPU was available in that session: 22 epochs in 11.4 hours, without mixed precision. The training procedure and settings are otherwise identical, so its accuracy is comparable. Its CPU latency was measured on that different machine, though; the same architecture measured 80.7 ms in the TrashNet run (C1-TN). The C1 result was read from its saved `result.json` on Google Drive, because a Colab restart had dropped it from the exported table. The notebook code was fixed so finished runs are always re-exported. Epoch counts are the epochs actually trained: early stopping ended C1 after epoch 22 and C3 after epoch 19.

Table: External benchmark: TrashNet (6 classes, 253 test images)

| Run | Model | Epochs (best) | Training time | Test accuracy | Test macro-F1 | CPU ms / image |
|---|---|---|---|---|---|---|
| C1-TN | Custom CNN (scratch) | 40 (36) | 10.3 min | 0.668 | 0.642 | 80.7 |
| C2-TN | MobileNetV2 (ImageNet) | 20 (17) | 4.8 min | 0.850 | 0.832 | 24.1 |

**Transfer learning vs training from scratch (RQ1).** On the TACO litter crops, the CNN trained from scratch reached a macro-F1 of only 0.242, close to guessing among eight classes for several of them: glass F1 0.00, can & metal 0.05. Starting from ImageNet weights raised this to 0.587 with MobileNetV2 (+0.345) and 0.674 with EfficientNet-B0 (+0.432). The scratch model also over-predicted "plastic bottle": 91 of 517 crops, against 36 true bottles. This is a side effect of the class-weighted loss, because bottle is the second-rarest class. On TrashNet, transfer learning raised the test macro-F1 by 0.190 (from 0.642 to 0.832, +29.5%). It also used half the epochs and less than half the training time, and was faster on CPU: MobileNetV2's depthwise separable convolutions need fewer operations than our plain 3 × 3 convolutions. The gain from pretraining is much larger on TACO than on TrashNet. TACO crops are small, cluttered and varied, and 3,251 training crops are too few to learn good visual features from zero. TrashNet shows one centred object on a plain background, which a small network can learn from scratch. On the harder TACO crops, EfficientNet-B0 beat MobileNetV2 by 0.087 macro-F1 (0.674 vs 0.587). It has 80% more parameters but was only 7% slower on CPU.

![Test macro-F1 and accuracy of the classification runs](figures/fig_rq1_classification.png)

**Per class (C3, test F1):**
- Best: cigarette butt 0.83, other plastic 0.80, plastic bottle 0.78, can & metal 0.77, plastic bag & film 0.72.
- Weakest: paper & cardboard 0.53, other 0.52, glass 0.45.

The confusion matrix shows the main errors:
- **Glass** is often predicted as "other" (22%) or cigarette butt (16%). Many glass pieces are small, broken fragments.
- **Plastic bag & film** is predicted as paper & cardboard in 19% of cases. Both are flat, crumpled materials.
- **"Other"** is a mixed class by design (TACO's "unlabeled litter" is mapped to it), so it has no single typical appearance.

![EfficientNet-B0 (C3) confusion matrix on the test crops](figures/fig_c3_confusion.png)

**Overfitting.** The MobileNetV2 curves show clear overfitting during fine-tuning: training accuracy rises to 0.92 while validation accuracy stays around 0.65, and validation loss starts rising after about epoch 8. Early stopping on validation macro-F1 kept the epoch-17 checkpoint, so the reported test score is not taken from the most overfitted model. More data or stronger augmentation would be the usual remedies.

![MobileNetV2 (C2) training curves; the dashed line marks the switch from head training to fine-tuning](figures/fig_c2_curves.png)

The paired bootstrap confidence interval and McNemar test need the per-crop prediction files (`test_predictions.csv` on Google Drive). [[PENDING: copy them and run `python scripts/final_analysis.py --predictions <folder>`.]]

## 6.3 Detection Results (RQ2)

Table: Level 2 test results (TACO test split, 150 images)

| Run | Model | Size | mAP50 | mAP50-95 | AP small | GPU ms | CPU ms | Params (M) |
|---|---|---|---|---|---|---|---|---|
| D1 | YOLOv8n | 640 | 0.181 | 0.122 | 0.094 | 12.3 | 95.4 | 3.14 |
| D2 | YOLOv8s | 640 | 0.190 | 0.130 | 0.077 | 14.4 | 226.6 | 11.14 |
| D4 | YOLOv8n | 1,024 | 0.222 | 0.159 | 0.109 | 16.7 | 210.8 | 3.14 |

Latency is batch 1, measured on the Colab T4 GPU and on the Colab CPU. Training:
- D1 ran 93 epochs (best 65) in 50 min.
- D2 stopped early after 46 epochs (best 26) in 26 min.
- D4 ran 93 epochs (best 54) in 83 min.

The absolute scores are low. TACO is a difficult dataset: cluttered natural scenes, many tiny objects, only 1,050 training images, and eight merged classes with some label noise. The comparisons between runs are still meaningful, because all runs share the same data, splits and settings.

![Accuracy versus CPU latency of the detection runs](figures/fig_rq2_accuracy_vs_latency.png)

**Larger model (D2 vs D1).** YOLOv8s has 3.5 times the parameters and is 2.4 times slower on CPU, but gained only 0.009 mAP50 and 0.008 mAP50-95. It also stopped improving earlier (best epoch 26), which suggests the bigger model overfits the small training set sooner. A difference this small is likely within the run-to-run variation of a single training run.

**Larger input (D4 vs D1).** Training and testing at 1,024 px raised mAP50 by 0.041 (+22%), mAP50-95 by 0.037 (+30%) and COCO AP for small objects by 15%, at 2.2 times the CPU latency. The gain is concentrated on small-object classes: cigarette butt AP50 rose from 0.025 to 0.069 and glass from 0.013 to 0.070. Resolution helps more than model size because many litter items are tiny.

Table: Per-class test AP50 of the detection runs

| Class | D1 (n, 640) | D2 (s, 640) | D4 (n, 1,024) |
|---|---|---|---|
| Plastic bottle | 0.385 | 0.336 | 0.453 |
| Plastic bag & film | 0.195 | 0.282 | 0.268 |
| Other plastic | 0.312 | 0.295 | 0.347 |
| Can & metal | 0.320 | 0.351 | 0.339 |
| Paper & cardboard | 0.127 | 0.125 | 0.154 |
| Glass | 0.013 | 0.027 | 0.070 |
| Cigarette butt | 0.025 | 0.030 | 0.069 |
| Other | 0.073 | 0.074 | 0.077 |

![D1 training curves](figures/fig_d1_training.png)

The D1 training losses fall steadily. Validation mAP levels off around epoch 60–70, and the validation classification loss rises slightly after about epoch 45 (mild overfitting). The best checkpoint (epoch 65) was kept.

## 6.4 Segmentation Results and Coverage (RQ4)

Table: Level 3 segmentation results (TACO test split, 150 images)

| Run | Model | Mask mAP50 | Mask mAP50-95 | Box mAP50 | GPU ms | CPU ms | Params (M) |
|---|---|---|---|---|---|---|---|
| S1 | YOLOv8n-seg | 0.199 | 0.129 | 0.210 | 15.1 | 122.2 | 3.39 |
| S2 | YOLOv8s-seg | 0.208 | 0.142 | 0.209 | 16.4 | 361.0 | 11.79 |

Both runs trained for the full 100 epochs; S1's best epoch was the last one (S2: 82), so S1 might gain slightly from longer training. As with detection, the larger model added little accuracy (+0.008 mask mAP50) for three times the CPU time. S1 is therefore the model used in the application.

Table: Visible coverage and severity against the ground truth (150 test images; mean true coverage 5.79%)

| Coverage estimated from | MAE (percentage points) | Bias | Pixel IoU | Pearson r | Severity agreement |
|---|---|---|---|---|---|
| S1 masks | **1.45** | −0.85 | **0.63** | **0.91** | **71.3%** |
| S1 boxes (same detections) | 3.50 | +1.83 | 0.45 | 0.84 | 64.0% |
| D1 boxes (detector) | 5.14 | +3.02 | 0.41 | 0.68 | 66.0% |
| Ground-truth boxes vs ground-truth masks | 3.30 | — | — | — | — |

**Masks vs boxes (RQ4).** With the same model and the same detections, masks estimated coverage with less than half the error of boxes. The paired comparison per image shows:
- The mask error is lower by 2.05 percentage points (bootstrap 95% CI 1.32 to 2.94).
- The Wilcoxon signed-rank test gives p < 0.001.
- Masks were closer to the truth on 72% of the images.

Boxes are biased upwards (+1.83) because they include the background around bottles lying diagonally, crumpled bags and other irregular shapes. The last row shows this is a property of boxes, not of the model: even the hand-drawn ground-truth boxes overestimate coverage by 3.30 points on average, more than half the mean coverage itself. Masks are slightly biased downwards (−0.85) because litter the model misses adds no area.

![Estimated vs ground-truth coverage per test image, and coverage MAE of masks vs boxes (S1)](figures/fig_rq4_coverage.png)

Table: Severity from S1 masks vs severity from the ground truth (rows = ground truth, columns = predicted)

| Ground truth | Clean | Moderate | Dirty |
|---|---|---|---|
| Clean (59) | 46 | 13 | 0 |
| Moderate (59) | 17 | 41 | 1 |
| Dirty (32) | 4 | 8 | 20 |

Severity errors are almost always one level apart. Only 4 of 150 photos were two levels off, all true Dirty rated Clean. The typical cause is a large object the model misses entirely, such as glass bottles. In one test photo, two beer bottles cover 18.2% of the image, but the model found almost nothing (0.9% coverage), so a Dirty scene was rated Clean.

![S1 masks (coloured) against the ground-truth outlines (white); the bottom-left photo shows the missed glass bottles](figures/fig_s1_overlays.png)

## 6.5 Tracking Results (RQ5)

[[PENDING: table of clips with duration, manual count, tracking count, busiest-frame count and frame-sum count; MAE and bias per method; the repeat-count factor of frame summing; sensitivity of min_track_frames; CPU vs GPU processing speed. Figure: fig_rq5_counting.png. Describe ID switches seen in the annotated videos.]]

## 6.6 Impact of Cambodian Data (RQ3)

Table: Effect of adding Cambodian training data

| Metric | D1 (TACO only) | D3 (TACO + Cambodian) | Difference |
|---|---|---|---|
| mAP50, Cambodian test | [[PENDING]] | [[PENDING]] | [[PENDING]] |
| mAP50-95, Cambodian test | [[PENDING]] | [[PENDING]] | [[PENDING]] |
| mAP50, TACO test | [[PENDING]] | [[PENDING]] | [[PENDING]] |

[[PENDING: interpretation, with the caveat that the Cambodian test set is small and comes from a few sites.]]

## 6.7 Error Analysis

Error analysis of D1 on the test set (confidence ≥ 0.25, IoU ≥ 0.5):

Table: Types of false positives (D1, test set)

| False-positive type | Count | Share |
|---|---|---|
| Right place, wrong class | 127 | 48% |
| Background (no litter there) | 107 | 41% |
| Poor localisation (0.1 ≤ IoU < 0.5) | 19 | 7% |
| Duplicate box | 9 | 3% |

Table: Recall by object size (D1, test set)

| Object size (share of image area) | Recall |
|---|---|
| Tiny (< 0.1%) | 4.1% |
| Small (0.1–1%) | 22.0% |
| Medium (1–10%) | 42.7% |
| Large (≥ 10%) | 42.9% |

- **Wrong class is the largest error.** The model often finds the object but confuses similar materials (bag vs paper, the mixed "other" class).
- **Size matters most.** Almost no tiny object is found.
- **Lowest recall:** cigarette butt (1.9% of 53), glass (3.1% of 32) and "other" (7.3% of 55). These are exactly the classes with the most tiny objects.

![Typical and hardest D1 test images (white = ground truth, coloured = prediction)](figures/fig_d1_examples.png)

The hardest test images are close-ups of ground covered with many small items: 38 annotated objects in one photo, of which D1 found none at confidence 0.25.

![Per-class AP versus number of training objects, coloured by the share of tiny objects](figures/fig_class_imbalance_vs_ap.png)

Per-class AP50 is almost unrelated to how many training objects a class has (Spearman ρ = 0.12, p = 0.78). It is more strongly, negatively related to the share of tiny objects (ρ = −0.62, p = 0.10). With only eight classes this is indicative, not conclusive, but it agrees with the size analysis: for this dataset, object size limits detection more than class imbalance does. Plastic bottle has the second-fewest training objects but the highest AP, because bottles are usually large and distinctive.

## 6.8 Research Question Findings

- **RQ1:** Transfer learning improved litter classification substantially. On TACO crops, macro-F1 rose from 0.242 (from scratch) to 0.587 (MobileNetV2) and 0.674 (EfficientNet-B0). On TrashNet it rose from 0.642 to 0.832, with half the training epochs. The benefit is largest exactly where data is scarce and images are hard, which is the situation of a student project with local data. [[PENDING: bootstrap confidence intervals and McNemar test, which need the per-crop prediction files from a re-export of notebook 01.]]
- **RQ2:** For this dataset, input resolution is a better use of extra computation than model size. YOLOv8n at 1,024 px gained +0.041 mAP50 (+22%) for 2.2 times the CPU latency. YOLOv8s at 640 px gained only +0.009 for 2.4 times the latency. On a CPU, YOLOv8n at 640 px (about 10 images per second) is the practical choice for the application. The 1,024 px model is better for offline analysis or with a GPU. These are single runs without confidence intervals, so the D2 difference in particular may be noise.
- **RQ3:** [[PENDING]]
- **RQ4:** Yes. Instance segmentation estimated visible coverage more than twice as accurately as bounding boxes from the same model (MAE 1.45 vs 3.50 percentage points; paired 95% CI of the difference 1.32–2.94; p < 0.001). Masks also gave better severity agreement (71% vs 64%). Boxes overestimate coverage by design, by 3.3 points even when drawn by hand. The remaining mask error comes mostly from missed objects, not from imprecise outlines.
- **RQ5:** [[PENDING]]


## 6.9 Computational Performance

Table: Inference speed, batch 1 (Colab T4 GPU vs Colab CPU)

| Model | GPU ms (FPS) | CPU ms (FPS) | GPU speed-up |
|---|---|---|---|
| D1 YOLOv8n, 640 | 12.3 (81.6) | 95.4 (10.5) | 7.8× |
| D2 YOLOv8s, 640 | 14.4 (69.3) | 226.6 (4.4) | 15.7× |
| D4 YOLOv8n, 1,024 | 16.7 (60.1) | 210.8 (4.7) | 12.7× |
| S1 YOLOv8n-seg, 640 | 15.1 (66.3) | 122.2 (8.2) | 8.1× |
| S2 YOLOv8s-seg, 640 | 16.4 (61.1) | 361.0 (2.8) | 22.1× |
| C2 MobileNetV2 classifier | 8.1 | 32.2 | 4.0× |
| C3 EfficientNet-B0 classifier | 9.0 | 34.4 | 3.8× |

The application is usable without a GPU for photos: the segmentation model S1 needs about 0.12 s per image on CPU, and D1 about 0.1 s. For video, about 10 frames per second on CPU is slower than a 30 fps recording, so a 20 s clip takes about a minute; this is why video is processed as a background job. On a GPU, all detectors run faster than real time. [[PENDING: tracking FPS (T1).]]

Software testing results are summarised in Appendix C. All 124 automated tests pass, and the end-to-end check against a running server passed 30 of 30 checks with development models.

## 6.10 Limitations

The main threats to validity and limitations are listed in Appendix D, in summary:

- **One training run per configuration**, so small differences may be noise.
- **TACO is mostly European scenes**, and the Cambodian subset is small.
- **Coverage measures the visible share of pixels**, which depends on camera distance and angle.
- **Severity thresholds are not validated** against field surveys.
- **Several classes have few test objects** and many tiny objects.
- **mAP differences have no confidence intervals.**
- **Counting accuracy depends on slow, steady filming.**

# Chapter 7 — Conclusion and Future Work

## 7.1 Project Achievements

The project delivered:

- a leakage-free, documented eight-class litter dataset pipeline
- four progressive AI levels with controlled experiments for five research questions
- a coverage and severity method with exact pixel areas and 48 unit tests
- a ByteTrack-based counting method with 28 unit tests
- a full-stack web application that uses the trained models with the same rules as the evaluation, never invents locations, and displays only measured results

## 7.2 Main Findings

Transfer learning clearly outperformed training from scratch: on TACO litter crops macro-F1 rose from 0.242 to 0.674 (EfficientNet-B0), and on TrashNet from 0.642 to 0.832. For detection, a larger input image helped much more than a larger model (+22% mAP50 for YOLOv8n at 1,024 px vs +5% for YOLOv8s). The dominant failure is tiny objects: only 4% of objects under 0.1% of the image area were found. Instance segmentation measured visible coverage more than twice as accurately as boxes (MAE 1.45 vs 3.50 percentage points). [[PENDING: the findings for RQ3 and RQ5.]]

## 7.3 Environmental Relevance

A system like Samram AI could help volunteer groups and schools record litter consistently, compare sites over time and choose where to organise clean-ups. Coverage and item counts give a more objective description than "dirty" or "clean" alone, and the recycling advice connects detection to action. The data are user reports and must be interpreted as such.

## 7.4 Research Limitations

Results depend on a small, mostly non-Cambodian training set, single training runs and a heuristic severity rule. Counting was tested on a small number of short clips filmed by the team.

## 7.5 Potential Improvements

- Collect and annotate more Cambodian images from more sites, and measure the agreement between annotators.
- Repeat key runs with several seeds and bootstrap the mAP to obtain confidence intervals.
- Use tiling or higher input resolution for tiny objects such as cigarette butts.
- Validate the severity thresholds against human ratings.
- Add user accounts, moderation and automatic face blurring before public deployment.

## 7.6 Future Applications in Cambodia

Possible extensions include a mobile app for clean-up volunteers, regular surveys of the same routes to measure change over time, riverbank monitoring before the rainy season, and cooperation with local waste collectors to verify the recycling guidance.

# References {front}

[1] J. R. Jambeck, R. Geyer, C. Wilcox, T. R. Siegler, M. Perryman, A. Andrady, R. Narayan and K. L. Law, "Plastic waste inputs from land into the ocean," *Science*, vol. 347, no. 6223, pp. 768–771, 2015, doi: 10.1126/science.1260352.

[2] P. F. Proença and P. Simões, "TACO: Trash Annotations in Context for Litter Detection," arXiv:2003.06975, 2020. Dataset: https://github.com/pedropro/TACO, Zenodo doi: 10.5281/zenodo.3587843.

[3] I. Goodfellow, Y. Bengio and A. Courville, *Deep Learning*. Cambridge, MA: MIT Press, 2016.

[4] Y. LeCun, Y. Bengio and G. Hinton, "Deep learning," *Nature*, vol. 521, pp. 436–444, 2015.

[5] A. Krizhevsky, I. Sutskever and G. E. Hinton, "ImageNet classification with deep convolutional neural networks," in *Advances in Neural Information Processing Systems 25 (NeurIPS)*, 2012.

[6] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2009.

[7] J. Yosinski, J. Clune, Y. Bengio and H. Lipson, "How transferable are features in deep neural networks?" in *Advances in Neural Information Processing Systems 27 (NeurIPS)*, 2014.

[8] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. CVPR*, 2018. arXiv:1801.04381.

[9] M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," in *Proc. Int. Conf. Machine Learning (ICML)*, 2019. arXiv:1905.11946.

[10] J. Redmon, S. Divvala, R. Girshick and A. Farhadi, "You Only Look Once: Unified, real-time object detection," in *Proc. CVPR*, 2016. arXiv:1506.02640.

[11] G. Jocher, A. Chaurasia and J. Qiu, "Ultralytics YOLOv8," software, version 8.0.0, 2023. https://github.com/ultralytics/ultralytics (AGPL-3.0).

[12] M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn and A. Zisserman, "The PASCAL Visual Object Classes (VOC) challenge," *International Journal of Computer Vision*, vol. 88, pp. 303–338, 2010.

[13] T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár and C. L. Zitnick, "Microsoft COCO: Common objects in context," in *Proc. European Conf. Computer Vision (ECCV)*, 2014. arXiv:1405.0312.

[14] D. Bolya, C. Zhou, F. Xiao and Y. J. Lee, "YOLACT: Real-time instance segmentation," in *Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)*, 2019. arXiv:1904.02689.

[15] R. E. Kalman, "A new approach to linear filtering and prediction problems," *Journal of Basic Engineering*, vol. 82, no. 1, pp. 35–45, 1960.

[16] H. W. Kuhn, "The Hungarian method for the assignment problem," *Naval Research Logistics Quarterly*, vol. 2, pp. 83–97, 1955.

[17] A. Bewley, Z. Ge, L. Ott, F. Ramos and B. Upcroft, "Simple online and realtime tracking," in *Proc. IEEE Int. Conf. Image Processing (ICIP)*, 2016. arXiv:1602.00763.

[18] Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Weng, Z. Yuan, P. Luo, W. Liu and X. Wang, "ByteTrack: Multi-object tracking by associating every detection box," in *Proc. ECCV*, 2022. arXiv:2110.06864.

[19] G. Thung and M. Yang, "Classification of trash for recyclability status," CS229 project report, Stanford University, 2016. Dataset: https://github.com/garythung/trashnet.

[20] S. Majchrowska, A. Mikołajczyk, M. Ferlin, Z. Klawikowska, M. A. Plantykow, A. Kwasigroch and K. Majek, "Deep learning-based waste detection in natural and urban environments," *Waste Management*, vol. 138, pp. 274–284, 2022, doi: 10.1016/j.wasman.2021.12.001.

[21] pLitterStreet dataset, Zenodo, doi: 10.5281/zenodo.8288500; paper arXiv:2401.14719. [[PENDING: complete the author list from the arXiv page before submission.]]

[22] B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*. New York: Chapman & Hall, 1993.

[23] Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947.

# Appendix A — Training Configurations {front}

The complete settings are in the repository:

- `configs/training.yaml`: seed, paths, splits, preprocessing, and all classification and YOLO settings and experiments
- `configs/scoring.yaml`: severity thresholds and rule
- `configs/tracking.yaml`: ByteTrack thresholds, counting settings, T1/T2
- `configs/classes.yaml`: the eight classes with colours and recycling guidance
- `configs/taco_mapping.yaml`: the mapping from 60 TACO categories to 8 classes

[[PENDING: paste the software versions printed by notebooks/colab_environment_check.ipynb (cell 6).]]

# Appendix B — Additional Experiment Results {front}

The complete generated comparison tables are in `report/results/results_tables.md`, written by `scripts/final_analysis.py` from `experiments/metrics/`. Per-class precision, recall and F1 of every classification run are in `experiments/metrics/classification_per_class.csv`. Per-class AP and the error breakdown of every detection run are in `detection_per_class.csv` and `detection_errors.csv`. All training curves, confusion matrices and example predictions are in `experiments/plots/`, and are also shown on the application's Model performance page.

# Appendix C — Software Testing {front}

Table: Automated test suites (all passing on 2026-11-27)

| Suite | Tests |
|---|---|
| Scoring: coverage, severity, rasterisation | 48 |
| Tracking and counting logic | 28 |
| Live detection helpers | 6 |
| Classification result re-export | 2 |
| Backend API with a fake model | 34 |
| Frontend utilities | 6 |
| **Total** | **124** |

The end-to-end check (`scripts/e2e_check.py`) sends real HTTP requests to a running server. It passed 30 of 30 checks with development models. Training checkpoint recovery was tested by stopping runs and resuming them: YOLO continued from epoch 9 to 12, and classification continued from its saved checkpoint. Details are in `report/test_results.md`.

# Appendix D — Threats to Validity {front}

See `report/limitations.md` for the full list (internal, external, construct and statistical conclusion validity; model, data and system limitations; ethics).

# Appendix E — Repository Information {front}

- Repository: https://github.com/NuonVannsonleng/Samram-AI
- Structure:
  - `configs/`: settings
  - `scripts/`: data, training, evaluation and analysis
  - `notebooks/`: one Colab notebook per level
  - `backend/`: FastAPI
  - `frontend/`: React
  - `tests/`: unit tests
  - `experiments/`: metrics and plots
  - `report/`: this report, figures and presentation
- How to run: see `README.md` (training in Colab; backend and frontend commands; tests).
- Experiment log: `EXPERIMENT_LOG.md`. Dataset decisions: `DATASET_DECISIONS.md`. Project status: `PROJECT_STATUS.md`.
