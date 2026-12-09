// Builds report/presentation/Samram_AI.pptx and report/presentation/speaker_notes.md.
//   cd report/tools && npm install && node build_slides.mjs
// Slide text and speaker notes live in SLIDES below. Results that have not been measured yet are
// shown as yellow "PENDING" boxes: replace them with numbers from experiments/metrics/final_results.json.

import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import pptxgen from "pptxgenjs";

const require = createRequire(import.meta.url);
const JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPORT = path.resolve(HERE, "..");
const OUT_DIR = path.join(REPORT, "presentation");
const OUT = path.join(OUT_DIR, "Samram_AI.pptx");
const FIG = (f) => path.join(REPORT, "figures", f);
fs.mkdirSync(OUT_DIR, { recursive: true });

const THEME = {
  name: "Samram AI",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1E293B", lt1: "FFFFFF", dk2: "1D4F4A", lt2: "EFFAF8",
    accent1: "227A70", accent2: "EA580C", accent3: "16A34A", accent4: "DC2626", accent5: "2563EB", accent6: "94A3B8",
    hlink: "227A70", folHlink: "1D4F4A",
  },
};
const HEX = THEME.colors;
const PENDING_FILL = "FEF08A";
const CLASS_COLORS = ["1F77B4", "17BECF", "9467BD", "7F7F7F", "8C564B", "2CA02C", "FF7F0E", "D62728"];

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.title = "Samram AI";
pres.author = "Samram AI team";
pres.subject = "Litter detection, segmentation, tracking and mapping";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.333;

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.1, w: 11.7, h: 1.6, fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.9, w: 11.7, h: 2.6, fontSize: 18, color: C.background2, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 32, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Samram AI · RUPP · Introduction to AI and Machine Learning", options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.accent6, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent6, align: "right" },
});

// ------------------------------------------------------------------ building blocks
let n = 0;
const uid = (p) => `${p}_${++n}`;

function card(s, x, y, w, h, title, body, opts = {}) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.12, fill: { color: opts.fill ?? C.background2 }, line: { color: opts.line ?? C.background2 }, objectName: uid("card") });
  const runs = [];
  if (title) runs.push({ text: title, options: { bold: true, fontSize: opts.titleSize ?? 19, color: opts.titleColor ?? C.accent1, breakLine: true, paraSpaceAfter: 6 } });
  if (Array.isArray(body)) body.forEach((b, i) => runs.push({ text: b, options: { fontSize: opts.size ?? 16, color: C.text1, bullet: true, breakLine: i < body.length - 1, paraSpaceAfter: 6 } }));
  else if (body) runs.push({ text: body, options: { fontSize: opts.size ?? 16, color: C.text1 } });
  s.addText(runs, { x: x + 0.2, y: y + 0.15, w: w - 0.4, h: h - 0.3, valign: "top", isTextBox: true, margin: 0, objectName: uid("cardtext") });
}

function badge(s, x, y, label, color = C.accent1, size = 0.55) {
  s.addShape(pres.shapes.OVAL, { x, y, w: size, h: size, fill: { color }, line: { color }, objectName: uid("badge") });
  s.addText(label, { x, y, w: size, h: size, align: "center", valign: "middle", fontSize: 14, bold: true, color: C.background1, isTextBox: true, margin: 0, objectName: uid("badgetext") });
}

function bullets(s, items, x, y, w, h, size = 16) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 8 } })),
    { x, y, w, h, fontSize: size, color: C.text1, valign: "top", isTextBox: true, margin: 0, objectName: uid("bullets") });
}

function pending(s, x, y, w, h, text) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.1, fill: { color: PENDING_FILL }, line: { color: "CA8A04", dashType: "dash" }, objectName: uid("pending") });
  s.addText([{ text: "PENDING  ", options: { bold: true, color: "854D0E" } }, { text, options: { color: "713F12" } }],
    { x: x + 0.2, y, w: w - 0.4, h, fontSize: 14, valign: "middle", isTextBox: true, margin: 0, objectName: uid("pendingtext") });
}

function stat(s, x, y, w, value, label) {
  s.addText(value, { x, y, w, h: 0.9, fontSize: 40, bold: true, color: C.accent1, fontFace: THEME.headFontFace, isTextBox: true, margin: 0, objectName: uid("stat") });
  s.addText(label, { x, y: y + 0.9, w, h: 0.5, fontSize: 13, color: C.text1, isTextBox: true, margin: 0, objectName: uid("statlabel") });
}

function image(s, file, x, y, w, h) {
  if (fs.existsSync(FIG(file))) s.addImage({ path: FIG(file), x, y, w, h, sizing: { type: "contain", w, h }, objectName: uid("img") });
  else pending(s, x, y, w, 0.8, `figure ${file} not found`);
}

function flow(s, steps, y, opts = {}) {
  const gap = 0.3;
  const w = (W - 1.2 - gap * (steps.length - 1)) / steps.length;
  steps.forEach(([t, b], i) => {
    const x = 0.6 + i * (w + gap);
    card(s, x, y, w, opts.h ?? 1.9, t, b, { size: 15, titleSize: 17, fill: i === (opts.highlight ?? -1) ? "FFF7ED" : C.background2 });
    if (i < steps.length - 1) s.addShape(pres.shapes.CHEVRON, { x: x + w + 0.06, y: y + (opts.h ?? 1.9) / 2 - 0.15, w: 0.18, h: 0.3, fill: { color: C.accent1 }, line: { color: C.accent1 }, objectName: uid("arrow") });
  });
}

// ------------------------------------------------------------------ slides
const SLIDES = [];
const add = (section, title, build, notes, results = "None (design / method slide).") => SLIDES.push({ section, title, build, notes, results });

add("Introduction", "Samram AI", (s) => {
  s.addText([{ text: "Samram AI  ·  " }, { text: "សំរាម", options: { fontFace: "Khmer OS Siemreap", lang: "km-KH" } }, { text: " AI" }], { placeholder: "title" });
  s.addText([
    { text: "An Intelligent Computer Vision System for Litter Detection, Segmentation, Tracking and Environmental Mapping", options: { breakLine: true, paraSpaceAfter: 18 } },
    { text: "[Team member names and student IDs]  ·  Lecturer: [name]", options: { breakLine: true, fontSize: 15 } },
    { text: "Royal University of Phnom Penh · IT Engineering · Introduction to AI and Machine Learning", options: { fontSize: 15 } },
  ], { placeholder: "body" });
}, "Good morning. We are [names]. Our project is Samram AI — samram means rubbish in Khmer. It is a computer vision system that analyses photos and videos of litter: it finds each item, outlines it, measures how much of the scene it covers, counts items in videos, and puts confirmed reports on a map. We built it as four AI levels, each answering a harder question, and we will show you the experiments behind each one.");

add("Introduction", "Litter is a daily problem in Phnom Penh", (s) => {
  s.addText("Litter is a daily problem in Phnom Penh", { placeholder: "title" });
  card(s, 0.6, 1.5, 3.9, 2.3, "Streets and markets", "Plastic bags, bottles and food packaging collect around markets, roadsides and drains.");
  card(s, 4.72, 1.5, 3.9, 2.3, "Drains and rivers", "Litter that is not collected blocks drains and reaches rivers; land-based plastic is a major source of ocean plastic [Jambeck et al., 2015].");
  card(s, 8.84, 1.5, 3.9, 2.3, "Little data", "Nobody measures systematically what litter is where. Clean-ups are planned on impressions, not data.");
  pending(s, 0.6, 4.2, 12.1, 0.9, "add one local statistic on waste in Phnom Penh, with its source (e.g. a government or UNEP report).");
  s.addText("Phones are everywhere — a photo is the cheapest possible survey.", { x: 0.6, y: 5.5, w: 12.1, h: 0.6, fontSize: 20, italic: true, color: C.accent1, isTextBox: true, margin: 0 });
}, "Everyone here has seen litter around markets and along the river. The problem is not only the litter itself but that we have almost no data: where does it accumulate, what is it made of, is a place getting better or worse? Our idea is that everyone has a phone with a good camera, so if a computer can understand litter photos, every photo becomes a small survey.");

add("Introduction", "Problem statement", (s) => {
  s.addText("Problem statement", { placeholder: "title" });
  const items = [
    ["1", "Manual surveys are slow and subjective", "Counting litter by hand is rarely repeated and different people judge differently."],
    ["2", "AI models are trained on other countries", "Public litter datasets come mostly from Europe and North America; it is unknown how well they work on Cambodian streets."],
    ["3", "One label per photo is not enough", "A street photo holds many objects of different sizes; people want to know how much of the scene is covered."],
    ["4", "Videos over-count", "The same bottle appears in hundreds of frames; adding up detections counts it hundreds of times."],
  ];
  items.forEach(([k, t, b], i) => {
    const y = 1.5 + i * 1.3;
    badge(s, 0.6, y + 0.15, k);
    s.addText([{ text: t, options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } }, { text: b, options: { fontSize: 16, color: C.text1 } }],
      { x: 1.4, y, w: 11.3, h: 1.1, valign: "top", isTextBox: true, margin: 0 });
  });
}, "We turned this into four concrete problems. Manual surveys don't scale. Existing AI models were trained on foreign data. A single label per photo hides how much litter there is. And in video, naive counting multiplies every item by the number of frames it appears in. Each of our four AI levels addresses one of these.");

add("Introduction", "Proposed solution", (s) => {
  s.addText("Proposed solution", { placeholder: "title" });
  flow(s, [
    ["Phone photo or video", "Taken by a citizen, volunteer or student"],
    ["Four AI levels", "Classify, detect, segment, track (YOLOv8 + ByteTrack)"],
    ["Scores", "Item count, visible coverage %, severity, unique items in video"],
    ["Web application", "Results, recycling advice, map of confirmed locations, analytics"],
  ], 1.7, { h: 2.0, highlight: 1 });
  s.addText("Every result in the app comes from the same code and settings that were evaluated in the experiments.", { x: 0.6, y: 4.2, w: 12.1, h: 0.8, fontSize: 18, italic: true, color: C.accent1, isTextBox: true, margin: 0 });
}, "Our solution is a pipeline. A user uploads a photo or a short video. The AI levels find and outline litter, compute a coverage percentage and a severity level, and for videos count each item once. The web app shows the results, gives recycling advice and, if the user confirms the location, puts the report on a map. Important for us: the app uses exactly the same scoring code that we evaluated, so what we report is what users get.");

add("Introduction", "Project objectives", (s) => {
  s.addText("Project objectives", { placeholder: "title" });
  const obj = ["Clean 8-class dataset with leakage-free splits + a Cambodian test set", "Compare a CNN from scratch with transfer learning (Level 1)",
    "Train YOLOv8 detectors; study accuracy vs speed (Level 2)", "Segment litter, compute coverage and severity; masks vs boxes (Level 3)",
    "Count unique items in video with ByteTrack (Level 4)", "Deploy everything in a FastAPI + React web application"];
  obj.forEach((t, i) => {
    const x = 0.6 + (i % 3) * 4.12;
    const y = 1.6 + Math.floor(i / 3) * 2.5;
    badge(s, x, y, String(i + 1));
    s.addText(t, { x, y: y + 0.7, w: 3.8, h: 1.5, fontSize: 16, color: C.text1, valign: "top", isTextBox: true, margin: 0 });
  });
}, "These are our six objectives — one for the data, one for each AI level and one for the application.");

add("Introduction", "Research questions", (s) => {
  s.addText("Research questions", { placeholder: "title" });
  const rq = [["RQ1", "How does transfer learning affect classification performance compared with a CNN trained from scratch?"],
    ["RQ2", "What is the trade-off between detection accuracy and computational efficiency?"],
    ["RQ3", "Does locally collected Cambodian data improve detection in Cambodian environments?"],
    ["RQ4", "Does instance segmentation estimate visible litter coverage more accurately than bounding boxes?"],
    ["RQ5", "How effectively does object tracking reduce repeated counting in video?"]];
  rq.forEach(([k, t], i) => {
    const y = 1.5 + i * 1.05;
    badge(s, 0.6, y, k, C.accent1, 0.8);
    s.addText(t, { x: 1.65, y, w: 11, h: 0.8, fontSize: 18, color: C.text1, valign: "middle", isTextBox: true, margin: 0 });
  });
}, "Five research questions guide the experiments. Each one is answered by a controlled comparison where we change only one thing: the architecture, the model size or image size, the training data, the way we measure area, or the counting method.");

add("Method", "Four-level AI methodology", (s) => {
  s.addText("Four-level AI methodology", { placeholder: "title" });
  image(s, "diagram_four_levels.png", 0.6, 1.4, 12.1, 4.3);
  s.addText("Each level adds information: label → location → area → identity over time.", { x: 0.6, y: 6.0, w: 12.1, h: 0.6, fontSize: 18, italic: true, color: C.accent1, isTextBox: true, margin: 0 });
}, "This is the heart of the project. Level 1 asks what one object is. Level 2 finds all objects and their boxes. Level 3 outlines each object at pixel level so we can measure area. Level 4 follows objects through a video so we can count each one once. Every level reuses the same eight classes and the same data splits.");

add("Data", "Dataset overview", (s) => {
  s.addText("Dataset overview: TACO mapped to 8 classes", { placeholder: "title" });
  s.addChart(pres.charts.BAR, [{ name: "Objects", labels: ["Plastic bottle", "Bag & film", "Other plastic", "Can & metal", "Paper & card", "Glass", "Cigarette butt", "Other"], values: [335, 850, 1063, 544, 497, 254, 667, 574] }], {
    x: 0.6, y: 1.4, w: 7.6, h: 5.2, barDir: "bar", chartColors: CLASS_COLORS, showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, valAxisLabelFontSize: 10, catAxisLabelColor: HEX.dk1, valAxisLabelColor: "64748B",
    valGridLine: { color: "E2E8F0", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false, showTitle: true, title: "Annotated objects per class", titleFontFace: "+mn-lt", titleFontSize: 14, titleColor: HEX.dk2, catAxisOrientation: "maxMin",
    objectName: "class_chart",
  });
  stat(s, 8.7, 1.5, 4, "1,500", "images (TACO, CC BY 4.0)");
  stat(s, 8.7, 3.0, 4, "4,784", "polygon annotations, 60 → 8 classes");
  stat(s, 8.7, 4.5, 4, "4.2 : 1", "imbalance (other plastic vs glass)");
  s.addText("91% of cigarette butts cover < 0.1% of the image", { x: 8.7, y: 6.0, w: 4, h: 0.6, fontSize: 14, italic: true, color: C.accent2, isTextBox: true, margin: 0 });
}, "Our main dataset is TACO: 1,500 images with 4,784 polygon annotations. We mapped its 60 categories to eight classes that matter for disposal. Two facts shape all later results. First, imbalance: other plastic has four times as many examples as glass. Second, size: almost all cigarette butts are tiny, less than a thousandth of the image, which is very hard for any detector.",
"Measured from the annotations: 1,500 images, 4,784 objects; train/val/test 1,050/300/150 images; imbalance 4.2:1; 91.5% of cigarette butts and 44.5% of glass objects are tiny.");

add("Data", "Cambodian data collection", (s) => {
  s.addText("Cambodian data collection", { placeholder: "title" });
  card(s, 0.6, 1.5, 3.9, 2.5, "Capture", "Several sites (campus, market, street, riverbank), varied light and angles, ~10–15% clean scenes, no faces or plates.");
  card(s, 4.72, 1.5, 3.9, 2.5, "Annotate", "Roboflow polygons with the same 8 class names; exported without resizing or augmentation.");
  card(s, 8.84, 1.5, 3.9, 2.5, "Split by site", "Grouped by site/session so near-identical shots never cross splits: 55 / 15 / 30 %, test never trained on.");
  pending(s, 0.6, 4.4, 12.1, 1.0, "number of photos, sites, annotated objects and clean scenes actually collected; add 2–3 example photos.");
}, "To find out whether foreign data is enough, we collected our own photos in Phnom Penh. We grouped them by site, so photos taken a few seconds apart at the same place never end up in both training and test, which would make the test too easy. Thirty percent are kept as a Cambodian test set that is never used for training.");

add("Data", "Data preprocessing", (s) => {
  s.addText("Data preprocessing and leakage prevention", { placeholder: "title" });
  flow(s, [
    ["EXIF + resize", "Apply phone rotation; longer side ≤ 1,280 px"],
    ["Polygon labels", "COCO polygons → YOLO format; boxes derived from polygons"],
    ["Group-aware split", "70/20/10 by image; best of 500 seeded splits for class balance"],
    ["Crops for Level 1", "10% context, inherit their image's split, padded to square"],
    ["Validator", "Class IDs, coordinates, overlap by path and hash, crop leakage"],
  ], 1.6, { h: 2.4 });
  s.addText("The validator caught all 5 faults we planted in a test copy (bad class ID, unnormalised coordinates, duplicated image, identical file in two splits, crop leakage).",
    { x: 0.6, y: 4.4, w: 12.1, h: 1, fontSize: 18, color: C.text1, isTextBox: true, margin: 0 });
}, "Preprocessing is where many student projects accidentally cheat. We prevent data leakage in three ways: splits are made by image, so all objects of one image stay together; crops for classification inherit their image's split; and a validator checks for any image or identical file that appears in two splits. We tested the validator by planting five faults — it caught all five.");

add("Models", "Level 1: classification", (s) => {
  s.addText("Level 1: classification — scratch vs transfer learning", { placeholder: "title" });
  s.addTable([
    [{ text: "Model", options: { bold: true, fill: { color: C.background2 } } }, { text: "Start", options: { bold: true, fill: { color: C.background2 } } }, { text: "Params", options: { bold: true, fill: { color: C.background2 } } }, { text: "Training", options: { bold: true, fill: { color: C.background2 } } }],
    ["C1 Custom CNN", "random", "1.21 M", "4 conv blocks, Adam 1e-3, up to 40 epochs"],
    ["C2 MobileNetV2", "ImageNet", "2.23 M", "5 epochs head, then 15 fine-tuning last 4 blocks"],
    ["C3 EfficientNet-B0", "ImageNet", "4.02 M", "same two-stage schedule, last 3 blocks"],
  ], { x: 0.6, y: 1.5, w: 12.1, colW: [3, 1.8, 1.6, 5.7], fontSize: 15, color: HEX.dk1, border: { type: "solid", pt: 0.75, color: "CBD5E1" }, rowH: 0.55, objectName: "l1_table" });
  bullets(s, ["Class-weighted cross-entropy (rare classes count more)", "Model chosen by validation macro-F1, not accuracy", "Augmentation on training crops only"], 0.6, 4.0, 6.5, 1.8, 16);
  card(s, 7.4, 3.95, 5.3, 2.4, "Measured (test macro-F1)", ["TACO crops: scratch 0.242 → MobileNetV2 0.587 → EfficientNet-B0 0.674", "TrashNet: scratch 0.642 → MobileNetV2 0.832", "Pretraining helps most where data is scarce"], { size: 15, fill: "FFF7ED" });
}, "For Level 1 we compare a small CNN we designed and trained from zero with networks pretrained on ImageNet. The custom CNN has four blocks of two convolutions each, about 1.2 million parameters. For transfer learning we first train only the new final layer, then unfreeze the last blocks with a ten times smaller learning rate. Because classes are imbalanced, we weight the loss and select models by macro-F1.",
"TACO crops: C1 0.242, C2 0.587, C3 0.674 macro-F1. TrashNet: C1-TN 0.642 vs C2-TN 0.832. [PENDING] confidence intervals.");

add("Models", "Level 2: object detection", (s) => {
  s.addText("Level 2: object detection with YOLOv8", { placeholder: "title" });
  card(s, 0.6, 1.5, 6, 2.4, "How YOLOv8 works", "One pass over the image. Backbone extracts features, neck combines scales, head predicts class scores and box edges at every location (anchor-free). Non-maximum suppression removes duplicates.");
  card(s, 6.73, 1.5, 6, 2.4, "mAP in one sentence", "For each class, precision vs recall over all confidence levels; the area under that curve is AP. mAP50 counts a box as correct at IoU ≥ 0.5; mAP50-95 also rewards precise boxes.");
  s.addTable([
    [{ text: "Run", options: { bold: true, fill: { color: C.background2 } } }, { text: "Model", options: { bold: true, fill: { color: C.background2 } } }, { text: "Data", options: { bold: true, fill: { color: C.background2 } } }, { text: "Size", options: { bold: true, fill: { color: C.background2 } } }, { text: "Question", options: { bold: true, fill: { color: C.background2 } } }],
    ["D1", "YOLOv8n", "TACO", "640", "baseline"], ["D2", "YOLOv8s", "TACO", "640", "bigger model (RQ2)"],
    ["D3", "YOLOv8n", "TACO + Cambodian", "640", "local data (RQ3)"], ["D4", "YOLOv8n", "TACO", "1,024", "resolution (RQ2)"],
  ], { x: 0.6, y: 4.3, w: 12.1, colW: [1.2, 2, 3.2, 1.4, 4.3], fontSize: 14, color: HEX.dk1, border: { type: "solid", pt: 0.75, color: "CBD5E1" }, rowH: 0.42, objectName: "l2_table" });
}, "YOLO looks at the image once and predicts, at every location, which class is there and where the box edges are. We start from weights pretrained on COCO and fine-tune on our eight classes. The four runs each change one factor: D2 a bigger model, D3 adds Cambodian data, D4 a larger input image. We evaluate with mAP, plus error types and recall by object size.",
"Test mAP50: D1 0.181, D2 0.190, D4 0.222. CPU latency: 95, 227, 211 ms; GPU: 12, 14, 17 ms. D3 pending (Cambodian data).");

add("Models", "Level 3: instance segmentation", (s) => {
  s.addText("Level 3: instance segmentation and coverage", { placeholder: "title" });
  card(s, 0.6, 1.5, 6, 2.3, "YOLOv8-seg", "The detector also predicts 32 prototype masks for the whole image; each object gets 32 coefficients. Its mask = weighted sum of prototypes, cropped to its box (YOLACT idea).");
  card(s, 6.73, 1.5, 6, 2.3, "Visible coverage", "coverage = |union of all masks| / (W × H) × 100\nOverlaps count once; a pixel is inside a shape when its centre is.");
  bullets(s, ["Boxes include background around bottles lying diagonally or bags — RQ4 measures how much", "Ground truth from annotated polygons, same formula", "48 unit tests check exact areas and every threshold"], 0.6, 4.2, 7.2, 2.2, 17);
  card(s, 8.1, 4.1, 4.6, 2.3, "Measured on 150 test photos", ["Coverage error: masks 1.45 vs boxes 3.50 points", "95% CI of the gain: 1.32–2.94; p < 0.001", "Severity correct: 71% vs 64%"], { size: 15, fill: "FFF7ED" });
}, "Boxes tell us where objects are but not how much area they cover. YOLOv8-seg outlines each object at pixel level. Coverage is the union of all masks divided by the image area. We use the union so overlapping objects are not counted twice. We also found and fixed a subtle bug: a standard drawing routine made small objects 45 percent too large, so we use a pixel-centre rule and test exact areas.",
"S1 mask mAP50 0.199. Coverage MAE: masks 1.45, S1 boxes 3.50, D1 boxes 5.14 points; even hand-drawn boxes overestimate by 3.30. Severity agreement 71% (masks) vs 64% (boxes).");

add("Models", "Litter score", (s) => {
  s.addText("Litter severity score", { placeholder: "title" });
  const lv = [["Clean", "< 2%", "0 – 2", "16A34A"], ["Moderate", "2% to < 10%", "3 – 9", "EA580C"], ["Dirty", "≥ 10%", "≥ 10", "DC2626"]];
  s.addTable([
    [{ text: "Level", options: { bold: true, fill: { color: C.background2 } } }, { text: "Coverage", options: { bold: true, fill: { color: C.background2 } } }, { text: "Items", options: { bold: true, fill: { color: C.background2 } } }],
    ...lv.map(([l, c, k, col]) => [{ text: l, options: { bold: true, color: "FFFFFF", fill: { color: col } } }, c, k]),
  ], { x: 0.6, y: 1.6, w: 6.2, colW: [2, 2.4, 1.8], fontSize: 18, color: HEX.dk1, border: { type: "solid", pt: 0.75, color: "CBD5E1" }, rowH: 0.65, objectName: "sev_table" });
  card(s, 7.3, 1.6, 5.4, 2.6, "Final level = the worse of the two", "Example: 30% coverage but only 2 large items → coverage says Dirty, count says Clean → Dirty.\nThe first proposed rule rated this Moderate; a test documents the difference.", { size: 15 });
  s.addText("A transparent heuristic for one photo — not a validated pollution index. Thresholds are configurable.", { x: 0.6, y: 4.6, w: 12.1, h: 0.8, fontSize: 17, italic: true, color: C.accent1, isTextBox: true, margin: 0 });
}, "The severity combines two simple measures, the coverage and the number of items, each with three levels, and takes the worse of the two. We changed the original proposal because it would call a photo with 30 percent coverage and two big items only moderate. We are honest that these thresholds are a heuristic: they describe one photo and have not been validated against field surveys.");

add("Models", "Level 4: video tracking", (s) => {
  s.addText("Level 4: counting unique items with ByteTrack", { placeholder: "title" });
  flow(s, [
    ["Detect", "Detector on every frame (conf ≥ 0.10)"],
    ["Predict", "Kalman filter predicts each track's next box"],
    ["Match high", "Boxes ≥ 0.25 matched by IoU (Hungarian algorithm)"],
    ["Match low", "Weak boxes 0.10–0.25 keep partly hidden objects alive"],
    ["Count", "Tracks seen ≥ 3 frames; class by majority vote"],
  ], 1.6, { h: 2.3, highlight: 3 });
  stat(s, 0.6, 4.4, 5.5, "300 → 1", "one bottle seen in 300 frames is counted once (unit test)");
  pending(s, 6.6, 4.5, 6.1, 1.3, "counting MAE of tracking vs frame-by-frame on our clips, against manual counts.");
}, "A detector alone sees the same bottle in every frame. ByteTrack links detections over time: a Kalman filter predicts where each object moves, then detections are matched to predictions. Its special idea is the second matching step with low-confidence boxes, which are often objects that are partly hidden — this keeps their identity instead of starting a new one. We count each track once and compare with our own manual counts.",
"[PENDING] per-clip counts and MAE for tracking, busiest-frame and frame-sum; CPU vs GPU FPS.");

add("System", "System architecture", (s) => {
  s.addText("System architecture", { placeholder: "title" });
  image(s, "diagram_architecture.png", 0.6, 1.35, 12.1, 5.4);
}, "The system has a React frontend and a FastAPI backend. Models are loaded once at start-up. Photos go through validation and the segmentation model; videos become background jobs that the tracker processes. Reports and detections are stored in SQLite. The scoring and tracking code is shared with the experiments, and the model performance page reads the experiment result files directly, so no number is typed in by hand.");

add("System", "Web application demonstration", (s) => {
  s.addText("Web application", { placeholder: "title" });
  const pages = [["Image analysis", "Upload, masks and boxes, coverage, severity, recycling advice"], ["Video analysis", "Background job, tracked video, unique counts per class"],
    ["Litter map", "Only user-confirmed locations; colour by severity; filters"], ["Analytics", "Categories, severity, reports over time, hotspots"],
    ["Model performance", "Measured results from the experiment files"], ["Reliability", "124 automated tests; 30/30 end-to-end checks"]];
  pages.forEach(([t, b], i) => card(s, 0.6 + (i % 3) * 4.12, 1.5 + Math.floor(i / 3) * 2.2, 3.88, 1.9, t, b, { size: 16 }));
  s.addText("Live demo →", { x: 0.6, y: 6.0, w: 12.1, h: 0.5, fontSize: 18, bold: true, color: C.accent2, isTextBox: true, margin: 0 });
}, "Now a short live demo. [Switch to the browser.] I upload a photo, the app shows masks, the coverage and the severity, and recycling advice for each item. The photo has GPS, but the app only suggests it — I confirm, and it appears on the map. Then the video page with track IDs. If the demo fails, we have the recorded video as backup.",
"Software: 124 automated tests pass; 30/30 end-to-end checks against the running server (development models).");

add("Results", "Experimental results", (s) => {
  s.addText("Experimental results", { placeholder: "title" });
  s.addTable([
    [{ text: "Level", options: { bold: true, fill: { color: C.background2 } } }, { text: "Main metric", options: { bold: true, fill: { color: C.background2 } } }, { text: "Result", options: { bold: true, fill: { color: C.background2 } } }],
    ["1 Classification (C3, TACO crops)", "test macro-F1", "0.674  (TrashNet C2-TN: 0.832)"],
    ["2 Detection (D1 / D4)", "test mAP50", "0.181 at 640 px  /  0.222 at 1,024 px"],
    ["3 Segmentation (S1)", "mask mAP50; coverage MAE", "0.199;  1.45 points (boxes 3.50)"],
    ["4 Tracking (T1)", "counting MAE vs manual", { text: "PENDING", options: { fill: { color: PENDING_FILL } } }],
  ], { x: 0.6, y: 1.5, w: 12.1, colW: [4, 4.1, 4], fontSize: 17, color: HEX.dk1, border: { type: "solid", pt: 0.75, color: "CBD5E1" }, rowH: 0.65, objectName: "results_table" });
  s.addText("All numbers come from experiments/metrics/final_results.json (generated by scripts/final_analysis.py).", { x: 0.6, y: 5.2, w: 12.1, h: 0.6, fontSize: 14, color: C.accent6, isTextBox: true, margin: 0 });
}, "These are the headline results on the held-out test sets. EfficientNet-B0 classifies cropped litter with a macro-F1 of 0.674. The detector finds litter with mAP50 0.181, rising to 0.222 with larger input images. TACO is hard: cluttered scenes and many tiny objects. Segmentation and tracking results follow once those runs are finished.",
"Classification C3 0.674, C2-TN 0.832; detection D1 0.181, D4 0.222 mAP50. [PENDING] segmentation and tracking.");

add("Results", "Model comparison", (s) => {
  s.addText("Model comparison (RQ1, RQ2, RQ4, RQ5)", { placeholder: "title" });
  if (fs.existsSync(FIG("fig_rq2_accuracy_vs_latency.png"))) image(s, "fig_rq2_accuracy_vs_latency.png", 0.6, 1.4, 7, 5);
  else pending(s, 0.6, 1.5, 7, 4.8, "insert report/figures/fig_rq2_accuracy_vs_latency.png and fig_rq1_classification.png after running scripts/final_analysis.py.");
  bullets(s, ["RQ1: transfer learning +0.43 macro-F1 on litter crops (0.242 → 0.674)", "RQ2: 1,024 px input: +22% mAP50 for 2.2× CPU time; YOLOv8s: +5% for 2.4×", "Tiny objects: only 4% found", "RQ4: masks halve the coverage error vs boxes (1.45 vs 3.50 pts)"], 8, 1.5, 4.7, 4.5, 16);
}, "This chart is the accuracy-speed trade-off. Moving right costs CPU time, moving up gains accuracy. A larger image (D4) bought much more accuracy than a larger model (D2) for about the same cost. That makes sense, because many litter items are tiny. For the app on a laptop CPU we use YOLOv8n at 640 px, about 10 images per second.",
"D1 0.122 / D2 0.130 / D4 0.159 mAP50-95 at 95 / 227 / 211 ms CPU latency.");

add("Results", "Cambodian dataset contribution", (s) => {
  s.addText("Does Cambodian data help? (RQ3)", { placeholder: "title" });
  card(s, 0.6, 1.5, 5.9, 1.9, "D1 — TACO only", "Evaluated on the Cambodian test photos it has never seen.");
  card(s, 6.83, 1.5, 5.9, 1.9, "D3 — TACO + Cambodian", "Same settings; Cambodian training photos added. Same Cambodian test photos.");
  pending(s, 0.6, 3.8, 12.1, 1.2, "mAP50 on the Cambodian test set for D1 vs D3, and TACO test mAP to check nothing was lost.");
}, "This is the comparison we care most about locally. Both models are tested on the same Cambodian photos; only D3 saw Cambodian training data. The test photos come from sites that were not in training. [State the measured difference and remember the test set is small.]",
"[PENDING] D1 vs D3 on the Cambodian test set.");

add("Conclusion", "Limitations and future work", (s) => {
  s.addText("Limitations and future work", { placeholder: "title" });
  card(s, 0.6, 1.5, 5.9, 4.6, "Limitations", ["One training run per setting", "TACO is mostly European scenes; small Cambodian set", "Tiny objects (cigarette butts) are hard", "Coverage = visible pixels, depends on the camera", "Severity thresholds not validated", "Counting needs slow, steady filming"], { size: 17 });
  card(s, 6.83, 1.5, 5.9, 4.6, "Future work", ["More Cambodian sites and annotators", "Several seeds; confidence intervals for mAP", "Tiling or higher resolution for tiny litter", "Validate severity with human ratings", "Mobile app for clean-up volunteers", "Repeated surveys to measure change"], { size: 17, titleColor: C.accent2 });
}, "We want to be clear about the limits. Each configuration was trained once, so small differences may be noise. Most training images are not from Cambodia. Tiny objects remain hard. Coverage measures what the camera sees, not the amount of waste, and our severity thresholds are a heuristic. Next steps would be more local data, repeated runs, and validating the score with people who do clean-ups.");

add("Conclusion", "Conclusion and Q&A", (s) => {
  s.addText("Conclusion", { placeholder: "title" });
  s.addText([
    { text: "Four AI levels — classify, detect, segment, track — each evaluated with controlled experiments", options: { bullet: true, breakLine: true, paraSpaceAfter: 8 } },
    { text: "Leakage-free data pipeline, a Cambodian test set and honest, reproducible results", options: { bullet: true, breakLine: true, paraSpaceAfter: 8 } },
    { text: "A working web application that never invents locations or numbers", options: { bullet: true, breakLine: true, paraSpaceAfter: 18 } },
    { text: "Thank you — questions?", options: { bold: true, fontSize: 24 } },
  ], { placeholder: "body" });
}, "To conclude: we built and evaluated four levels of computer vision for litter, with a data pipeline that prevents leakage, a local test set, and an application that uses exactly the evaluated models and rules. [Main finding in one sentence.] Thank you, we are happy to answer your questions.");

// ------------------------------------------------------------------ render
let current = null;
for (const sl of SLIDES) {
  if (sl.section !== current) {
    pres.addSection({ title: sl.section });
    current = sl.section;
  }
  const dark = sl === SLIDES[0] || sl === SLIDES[SLIDES.length - 1];
  const s = pres.addSlide({ masterName: dark ? "DARK" : "CONTENT", sectionTitle: sl.section });
  sl.build(s);
  s.addNotes(`${sl.notes}\n\nMeasured results on this slide: ${sl.results}`);
}

await pres.writeFile({ fileName: OUT });

// pptxgenjs writes Office's stock palette; replace it with the project theme colours.
const zip = await JSZip.loadAsync(fs.readFileSync(OUT));
const themeFile = Object.keys(zip.files).find((f) => /^ppt\/theme\/theme\d+\.xml$/.test(f));
let xml = await zip.file(themeFile).async("string");
for (const [k, v] of Object.entries(THEME.colors)) {
  xml = xml.replace(new RegExp(`<a:${k}>[\\s\\S]*?</a:${k}>`), `<a:${k}><a:srgbClr val="${v}"/></a:${k}>`);
}
xml = xml.replace(/<a:clrScheme name="[^"]*"/, `<a:clrScheme name="${THEME.name}"`);
// Khmer fallback fonts: the Khmer OS family is the standard on Cambodian computers.
xml = xml.replace(/(<a:majorFont>[\s\S]*?script="Khmr" typeface=")[^"]*"/, '$1Khmer OS Muol Light"')
  .replace(/(<a:minorFont>[\s\S]*?script="Khmr" typeface=")[^"]*"/, '$1Khmer OS Siemreap"');
zip.file(themeFile, xml);
for (const k of Object.keys(zip.files)) if (zip.files[k].dir) delete zip.files[k]; // folder entries break cloud co-editing
fs.writeFileSync(OUT, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));

// Speaker notes as a document
const md = ["# Samram AI — Presentation and Speaker Notes", "",
  "Generated by `report/tools/build_slides.mjs` together with `Samram_AI.pptx`. About 20 minutes: roughly 1 minute per slide, demo 3 minutes.", ""];
SLIDES.forEach((sl, i) => md.push(`## Slide ${i + 1} — ${sl.title}`, "", `**Section:** ${sl.section}`, "", `**Speaker notes:** ${sl.notes}`, "", `**Measured results:** ${sl.results}`, ""));
fs.writeFileSync(path.join(OUT_DIR, "speaker_notes.md"), md.join("\n"));
console.log(`wrote ${OUT} (${SLIDES.length} slides) and speaker_notes.md`);
