# Samram AI — Demo Video Script (3–5 minutes)

Record after the final models are trained. Use the real app with the final weights. Screen-record at
1080p (Windows: Win + Alt + R, or OBS) with a clear voice-over. Prepare beforehand:
- one Cambodian street photo **with** GPS and one **without**
- one 15–20 s clip, filmed walking slowly
- a database that already holds a few reports, so the map and analytics are not empty

Delete test reports you don't want shown, and never show faces or number plates.

| Time | Screen | Voice-over (say it in your own words) |
|---|---|---|
| 0:00–0:20 | Title slide, then a photo of a littered street in Phnom Penh | "Litter is everywhere in Phnom Penh, but nobody measures where it is or what it is. Samram AI uses computer vision to turn a phone photo into data." |
| 0:20–0:40 | Four-level diagram (slide 7) | "We built four AI levels: classification, detection, segmentation and tracking. Each one answers a harder question." |
| 0:40–1:00 | Notebook 01 confusion matrix + Model performance page, Level 1 | "Level 1 classifies a single cropped object. Transfer learning from MobileNetV2 reached [macro-F1] compared with [macro-F1] for our CNN trained from scratch." |
| 1:00–1:40 | App → Image analysis → drop the photo → Analyse | "Here is a new photo. The segmentation model finds [N] items. Each has a class, a confidence score and a pixel mask. Hovering a row highlights the object." |
| 1:40–2:10 | Switch Masks & boxes / Annotated / side-by-side; scroll to the severity explanation and detection table | "Coverage is the union of all masks divided by the image area: [x]%. With [N] items, the severity is [level]: the worse of the coverage level and the count level. Each item gets recycling advice." |
| 2:10–2:35 | Location panel → "Use photo GPS" → open Litter map, click the marker | "The photo has GPS, but we never save a location without confirmation. After I confirm, the report appears on the map, coloured by severity." |
| 2:35–3:20 | Video analysis → upload the clip with the bottom counting line → wait → play the tracked video | "For video, ByteTrack gives every object an ID. The clip has [M] unique items. Adding up detections frame by frame would give [frame_sum], which is why tracking matters." |
| 3:20–3:50 | Analytics page; then Model performance (detection and coverage tables) | "The dashboard is computed from the stored reports. The performance page shows our measured results: detection mAP50 [..], segmentation reduced coverage error from [..] to [..] points compared with boxes, and Cambodian data changed Cambodian-test mAP by [..]." |
| 3:50–4:20 | Limitations slide, then conclusion | "Limits: little Cambodian data, tiny objects such as cigarette butts, and a heuristic severity score. Next steps: more local data and validating the score with clean-up groups. Thank you." |

Checklist before recording: backend health shows "Model ready"; browser zoom at 100%; notifications off; the
numbers you say match `experiments/metrics/final_results.json`.
