"""Draw masks, boxes and labels on the analysed image."""

from __future__ import annotations

import numpy as np

from app.services.classes import class_info


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def annotate(rgb: np.ndarray, detections, alpha: float = 0.45) -> np.ndarray:
    import cv2

    out = rgb.copy()
    scale = max(1.0, max(rgb.shape[:2]) / 1000)
    th = max(2, round(2 * scale))
    for d in detections:
        col = hex_to_rgb(class_info(d.class_name, d.class_id)["color"])
        if d.mask is not None:
            region = d.mask.astype(bool)
            out[region] = (out[region] * (1 - alpha) + np.array(col) * alpha).astype(np.uint8)
            contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, col, max(1, th - 1))
    for i, d in enumerate(detections, start=1):
        col = hex_to_rgb(class_info(d.class_name, d.class_id)["color"])
        x1, y1, x2, y2 = (int(round(v)) for v in d.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th)
        label = f"{i} {class_info(d.class_name)['name']} {d.confidence:.2f}"
        fs = 0.5 * scale
        (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        top = max(y1, tht + 6)
        cv2.rectangle(out, (x1, top - tht - 6), (x1 + tw + 6, top), col, -1)
        text_col = (0, 0, 0) if sum(col) > 382 else (255, 255, 255)
        cv2.putText(out, label, (x1 + 3, top - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, text_col, max(1, round(scale)),
                    cv2.LINE_AA)
    return out
