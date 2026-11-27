"""Draw the report's design diagrams (no results): four AI levels, system architecture, ERD,
data flow and use cases. Output: report/figures/diagram_*.png

  python report/tools/make_diagrams.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures"
TEAL, LIGHT, GREY, DARK, ORANGE = "#227a70", "#d6f2ec", "#f1f5f9", "#1e293b", "#ea580c"


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w * 10)
    ax.set_ylim(0, h * 10)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fc=LIGHT, ec=TEAL, size=9, bold=False, align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.4))
    ax.text(x + (w / 2 if align == "center" else 1.2), y + h / 2, text, ha=align, va="center", fontsize=size,
            color=DARK, fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, text="", color=DARK, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, color=color, lw=1.2,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, text, ha="center", fontsize=7.5, color="#475569")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def four_levels():
    fig, ax = canvas(12, 4.2)
    levels = [
        ("Level 1\nClassification", "What is this object?", "Custom CNN · MobileNetV2\nEfficientNet-B0", "crop → class"),
        ("Level 2\nDetection", "Where are the objects?", "YOLOv8n / YOLOv8s", "image → boxes + classes"),
        ("Level 3\nSegmentation", "How much area is covered?", "YOLOv8n-seg", "image → masks, coverage %,\nseverity"),
        ("Level 4\nTracking", "How many unique objects?", "detector + ByteTrack", "video → track IDs, counts"),
    ]
    for i, (title, q, model, io) in enumerate(levels):
        x = 2 + i * 29.5
        box(ax, x, 22, 25, 14, title, fc=TEAL, ec=TEAL, size=11, bold=True)
        ax.texts[-1].set_color("white")
        box(ax, x, 12, 25, 7.5, q, fc=GREY, ec="#cbd5e1", size=9)
        box(ax, x, 2, 25, 7.5, f"{model}\n{io}", fc="white", ec="#cbd5e1", size=8)
        if i < 3:
            arrow(ax, x + 25.6, 29, x + 29, 29, color=TEAL)
    ax.text(60, 40, "Samram AI — four progressive AI levels", ha="center", fontsize=12, fontweight="bold", color=DARK)
    save(fig, "diagram_four_levels.png")


def architecture():
    fig, ax = canvas(12, 6.2)
    box(ax, 2, 46, 26, 12, "Browser\nReact + TypeScript (Vite)\nTailwind · Leaflet · Chart.js", size=8.5)
    box(ax, 40, 46, 30, 12, "FastAPI REST API\n/api/predict/image · /api/predict/video\n/api/reports · /api/stats · /api/health", size=8)
    box(ax, 82, 46, 34, 12, "Validation\ntype · size · readability · coordinates\nEXIF orientation, resize ≤ 1280 px", fc=GREY, ec="#94a3b8", size=8)
    box(ax, 40, 24, 30, 14, "AI services (models loaded once)\nYOLOv8-seg → masks, coverage,\nseverity (scripts/scoring.py)\nDetector + ByteTrack (scripts/tracking.py)", size=8)
    box(ax, 82, 24, 34, 14, "Background video worker\nqueued → processing → done / failed\nH.264 re-encoding (ffmpeg)", fc=GREY, ec="#94a3b8", size=8)
    box(ax, 2, 24, 26, 14, "Config files (single source)\nclasses.yaml · scoring.yaml\ntracking.yaml", fc=GREY, ec="#94a3b8", size=8)
    box(ax, 22, 3, 30, 12, "SQLite (SQLAlchemy)\nreports · detections", fc="#fff7ed", ec=ORANGE, size=8.5)
    box(ax, 62, 3, 30, 12, "Media storage\noriginal + annotated images,\ntracked videos", fc="#fff7ed", ec=ORANGE, size=8.5)
    box(ax, 98, 3, 18, 12, "experiments/\nmetrics + plots\n(Colab outputs)\nread by /api/performance", fc="#fff7ed", ec=ORANGE, size=7.5)
    arrow(ax, 28.5, 54, 39.5, 54, "HTTP / JSON")
    arrow(ax, 39.5, 50, 28.5, 50)
    ax.text(34, 46.6, "results, media URLs", ha="center", fontsize=7.5, color="#475569")
    arrow(ax, 70.5, 52, 81.5, 52)
    arrow(ax, 55, 45.5, 55, 38.5)
    arrow(ax, 70.5, 31, 81.5, 31)
    arrow(ax, 28.5, 31, 39.5, 31)
    arrow(ax, 50, 23.5, 40, 15.5)
    arrow(ax, 60, 23.5, 72, 15.5)
    arrow(ax, 99, 23.5, 85, 15.5)
    save(fig, "diagram_architecture.png")


def erd():
    fig, ax = canvas(11, 7.6)

    def table(x, y, name, rows, w=40):
        h = 3.6 * (len(rows) + 1)
        ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc="white", ec=TEAL, lw=1.4))
        ax.add_patch(FancyBboxPatch((x, y - 3.6), w, 3.6, boxstyle="round,pad=0.2,rounding_size=0.8", fc=TEAL, ec=TEAL))
        ax.text(x + w / 2, y - 1.8, name, ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
        for i, (col, typ, key) in enumerate(rows):
            yy = y - 3.6 * (i + 1.5)
            ax.text(x + 1.2, yy, col, va="center", fontsize=7.6,
                    color=ORANGE if key in ("PK", "FK") else DARK, fontweight="bold" if key else "normal")
            ax.text(x + w - 1.2, yy, typ + (f"  {key}" if key else ""), va="center", ha="right", fontsize=7, color="#64748b")
        return h

    reports = [("id", "INTEGER", "PK"), ("media_type", "VARCHAR(10)", "IX"), ("status", "VARCHAR(12)", "IX"),
               ("original_media_path", "VARCHAR(500)", ""), ("annotated_media_path", "VARCHAR(500)", ""),
               ("width, height", "INTEGER (px)", ""), ("latitude, longitude", "FLOAT (WGS84)", "IX"),
               ("location_source", "exif | manual", ""), ("exif_latitude, exif_longitude", "FLOAT", ""),
               ("litter_score", "clean|moderate|dirty", "IX"), ("coverage_percent", "FLOAT (0-100)", ""),
               ("coverage_method", "mask | box", ""), ("item_count", "INTEGER", ""), ("inference_time", "FLOAT (ms)", ""),
               ("model_version", "VARCHAR(200)", ""), ("details", "JSON", ""), ("created_at", "DATETIME (UTC)", "IX")]
    dets = [("id", "INTEGER", "PK"), ("report_id", "INTEGER", "FK"), ("class_id", "INTEGER", ""),
            ("class_name", "VARCHAR(40)", "IX"), ("confidence", "FLOAT (0-1)", ""),
            ("bbox_x, bbox_y", "FLOAT (px, top-left)", ""), ("bbox_width, bbox_height", "FLOAT (px)", ""),
            ("mask_area", "INTEGER (px)", ""), ("polygon", "JSON [[x,y],...]", ""),
            ("tracking_id", "INTEGER, nullable", ""), ("frames_seen", "INTEGER, nullable", "")]
    table(3, 74, "reports", reports, 46)
    table(68, 74, "detections", dets, 42)
    arrow(ax, 49.5, 70, 67.5, 66.8, style="-")
    ax.text(51, 71.4, "1", fontsize=10, fontweight="bold")
    ax.text(64.5, 68.5, "0..*", fontsize=10, fontweight="bold")
    ax.text(58, 63.2, "ON DELETE CASCADE", fontsize=7, ha="center", color="#64748b")
    ax.text(68, 22, "PK primary key · FK foreign key · IX indexed\nPixel coordinates: analysed image, origin top-left.",
            fontsize=7.5, color="#475569")
    save(fig, "diagram_erd.png")


def dataflow():
    fig, ax = canvas(12, 3.8)
    steps = ["Upload photo\n(JPG/PNG/WEBP)", "Validate\ntype, size,\nreadable", "EXIF rotate\nresize ≤ 1280 px\nread GPS (suggest)",
             "YOLOv8-seg\nconf ≥ 0.25\nmasks at full res", "Union of masks\n→ coverage %\ncount items",
             "Severity\nmax(coverage level,\ncount level)", "Save report +\ndetections,\nannotated image", "JSON → UI\nuser confirms\nlocation → map"]
    for i, s in enumerate(steps):
        x = 1 + i * 14.8
        box(ax, x, 8, 12.6, 18, s, fc=LIGHT if i not in (3, 4, 5) else "#fff7ed", ec=TEAL if i not in (3, 4, 5) else ORANGE, size=7.4)
        if i < len(steps) - 1:
            arrow(ax, x + 12.9, 17, x + 14.6, 17)
    ax.text(60, 33, "Photo analysis data flow (orange = AI and scoring steps)", ha="center", fontsize=11, fontweight="bold", color=DARK)
    save(fig, "diagram_dataflow.png")


def usecases():
    fig, ax = canvas(11.5, 6)
    ax.add_patch(FancyBboxPatch((28, 3), 62, 54, boxstyle="round,pad=0.4,rounding_size=2", fc="#f8fafc", ec="#94a3b8", lw=1.2))
    ax.text(59, 54, "Samram AI web application", ha="center", fontsize=10, fontweight="bold", color=DARK)
    cases = ["Analyse a litter photo", "View masks, coverage, severity\nand recycling advice", "Confirm or pick the photo location",
             "Analyse a video (count unique items)", "Browse the litter map (filters)", "View analytics dashboard",
             "View AI model performance", "Delete a report"]
    for i, c in enumerate(cases):
        y = 47 - i * 5.8
        ax.add_patch(matplotlib.patches.Ellipse((59, y), 46, 4.8, fc="white", ec=TEAL, lw=1.2))
        ax.text(59, y, c, ha="center", va="center", fontsize=7.6, color=DARK)
    for x, label in ((10, "Citizen /\nvolunteer"), (10, None)):
        pass
    # stick figure
    def actor(x, y, label):
        ax.add_patch(matplotlib.patches.Circle((x, y + 5), 1.6, fc="white", ec=DARK))
        ax.plot([x, x], [y + 3.4, y - 2], color=DARK)
        ax.plot([x - 3, x + 3], [y + 1.5, y + 1.5], color=DARK)
        ax.plot([x, x - 2.5], [y - 2, y - 6], color=DARK)
        ax.plot([x, x + 2.5], [y - 2, y - 6], color=DARK)
        ax.text(x, y - 8, label, ha="center", va="top", fontsize=8.5, color=DARK)

    actor(12, 36, "Citizen / volunteer")
    actor(12, 12, "Researcher /\nlecturer")
    for i in range(6):
        arrow(ax, 16, 36, 36, 47 - i * 5.8, style="-", color="#94a3b8")
    for i in (5, 6, 7):
        arrow(ax, 16, 12, 36, 47 - i * 5.8, style="-", color="#94a3b8")
    actor(104, 30, "AI models\n(YOLOv8, ByteTrack)")
    for i in (0, 3):
        arrow(ax, 100, 36, 82, 47 - i * 5.8, style="-", color="#94a3b8")
    save(fig, "diagram_usecase.png")


if __name__ == "__main__":
    four_levels()
    architecture()
    erd()
    dataflow()
    usecases()
    print("diagrams written to", OUT)
