"""Level 3 — evaluate litter coverage, object count and severity against ground truth.

  python scripts/evaluate_models.py coverage --exp S1 --data /content/data/merged_yolo --runs <Drive runs dir>

For every test image: ground-truth coverage (union of annotated polygons), predicted coverage from
masks (segmentation models) and from boxes (any model), object counts and severity levels.
Answers RQ4: does segmentation estimate visible coverage better than bounding boxes?

Writes experiments/metrics/coverage_summary.csv, coverage_per_image.csv and
experiments/plots/coverage/<run>_<split>.png, segmentation_overlays/<run>_<split>.png
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yolo_experiments as ye  # noqa: E402
from common import REPO_ROOT, load_classes  # noqa: E402
from scoring import LEVELS, load_scoring_config, rasterize_boxes, rasterize_polygons, severity  # noqa: E402


def read_gt_polygons(img: Path, w: int, h: int) -> list[tuple[int, np.ndarray]]:
    out = []
    lbl = ye.label_path(img)
    if not lbl.exists():
        return out
    for line in lbl.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if not v:
            continue
        cls, vals = int(v[0]), np.array([float(x) for x in v[1:]])
        if len(vals) == 4:
            cx, cy, bw, bh = vals
            pts = np.array([[cx - bw / 2, cy - bh / 2], [cx + bw / 2, cy - bh / 2],
                            [cx + bw / 2, cy + bh / 2], [cx - bw / 2, cy + bh / 2]])
        else:
            pts = vals.reshape(-1, 2)
        out.append((cls, pts * [w, h]))
    return out


def pct(mask: np.ndarray) -> float:
    return float(mask.sum()) / mask.size * 100.0


def union_iou(a: np.ndarray, b: np.ndarray) -> float | None:
    u = (a | b).sum()
    return float((a & b).sum()) / u if u else None


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 4) if xs else None


def evaluate_coverage(exp_id: str, data_dir: str | Path, runs: str | Path, metrics_dir=None, plots_dir=None,
                      run_dir=None, device=None, n_overlays: int = 6) -> list[dict]:
    from ultralytics import YOLO

    cfg, e, _ = ye.experiment(exp_id)
    data_dir = Path(data_dir)
    run_dir = Path(run_dir) if run_dir else ye.find_run(Path(runs), exp_id, e)
    metrics_dir = Path(metrics_dir or REPO_ROOT / "experiments" / "metrics")
    plots_dir = Path(plots_dir or REPO_ROOT / "experiments" / "plots")
    best = run_dir / "weights" / "best.pt"
    model = YOLO(str(best))
    is_seg = model.task == "segment"
    scfg = load_scoring_config()
    conf = scfg["conf_threshold"]
    run = run_dir.name

    test_sets = [("test", ye.data_yaml(data_dir, "taco"))]
    if (data_dir / ye.CAMBODIA_TEST_YAML).exists():
        test_sets.append(("cambodia", data_dir / ye.CAMBODIA_TEST_YAML))

    summaries = []
    for tag, yaml_path in test_sets:
        data = ye.load_yaml_file(yaml_path)
        images = ye.read_list(Path(data["path"]) / data["test"])
        overlay_set = set(images[:: max(1, len(images) // max(1, n_overlays))][:n_overlays])
        overlays, rows = [], []
        kw = {"device": device} if device is not None else {}
        for r in model.predict(source=[str(p) for p in images], imgsz=e["imgsz"], conf=conf, iou=0.7, max_det=100,
                               retina_masks=True, stream=True, verbose=False, **kw):
            img = Path(r.path)
            h, w = r.orig_shape
            gt = read_gt_polygons(img, w, h)
            gt_mask = rasterize_polygons([p for _, p in gt], w, h)
            gt_box = rasterize_boxes([(p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()) for _, p in gt], w, h)
            boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
            pred_box = rasterize_boxes(boxes.tolist(), w, h)
            pred_mask = None
            if is_seg:
                if r.masks is not None and len(r.masks):
                    md = r.masks.data.cpu().numpy() > 0.5
                    if md.shape[1:] != (h, w):
                        raise ValueError(f"mask {md.shape[1:]} not aligned with image {(h, w)}")
                    pred_mask = md.any(0)
                else:
                    pred_mask = np.zeros((h, w), bool)

            gt_cov, n_gt, n_pred = pct(gt_mask), len(gt), len(r.boxes)
            row = {
                "run": run, "split": tag, "image": img.name, "width": w, "height": h,
                "gt_count": n_gt, "pred_count": n_pred,
                "gt_mask_coverage": round(gt_cov, 4),
                "gt_box_coverage": round(pct(gt_box), 4),
                "pred_box_coverage": round(pct(pred_box), 4),
                "pred_mask_coverage": round(pct(pred_mask), 4) if pred_mask is not None else None,
                "pixel_iou_mask": union_iou(pred_mask, gt_mask) if pred_mask is not None else None,
                "pixel_iou_box": union_iou(pred_box, gt_mask),
                "gt_severity": severity(gt_cov, n_gt, scfg)["level"],
                "pred_severity_box": severity(pct(pred_box), n_pred, scfg)["level"],
                "pred_severity_mask": severity(pct(pred_mask), n_pred, scfg)["level"] if pred_mask is not None else None,
            }
            rows.append(row)
            if img in overlay_set:
                overlays.append((img, r, pred_mask if pred_mask is not None else pred_box, gt, row))

        s = summarise(rows, run, exp_id, tag, is_seg, scfg)
        summaries.append(s)
        ye.upsert_csv(metrics_dir / "coverage_per_image.csv", rows, ("run", "split", "image"))
        plot_coverage(rows, s, plots_dir / "coverage" / f"{run}_{tag}.png", f"{run} ({tag})", is_seg)
        plot_overlays(overlays, plots_dir / "segmentation_overlays" / f"{run}_{tag}.png", f"{run} ({tag})", is_seg)

    ye.upsert_csv(metrics_dir / "coverage_summary.csv", summaries, ("run", "split"))
    (run_dir / "coverage.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))
    return summaries


def summarise(rows: list[dict], run: str, exp_id: str, tag: str, is_seg: bool, scfg: dict) -> dict:
    gt = np.array([r["gt_mask_coverage"] for r in rows])
    box = np.array([r["pred_box_coverage"] for r in rows])
    gtbox = np.array([r["gt_box_coverage"] for r in rows])
    s = {"run": run, "exp_id": exp_id, "split": tag, "images": len(rows), "conf_threshold": scfg["conf_threshold"],
         "rule": scfg["rule"], "mean_gt_coverage": round(float(gt.mean()), 4) if len(gt) else None,
         "mae_box_coverage": round(float(np.abs(box - gt).mean()), 4),
         "bias_box_coverage": round(float((box - gt).mean()), 4),
         "mae_gt_box_vs_gt_mask": round(float(np.abs(gtbox - gt).mean()), 4),
         "pixel_iou_box": _mean([r["pixel_iou_box"] for r in rows])}
    if is_seg:
        mask = np.array([r["pred_mask_coverage"] for r in rows])
        s.update({"mae_mask_coverage": round(float(np.abs(mask - gt).mean()), 4),
                  "bias_mask_coverage": round(float((mask - gt).mean()), 4),
                  "pixel_iou_mask": _mean([r["pixel_iou_mask"] for r in rows])})
        if len(gt) > 1 and gt.std() > 0 and mask.std() > 0:
            s["pearson_mask_vs_gt"] = round(float(np.corrcoef(mask, gt)[0, 1]), 4)
    if len(gt) > 1 and gt.std() > 0 and box.std() > 0:
        s["pearson_box_vs_gt"] = round(float(np.corrcoef(box, gt)[0, 1]), 4)
    cnt_err = [r["pred_count"] - r["gt_count"] for r in rows]
    s["count_mae"] = round(float(np.abs(cnt_err).mean()), 4)
    s["count_bias"] = round(float(np.mean(cnt_err)), 4)
    key = "pred_severity_mask" if is_seg else "pred_severity_box"
    s["severity_accuracy"] = round(float(np.mean([r[key] == r["gt_severity"] for r in rows])), 4)
    s["severity_accuracy_box"] = round(float(np.mean([r["pred_severity_box"] == r["gt_severity"] for r in rows])), 4)
    cm = Counter((r["gt_severity"], r[key]) for r in rows)
    s["severity_confusion"] = json.dumps([[cm[(a, b)] for b in LEVELS] for a in LEVELS])
    s["gt_severity_counts"] = json.dumps({lvl: sum(1 for r in rows if r["gt_severity"] == lvl) for lvl in LEVELS})
    return s


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_coverage(rows: list[dict], s: dict, path: Path, title: str, is_seg: bool) -> None:
    plt = _plt()
    gt = [r["gt_mask_coverage"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    ax = axes[0]
    ax.scatter(gt, [r["pred_box_coverage"] for r in rows], s=14, alpha=0.6, label="predicted boxes", color="#D62728")
    if is_seg:
        ax.scatter(gt, [r["pred_mask_coverage"] for r in rows], s=14, alpha=0.6, label="predicted masks", color="#1F77B4")
    lim = max([1.0] + gt + [r["pred_box_coverage"] for r in rows]) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="perfect")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("ground-truth coverage (mask union, %)")
    ax.set_ylabel("estimated coverage (%)")
    ax.set_title("Coverage per test image")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    names, vals, cols = ["boxes (pred)"], [s["mae_box_coverage"]], ["#D62728"]
    if is_seg:
        names.insert(0, "masks (pred)")
        vals.insert(0, s["mae_mask_coverage"])
        cols.insert(0, "#1F77B4")
    names.append("boxes (ground truth)")
    vals.append(s["mae_gt_box_vs_gt_mask"])
    cols.append("#7F7F7F")
    ax.bar(names, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom")
    ax.set_ylabel("mean absolute error (percentage points)")
    ax.set_title("Coverage error vs ground-truth masks")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[2]
    cm = np.array(json.loads(s["severity_confusion"]))
    ax.imshow(cm, cmap="Greens")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    ax.set_xticks(range(3))
    ax.set_xticklabels(LEVELS)
    ax.set_yticks(range(3))
    ax.set_yticklabels(LEVELS)
    ax.set_xlabel("predicted severity")
    ax.set_ylabel("ground-truth severity")
    ax.set_title(f"Severity agreement {s['severity_accuracy']:.0%}")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_overlays(items: list, path: Path, title: str, is_seg: bool) -> None:
    if not items:
        return
    plt = _plt()
    from PIL import Image, ImageDraw

    classes = load_classes()
    colors = {c["id"]: tuple(int(c["color"][i:i + 2], 16) for i in (1, 3, 5)) for c in classes}
    cols = 3
    nrows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(6 * cols, 5 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (img, r, _, gt, row) in zip(axes, items):
        with Image.open(img) as im:
            base = np.array(im.convert("RGB"), dtype=float)
        if is_seg and r.masks is not None and len(r.masks):
            md = r.masks.data.cpu().numpy() > 0.5
            for k, cls in enumerate(r.boxes.cls.int().tolist()):
                base[md[k]] = base[md[k]] * 0.45 + np.array(colors.get(cls, (255, 0, 0))) * 0.55
        out = Image.fromarray(base.clip(0, 255).astype(np.uint8))
        d = ImageDraw.Draw(out)
        for _, poly in gt:
            d.line([tuple(p) for p in poly] + [tuple(poly[0])], fill=(255, 255, 255), width=2)
        if not is_seg:
            for b in r.boxes.xyxy.tolist():
                d.rectangle(b, outline=(255, 0, 0), width=3)
        ax.imshow(out)
        est = row["pred_mask_coverage"] if is_seg else row["pred_box_coverage"]
        ax.set_title(f"{img.name}\nGT {row['gt_mask_coverage']:.2f}% / {row['gt_count']} obj -> {row['gt_severity']}"
                     f"\npred {est:.2f}% / {row['pred_count']} obj -> "
                     f"{row['pred_severity_mask'] if is_seg else row['pred_severity_box']}", fontsize=9)
    fig.suptitle(f"{title} — coloured = predicted masks, white outline = ground truth")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["coverage"])
    p.add_argument("--exp", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--runs", required=True)
    p.add_argument("--device")
    p.add_argument("--metrics-dir")
    p.add_argument("--plots-dir")
    a = p.parse_args()
    evaluate_coverage(a.exp, a.data, a.runs, a.metrics_dir, a.plots_dir, device=a.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
