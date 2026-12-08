"""Phase 7 — consolidate every measured result into the final comparison tables, research-question
evidence and report figures.

  python scripts/final_analysis.py [--metrics experiments/metrics] [--predictions DIR]

Reads only files written by the experiment notebooks. A comparison whose runs do not exist yet is
listed with status "pending" — no value is ever filled in by hand or estimated.

Writes:
  experiments/metrics/final_comparison.csv   one row per comparison x metric (the 8 required comparisons)
  experiments/metrics/final_results.json     dataset / class imbalance, comparisons, RQ1-RQ5 evidence,
                                             statistical tests, failure analysis
  report/figures/*.png                       publication-ready figures (only for data that exists)
  report/results/results_tables.md           the same tables in Markdown for the report

Uncertainty: paired bootstrap 95% confidence intervals and paired tests where per-item data exists
(classification predictions, per-image coverage, per-clip counts). mAP differences have no interval
(that would need per-image re-evaluation); this is stated as a threat to validity.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT  # noqa: E402

SEED = 42
N_BOOT = 2000

# (id, name, research question, baseline exp, variant exp, table, metrics, note)
# metrics: (column, higher_is_better)
COMPARISONS = [
    (1, "Custom CNN vs transfer learning (MobileNetV2)", "RQ1", "C1", "C2", "classification_results",
     [("test_macro_f1", True), ("test_accuracy", True), ("params_millions", False), ("infer_ms_cpu", False)],
     "Same crops, splits, image size and training budget; only the architecture/pretraining changes."),
    (1, "Custom CNN vs transfer learning on TrashNet", "RQ1", "C1-TN", "C2-TN", "classification_results",
     [("test_macro_f1", True), ("test_accuracy", True)], "External benchmark; TrashNet test accuracy may be optimistic."),
    (2, "MobileNetV2 vs EfficientNet-B0", "RQ1", "C2", "C3", "classification_results",
     [("test_macro_f1", True), ("test_accuracy", True), ("params_millions", False), ("infer_ms_cpu", False)], ""),
    (3, "YOLOv8n vs YOLOv8s", "RQ2", "D1", "D2", "detection_results",
     [("test_box_map50_95", True), ("test_box_map50", True), ("latency_ms_cpu", False), ("latency_ms_gpu", False),
      ("params_millions", False), ("model_size_mb", False)], ""),
    (4, "TACO only vs TACO + Cambodian (detection)", "RQ3", "D1", "D3", "detection_results",
     [("cambodia_box_map50", True), ("cambodia_box_map50_95", True), ("test_box_map50", True)],
     "Primary metric: the held-out Cambodian test subset; TACO test checks that nothing was lost."),
    (4, "TACO only vs TACO + Cambodian (segmentation)", "RQ3", "S1", "S3", "segmentation_results",
     [("cambodia_mask_map50", True), ("cambodia_mask_map50_95", True), ("test_mask_map50", True)], ""),
    (5, "Image size 640 vs 1024", "RQ2", "D1", "D4", "detection_results",
     [("test_box_map50_95", True), ("test_coco_ap_small", True), ("latency_ms_cpu", False), ("latency_ms_gpu", False)],
     "D4 uses batch 8 (memory); nbs=64 keeps the effective batch the same."),
]


# ============================================================ reading

def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if not str(r.get("run", "")).startswith("SMOKE")]


def num(v) -> float | None:
    if v in (None, ""):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def latest(rows: list[dict], exp_id: str) -> dict | None:
    """Latest finished run of an experiment (run names end with the date)."""
    cand = [r for r in rows if r.get("exp_id") == exp_id or (not r.get("exp_id") and str(r.get("run", "")).startswith(f"{exp_id}_"))]
    return sorted(cand, key=lambda r: r["run"])[-1] if cand else None


# ============================================================ statistics

def bootstrap_diff(a: np.ndarray, b: np.ndarray, stat, n: int = N_BOOT, seed: int = SEED) -> tuple[float, float, float]:
    """Paired bootstrap of stat(b) - stat(a) over the same items. Returns (difference, 2.5%, 97.5%)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(a))
    diffs = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        diffs.append(stat(b[s]) - stat(a[s]))
    return float(stat(b) - stat(a)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def mcnemar_exact(a_correct: np.ndarray, b_correct: np.ndarray) -> dict:
    """Exact McNemar test on paired correct/incorrect outcomes."""
    from scipy.stats import binomtest

    only_a = int(np.sum(a_correct & ~b_correct))
    only_b = int(np.sum(~a_correct & b_correct))
    n = only_a + only_b
    p = 1.0 if n == 0 else float(binomtest(only_a, n, 0.5).pvalue)
    return {"only_baseline_correct": only_a, "only_variant_correct": only_b, "p_value": round(p, 5)}


def wilcoxon(x: np.ndarray, y: np.ndarray) -> dict:
    from scipy.stats import wilcoxon as w

    d = x - y
    if len(d) < 6 or np.allclose(d, 0):
        return {"n": int(len(d)), "p_value": None, "note": "too few items or no differences for a test"}
    r = w(x, y)
    return {"n": int(len(d)), "statistic": float(r.statistic), "p_value": round(float(r.pvalue), 5)}


def macro_f1_fn(labels: list[str]):
    from sklearn.metrics import f1_score

    def f(pairs: np.ndarray) -> float:
        y, p = pairs[:, 0], pairs[:, 1]
        present = [c for c in labels if c in set(y)]
        return float(f1_score(y, p, labels=present, average="macro", zero_division=0))

    return f


# ============================================================ analyses

def class_imbalance(metrics: Path) -> dict | None:
    rows = read_csv(metrics / "dataset_statistics.csv")
    if not rows:
        return None
    total = {r["key"]: int(r["instances_total"]) for r in rows}
    train = {r["key"]: int(r["instances_train"]) for r in rows}
    tiny = {r["key"]: round(int(r["size_tiny"]) / max(1, int(r["instances_total"])) * 100, 1) for r in rows}
    test = {r["key"]: int(r["instances_test"]) for r in rows}
    most, least = max(total, key=total.get), min(total, key=total.get)
    return {
        "instances_total": total, "instances_train": train, "instances_test": test, "tiny_share_percent": tiny,
        "most_frequent": most, "least_frequent": least,
        "imbalance_ratio": round(total[most] / total[least], 2),
        "classes_with_under_40_test_instances": sorted(k for k, v in test.items() if v < 40),
        "size_buckets": "tiny < 0.1%, small < 1%, medium < 10%, large >= 10% of the image area",
    }


def per_class_vs_frequency(metrics: Path, imbalance: dict | None) -> dict | None:
    """Spearman correlation between training instances and per-class test AP50 (detection D1, masks S1)."""
    if not imbalance:
        return None
    from scipy.stats import spearmanr

    out = {}
    for table, exp, kind in (("detection_per_class", "D1", "box"), ("segmentation_per_class", "S1", "mask")):
        rows = [r for r in read_csv(metrics / f"{table}.csv") if r.get("split") == "test" and r.get("kind") == kind]
        runs = sorted({r["run"] for r in rows if r["run"].startswith(f"{exp}_")})
        if not runs:
            continue
        rows = [r for r in rows if r["run"] == runs[-1] and r["class"] in imbalance["instances_train"]]
        ap = {r["class"]: num(r["ap50"]) for r in rows if num(r["ap50"]) is not None}
        if len(ap) < 4:
            continue
        keys = sorted(ap)
        rho, p = spearmanr([imbalance["instances_train"][k] for k in keys], [ap[k] for k in keys])
        tiny_rho, tiny_p = spearmanr([imbalance["tiny_share_percent"][k] for k in keys], [ap[k] for k in keys])
        out[exp] = {"run": runs[-1], "ap50": ap, "spearman_train_instances_vs_ap50": round(float(rho), 3),
                    "p_value": round(float(p), 4), "spearman_tiny_share_vs_ap50": round(float(tiny_rho), 3),
                    "p_value_tiny": round(float(tiny_p), 4), "n_classes": len(keys),
                    "note": "8 classes only: a correlation is indicative, not conclusive."}
    return out or None


def compare_rows(metrics: Path) -> list[dict]:
    rows = []
    for cid, name, rq, base, var, table, mets, note in COMPARISONS:
        data = read_csv(metrics / f"{table}.csv")
        b, v = latest(data, base), latest(data, var)
        for col, higher in mets:
            bv, vv = (num(b.get(col)) if b else None), (num(v.get(col)) if v else None)
            missing = [e for e, r in ((base, b), (var, v)) if r is None]
            status = "measured" if bv is not None and vv is not None else (
                f"pending: {', '.join(missing)} not run" if missing else f"pending: {col} not available")
            diff = (vv - bv) if status == "measured" else None
            rows.append({
                "comparison_id": cid, "comparison": name, "research_question": rq, "baseline": base,
                "variant": var, "baseline_run": b["run"] if b else "", "variant_run": v["run"] if v else "",
                "metric": col, "higher_is_better": higher, "baseline_value": bv, "variant_value": vv,
                "difference": None if diff is None else round(diff, 4),
                "relative_change_pct": None if diff is None or not bv else round(diff / abs(bv) * 100, 1),
                "variant_better": None if diff is None else (diff > 0) == higher if diff != 0 else None,
                "status": status, "notes": note,
            })
    return rows


def coverage_comparison(metrics: Path) -> tuple[list[dict], dict | None]:
    """Comparison 6 (RQ4): coverage error of boxes vs masks, with a paired per-image test."""
    summary = [r for r in read_csv(metrics / "coverage_summary.csv") if r.get("split") == "test"]
    s = latest(summary, "S1")
    rows = []
    for col_b, col_m, higher in (("mae_box_coverage", "mae_mask_coverage", False), ("bias_box_coverage", "bias_mask_coverage", None),
                                 ("pixel_iou_box", "pixel_iou_mask", True), ("severity_accuracy_box", "severity_accuracy", True)):
        bv, vv = (num(s.get(col_b)), num(s.get(col_m))) if s else (None, None)
        measured = bv is not None and vv is not None
        diff = vv - bv if measured else None
        rows.append({"comparison_id": 6, "comparison": "Bounding-box vs segmentation coverage (S1)", "research_question": "RQ4",
                     "baseline": "boxes", "variant": "masks", "baseline_run": s["run"] if s else "",
                     "variant_run": s["run"] if s else "", "metric": col_m.replace("_mask", "").replace("severity_accuracy", "severity_accuracy"),
                     "higher_is_better": higher, "baseline_value": bv, "variant_value": vv,
                     "difference": None if diff is None else round(diff, 4),
                     "relative_change_pct": None if diff is None or not bv else round(diff / abs(bv) * 100, 1),
                     "variant_better": None if diff is None or higher is None or diff == 0 else (diff > 0) == higher,
                     "status": "measured" if measured else "pending: S1 coverage evaluation not run",
                     "notes": "Same model and images; only the area estimate differs. MAE in percentage points."})
    stats = None
    per = [r for r in read_csv(metrics / "coverage_per_image.csv") if s and r["run"] == s["run"] and r.get("split") == "test"]
    if per:
        gt = np.array([num(r["gt_mask_coverage"]) for r in per])
        box = np.array([num(r["pred_box_coverage"]) for r in per])
        mask = np.array([num(r["pred_mask_coverage"]) for r in per])
        eb, em = np.abs(box - gt), np.abs(mask - gt)
        d, lo, hi = bootstrap_diff(eb, em, np.mean)
        stats = {"images": len(per), "mae_box": round(float(eb.mean()), 3), "mae_mask": round(float(em.mean()), 3),
                 "mae_difference_mask_minus_box": round(d, 3), "ci95": [round(lo, 3), round(hi, 3)],
                 "wilcoxon_abs_error": wilcoxon(eb, em),
                 "mask_better_on_images_percent": round(float(np.mean(em < eb)) * 100, 1)}
    return rows, stats


def counting_comparison(metrics: Path) -> tuple[list[dict], dict | None]:
    """Comparison 7 (RQ5): frame-by-frame vs tracking counts against manual counts."""
    data = read_csv(metrics / "tracking_results.csv")
    runs = sorted({r["run"] for r in data if r["run"].startswith("T1_")})
    run = runs[-1] if runs else None
    allrow = next((r for r in data if r["run"] == run and r["video"] == "ALL"), None)
    rows = []
    for method in ("frame_sum", "frame_max"):
        for m in ("mae", "mape", "bias"):
            bv = num(allrow.get(f"{method}_{m}")) if allrow else None
            vv = num(allrow.get(f"tracking_{m}")) if allrow else None
            measured = bv is not None and vv is not None
            diff = vv - bv if measured else None
            rows.append({"comparison_id": 7, "comparison": f"Frame-by-frame ({method}) vs tracking counting", "research_question": "RQ5",
                         "baseline": method, "variant": "tracking", "baseline_run": run or "", "variant_run": run or "",
                         "metric": f"count_{m}", "higher_is_better": False if m != "bias" else None,
                         "baseline_value": bv, "variant_value": vv, "difference": None if diff is None else round(diff, 4),
                         "relative_change_pct": None if diff is None or not bv else round(diff / abs(bv) * 100, 1),
                         "variant_better": None if diff is None or m == "bias" or diff == 0 else diff < 0,
                         "status": "measured" if measured else "pending: T1 not run on clips with manual counts",
                         "notes": "Error against manual counts of unique items per clip."})
    stats = None
    clips = [r for r in data if r["run"] == run and r["video"] != "ALL" and num(r.get("manual_total")) is not None]
    if clips:
        man = np.array([num(r["manual_total"]) for r in clips])
        trk = np.abs(np.array([num(r["tracking"]) for r in clips]) - man)
        fmx = np.abs(np.array([num(r["frame_max"]) for r in clips]) - man)
        stats = {"clips": len(clips), "per_clip_abs_error": {r["video"]: {"tracking": float(a), "frame_max": float(b)}
                                                               for r, a, b in zip(clips, trk, fmx)},
                 "wilcoxon_tracking_vs_frame_max": wilcoxon(fmx, trk),
                 "repeat_count_factor_frame_sum": round(float(np.sum([num(r["frame_sum"]) for r in clips]) / max(1.0, man.sum())), 1)}
    return rows, stats


def speed_comparison(metrics: Path) -> list[dict]:
    """Comparison 8: CPU vs GPU latency (batch 1) for the main models, and tracking FPS."""
    rows = []
    for table, exp in (("detection_results", "D1"), ("segmentation_results", "S1")):
        r = latest(read_csv(metrics / f"{table}.csv"), exp)
        cpu, gpu = (num(r.get("latency_ms_cpu")), num(r.get("latency_ms_gpu"))) if r else (None, None)
        measured = cpu is not None and gpu is not None
        rows.append({"comparison_id": 8, "comparison": f"CPU vs GPU inference ({exp})", "research_question": "RQ2",
                     "baseline": "cpu", "variant": "gpu", "baseline_run": r["run"] if r else "", "variant_run": r["run"] if r else "",
                     "metric": "latency_ms_batch1", "higher_is_better": False, "baseline_value": cpu, "variant_value": gpu,
                     "difference": round(gpu - cpu, 2) if measured else None,
                     "relative_change_pct": round((gpu - cpu) / cpu * 100, 1) if measured and cpu else None,
                     "variant_better": (gpu < cpu) if measured else None,
                     "status": "measured" if measured else f"pending: {exp} not evaluated",
                     "notes": "Colab T4 GPU vs Colab CPU; local CPUs differ."})
    sp = read_csv(metrics / "tracking_speed.csv")
    t1 = sorted({r["run"] for r in sp if r["run"].startswith("T1_")})
    cpu = next((r for r in sp if t1 and r["run"] == t1[-1] and r["device"] == "cpu"), None)
    gpu = next((r for r in sp if t1 and r["run"] == t1[-1] and r["device"] == "gpu"), None)
    c, g = (num(cpu["processing_fps"]) if cpu else None), (num(gpu["processing_fps"]) if gpu else None)
    rows.append({"comparison_id": 8, "comparison": "CPU vs GPU video tracking (T1)", "research_question": "RQ2",
                 "baseline": "cpu", "variant": "gpu", "baseline_run": t1[-1] if t1 else "", "variant_run": t1[-1] if t1 else "",
                 "metric": "processing_fps", "higher_is_better": True, "baseline_value": c, "variant_value": g,
                 "difference": round(g - c, 2) if c is not None and g is not None else None,
                 "relative_change_pct": round((g - c) / c * 100, 1) if c and g is not None else None,
                 "variant_better": (g > c) if c is not None and g is not None else None,
                 "status": "measured" if c is not None and g is not None else "pending: tracking speed benchmark not run",
                 "notes": "Detector + ByteTrack per frame, excluding decoding and drawing."})
    return rows


def _pred_file(folder: Path, run: str) -> Path | None:
    """<folder>/<run>_test_predictions.csv, or <folder>/<run>/test_predictions.csv (the Drive run folder)."""
    for p in (folder / f"{run}.csv", folder / f"{run}_test_predictions.csv", folder / run / "test_predictions.csv"):
        if p.exists():
            return p
    return None


def classification_stats(metrics: Path, predictions: Path | None) -> dict | None:
    """RQ1 uncertainty: paired bootstrap CI of macro-F1 difference and McNemar test, C1 vs C2 (same test crops)."""
    if predictions is None:
        return None
    res = read_csv(metrics / "classification_results.csv")
    out = {}
    for base, var in (("C1", "C2"), ("C2", "C3"), ("C1-TN", "C2-TN")):
        b, v = latest(res, base), latest(res, var)
        if not b or not v:
            continue
        pb, pv = _pred_file(predictions, b["run"]), _pred_file(predictions, v["run"])
        if pb is None or pv is None:
            continue
        rb = {r["file"]: r for r in read_csv(pb)}
        rv = {r["file"]: r for r in read_csv(pv)}
        files = sorted(set(rb) & set(rv))
        if not files:
            continue
        labels = sorted({rb[f]["true"] for f in files})
        a = np.array([[rb[f]["true"], rb[f]["pred"]] for f in files])
        c = np.array([[rv[f]["true"], rv[f]["pred"]] for f in files])
        f1 = macro_f1_fn(labels)
        rng = np.random.default_rng(SEED)
        diffs = []
        for _ in range(N_BOOT):
            s = rng.integers(0, len(files), len(files))
            diffs.append(f1(c[s]) - f1(a[s]))
        out[f"{base}_vs_{var}"] = {
            "test_items": len(files), "macro_f1_baseline": round(f1(a), 4), "macro_f1_variant": round(f1(c), 4),
            "difference": round(f1(c) - f1(a), 4),
            "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
            "mcnemar": mcnemar_exact(a[:, 0] == a[:, 1], c[:, 0] == c[:, 1]),
        }
    return out or None


def failure_analysis(metrics: Path) -> dict | None:
    out = {}
    for table, exp in (("detection_errors", "D1"), ("segmentation_errors", "S1")):
        rows = [r for r in read_csv(metrics / f"{table}.csv") if r.get("split") == "test" and r["run"].startswith(f"{exp}_")]
        if not rows:
            continue
        run = sorted({r["run"] for r in rows})[-1]
        rows = [r for r in rows if r["run"] == run]
        per = [r for r in rows if r["class"] not in ("ALL", "all")]
        fp_types = {k: int(sum(num(r.get(k)) or 0 for r in per))
                    for k in ("fp_background", "fp_wrong_class", "fp_poor_localisation", "fp_duplicate")}
        recall_size = {}
        for k in ("tiny", "small", "medium", "large"):  # recall over all objects of that size
            gt = sum(num(r.get(f"gt_{k}")) or 0 for r in per)
            hit = sum((num(r.get(f"recall_{k}")) or 0) * (num(r.get(f"gt_{k}")) or 0) for r in per)
            recall_size[k] = round(hit / gt, 4) if gt else None
        worst = sorted((r for r in per if num(r.get("recall")) is not None), key=lambda r: num(r["recall"]))[:3]
        out[exp] = {"run": run, "false_positive_types": fp_types,
                    "most_common_false_positive": max(fp_types, key=fp_types.get) if any(fp_types.values()) else None,
                    "recall_by_size": recall_size,
                    "lowest_recall_classes": [{"class": r["class"], "recall": num(r["recall"]), "gt": int(num(r["gt"]) or 0)} for r in worst]}
    return out or None


# ============================================================ figures

def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True})
    return plt


def _save(fig, path: Path, made: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    made.append(path.name)


def figures(metrics: Path, out: Path, comps: list[dict], imbalance: dict | None, cov_stats, cnt_stats) -> list[str]:
    plt = _plt()
    made: list[str] = []
    stats = read_csv(metrics / "dataset_statistics.csv")
    if stats:
        names = [r["name"] for r in stats]
        x = np.arange(len(names))
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        bottom = np.zeros(len(names))
        for split, col in (("train", "#2f978a"), ("val", "#7dcfc1"), ("test", "#ea580c")):
            v = np.array([int(r[f"instances_{split}"]) for r in stats])
            ax[0].bar(x, v, bottom=bottom, label=split, color=col)
            bottom += v
        ax[0].set_xticks(x, names, rotation=30, ha="right")
        ax[0].set_ylabel("annotated objects")
        ax[0].set_title("Objects per class and split (TACO, 8 classes)")
        ax[0].legend()
        sizes = ("tiny", "small", "medium", "large")
        tot = np.array([int(r["instances_total"]) for r in stats])
        bottom = np.zeros(len(names))
        for s, col in zip(sizes, ("#dc2626", "#f59e0b", "#60a5fa", "#1e3a8a")):
            v = np.array([int(r[f"size_{s}"]) for r in stats]) / tot * 100
            ax[1].bar(x, v, bottom=bottom, label=s, color=col)
            bottom += v
        ax[1].set_xticks(x, names, rotation=30, ha="right")
        ax[1].set_ylabel("% of objects")
        ax[1].set_title("Object size (share of image area)")
        ax[1].legend(title="tiny <0.1% · small <1% · medium <10%", fontsize=8, title_fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
        _save(fig, out / "fig_dataset_classes_sizes.png", made)
        plt.close(fig)

    def measured(cid, metric=None):
        return [c for c in comps if c["comparison_id"] == cid and c["status"] == "measured" and (metric is None or c["metric"] == metric)]

    cls = read_csv(metrics / "classification_results.csv")
    if cls:
        runs = [latest(cls, e) for e in ("C1", "C2", "C3", "C1-TN", "C2-TN")]
        runs = [r for r in runs if r]
        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(runs))
        for i, (col, lab, c) in enumerate((("test_macro_f1", "macro-F1", "#2f978a"), ("test_accuracy", "accuracy", "#94a3b8"))):
            ax.bar(x + (i - 0.5) * 0.38, [num(r.get(col)) or 0 for r in runs], 0.38, label=lab, color=c)
        ax.set_xticks(x, [f"{r['exp_id']}\n{r['arch']}" for r in runs])
        ax.set_ylim(0, 1)
        ax.set_ylabel("test score")
        ax.set_title("RQ1 — classification: from scratch vs transfer learning")
        ax.legend()
        _save(fig, out / "fig_rq1_classification.png", made)
        plt.close(fig)

    det = read_csv(metrics / "detection_results.csv")
    pts = [(e, latest(det, e)) for e in ("D1", "D2", "D3", "D4")]
    pts = [(e, r) for e, r in pts if r and num(r.get("test_box_map50_95")) is not None and num(r.get("latency_ms_cpu")) is not None]
    if pts:
        fig, ax = plt.subplots(figsize=(6, 4))
        for e, r in pts:
            ax.scatter(num(r["latency_ms_cpu"]), num(r["test_box_map50_95"]), s=60, color="#2f978a")
            ax.annotate(f"{e} {r['model']} {r['imgsz']}", (num(r["latency_ms_cpu"]), num(r["test_box_map50_95"])),
                        textcoords="offset points", xytext=(6, 4), fontsize=9)
        ax.set_xlabel("CPU latency per image, batch 1 (ms)")
        ax.set_ylabel("test mAP50-95")
        ax.set_title("RQ2 — accuracy vs speed (detection)")
        _save(fig, out / "fig_rq2_accuracy_vs_latency.png", made)
        plt.close(fig)

    rq3 = [c for c in measured(4) if c["metric"] in ("cambodia_box_map50", "test_box_map50")]
    if rq3:
        fig, ax = plt.subplots(figsize=(6, 4))
        labels = ["Cambodian test" if "cambodia" in c["metric"] else "TACO test" for c in rq3]
        x = np.arange(len(rq3))
        ax.bar(x - 0.2, [c["baseline_value"] for c in rq3], 0.4, label="D1: TACO only", color="#94a3b8")
        ax.bar(x + 0.2, [c["variant_value"] for c in rq3], 0.4, label="D3: TACO + Cambodian", color="#2f978a")
        ax.set_xticks(x, labels)
        ax.set_ylabel("mAP50")
        ax.set_title("RQ3 — effect of local Cambodian training data")
        ax.legend()
        _save(fig, out / "fig_rq3_cambodian_data.png", made)
        plt.close(fig)

    per = read_csv(metrics / "coverage_per_image.csv")
    s1 = latest([r for r in read_csv(metrics / "coverage_summary.csv") if r.get("split") == "test"], "S1")
    per = [r for r in per if s1 and r["run"] == s1["run"] and r.get("split") == "test"]
    if per:
        gt = np.array([num(r["gt_mask_coverage"]) for r in per])
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for key, lab, col in (("pred_box_coverage", "boxes", "#ea580c"), ("pred_mask_coverage", "masks", "#2f978a")):
            ax[0].scatter(gt, [num(r[key]) for r in per], s=14, alpha=0.7, label=lab, color=col)
        lim = max(1.0, float(np.nanmax(gt)) * 1.1)
        ax[0].plot([0, lim], [0, lim], "k--", lw=1, label="perfect")
        ax[0].set_xlabel("ground-truth coverage (%)")
        ax[0].set_ylabel("estimated coverage (%)")
        ax[0].set_title("Coverage per test image")
        ax[0].legend()
        if cov_stats:
            ax[1].bar(["boxes", "masks"], [cov_stats["mae_box"], cov_stats["mae_mask"]], color=["#ea580c", "#2f978a"])
            ax[1].set_ylabel("mean absolute error (percentage points)")
            ax[1].set_title(f"Coverage MAE (n={cov_stats['images']}; Δ CI95 {cov_stats['ci95'][0]:.2f}…{cov_stats['ci95'][1]:.2f})")
        fig.suptitle("RQ4 — segmentation vs bounding boxes for visible coverage")
        _save(fig, out / "fig_rq4_coverage.png", made)
        plt.close(fig)

    trk = read_csv(metrics / "tracking_results.csv")
    t1 = sorted({r["run"] for r in trk if r["run"].startswith("T1_")})
    clips = [r for r in trk if t1 and r["run"] == t1[-1] and r["video"] != "ALL" and num(r.get("manual_total")) is not None]
    if clips:
        fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(clips) + 2), 4.2))
        x = np.arange(len(clips))
        for i, (k, lab, col) in enumerate((("manual_total", "manual", "#1e293b"), ("tracking", "tracking (unique IDs)", "#2f978a"),
                                           ("frame_max", "busiest frame", "#94a3b8"), ("frame_sum", "sum over frames", "#ea580c"))):
            ax.bar(x + (i - 1.5) * 0.2, [num(r[k]) for r in clips], 0.2, label=lab, color=col)
        ax.set_yscale("symlog")
        ax.set_xticks(x, [r["video"] for r in clips], rotation=20, ha="right")
        ax.set_ylabel("items (log scale)")
        ax.set_title("RQ5 — counting unique litter items in video")
        ax.legend(fontsize=8)
        _save(fig, out / "fig_rq5_counting.png", made)
        plt.close(fig)

    sp = measured(8)
    if sp:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        lat = [c for c in sp if c["metric"] == "latency_ms_batch1"]
        if lat:
            x = np.arange(len(lat))
            ax.bar(x - 0.2, [c["baseline_value"] for c in lat], 0.4, label="CPU", color="#94a3b8")
            ax.bar(x + 0.2, [c["variant_value"] for c in lat], 0.4, label="GPU (T4)", color="#2f978a")
            ax.set_xticks(x, [c["comparison"].split("(")[-1].rstrip(")") for c in lat])
            ax.set_ylabel("ms per image")
            ax.set_title("CPU vs GPU inference (batch 1)")
            ax.legend()
            _save(fig, out / "fig_cpu_vs_gpu.png", made)
        plt.close(fig)
    return made


def per_class_figure(pcf: dict | None, imbalance: dict | None, out: Path, made: list[str]) -> None:
    if not pcf or not imbalance or "D1" not in pcf:
        return
    plt = _plt()
    d = pcf["D1"]
    keys = sorted(d["ap50"])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = [imbalance["instances_train"][k] for k in keys]
    y = [d["ap50"][k] for k in keys]
    sc = ax.scatter(x, y, c=[imbalance["tiny_share_percent"][k] for k in keys], cmap="viridis_r", s=60)
    for k, xi, yi in zip(keys, x, y):
        ax.annotate(k, (xi, yi), textcoords="offset points", xytext=(5, 3), fontsize=8)
    ax.margins(x=0.18, y=0.1)  # room for the class labels
    fig.colorbar(sc, label="% tiny objects")
    ax.set_xlabel("training instances")
    ax.set_ylabel("test AP50 (D1)")
    ax.set_title(f"Class imbalance vs per-class AP (Spearman ρ = {d['spearman_train_instances_vs_ap50']})")
    _save(fig, out / "fig_class_imbalance_vs_ap.png", made)
    plt.close(fig)


# ============================================================ markdown

def md_table(rows: list[dict], cols: list[str]) -> str:
    def f(v):
        if v is None or v == "":
            return "—"
        if isinstance(v, float):
            return f"{v:.4g}"
        return str(v)

    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(f(r.get(c)) for c in cols) + " |\n" for r in rows)


def write_markdown(path: Path, comps: list[dict], result: dict) -> None:
    lines = ["# Results tables (generated)", "",
             f"Generated by `scripts/final_analysis.py` on {result['generated_at']} from `experiments/metrics/`. "
             "Do not edit by hand; re-run the script after new experiments. \"pending\" = the experiment has not been run.", ""]
    imb = result.get("class_imbalance")
    if imb:
        lines += ["## Dataset and class imbalance", "",
                  f"Most frequent class: **{imb['most_frequent']}**, least frequent: **{imb['least_frequent']}**, "
                  f"imbalance ratio **{imb['imbalance_ratio']}:1**. Classes with fewer than 40 test objects: "
                  f"{', '.join(imb['classes_with_under_40_test_instances']) or 'none'}.", "",
                  md_table([{"class": k, "total": imb["instances_total"][k], "train": imb["instances_train"][k],
                             "test": imb["instances_test"][k], "tiny %": imb["tiny_share_percent"][k]}
                            for k in imb["instances_total"]], ["class", "total", "train", "test", "tiny %"]), ""]
    for cid in sorted({c["comparison_id"] for c in comps}):
        rows = [c for c in comps if c["comparison_id"] == cid]
        lines += [f"## {cid}. {rows[0]['comparison']} ({rows[0]['research_question']})", ""]
        for name in dict.fromkeys(r["comparison"] for r in rows):
            sub = [r for r in rows if r["comparison"] == name]
            if len({r["comparison"] for r in rows}) > 1:
                lines += [f"**{name}**", ""]
            lines += [md_table(sub, ["metric", "baseline", "baseline_value", "variant", "variant_value", "difference", "relative_change_pct", "status"]), ""]
            if sub[0]["notes"]:
                lines += [f"_{sub[0]['notes']}_", ""]
    for key, title in (("classification_tests", "Classification: paired bootstrap and McNemar"),
                       ("coverage_test", "Coverage: paired per-image comparison"),
                       ("counting_test", "Counting: per-clip comparison"),
                       ("per_class_vs_frequency", "Per-class AP vs class frequency"),
                       ("failure_analysis", "Failure analysis")):
        if result.get(key):
            lines += [f"## {title}", "", "```json", json.dumps(result[key], indent=1), "```", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


# ============================================================ main

RQ_TEXT = {
    "RQ1": "How does transfer learning affect litter classification performance compared with a CNN trained from scratch?",
    "RQ2": "What is the trade-off between detection accuracy and computational efficiency?",
    "RQ3": "Does adding locally collected Cambodian data improve detection performance on Cambodian environments?",
    "RQ4": "Does instance segmentation provide more accurate visible litter coverage estimates than bounding boxes?",
    "RQ5": "How effectively can object tracking reduce repeated counting in video footage?",
}


def run(metrics: Path, figures_dir: Path, results_dir: Path, predictions: Path | None) -> dict:
    comps = compare_rows(metrics)
    cov_rows, cov_stats = coverage_comparison(metrics)
    cnt_rows, cnt_stats = counting_comparison(metrics)
    comps += cov_rows + cnt_rows + speed_comparison(metrics)
    comps.sort(key=lambda c: c["comparison_id"])
    imbalance = class_imbalance(metrics)
    pcf = per_class_vs_frequency(metrics, imbalance)
    result = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "source": metrics.resolve().relative_to(REPO_ROOT).as_posix() if metrics.resolve().is_relative_to(REPO_ROOT) else metrics.name,
        "dataset_summary": json.loads((metrics / "dataset_summary.json").read_text(encoding="utf-8"))
        if (metrics / "dataset_summary.json").exists() else None,
        "class_imbalance": imbalance,
        "comparisons": comps,
        "classification_tests": classification_stats(metrics, predictions),
        "coverage_test": cov_stats,
        "counting_test": cnt_stats,
        "per_class_vs_frequency": pcf,
        "failure_analysis": failure_analysis(metrics),
        "research_questions": {},
    }
    for rq, text in RQ_TEXT.items():
        ev = [c for c in comps if c["research_question"] == rq]
        done = [c for c in ev if c["status"] == "measured"]
        result["research_questions"][rq] = {
            "question": text,
            "status": "answerable" if done else "pending",
            "measured_comparisons": len(done), "total_comparisons": len(ev),
            "evidence": [f"{c['comparison']}: {c['metric']} {c['baseline']}={c['baseline_value']:.4g} vs "
                         f"{c['variant']}={c['variant_value']:.4g} (diff {c['difference']:+.4g})" for c in done],
        }
    fields = ["comparison_id", "comparison", "research_question", "baseline", "variant", "baseline_run", "variant_run",
              "metric", "higher_is_better", "baseline_value", "variant_value", "difference", "relative_change_pct",
              "variant_better", "status", "notes"]
    metrics.mkdir(parents=True, exist_ok=True)
    with open(metrics / "final_comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows({k: ("" if c[k] is None else c[k]) for k in fields} for c in comps)
    made = figures(metrics, figures_dir, comps, imbalance, cov_stats, cnt_stats)
    per_class_figure(pcf, imbalance, figures_dir, made)
    result["figures"] = made
    (metrics / "final_results.json").write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    write_markdown(results_dir / "results_tables.md", comps, result)
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metrics", default=str(REPO_ROOT / "experiments" / "metrics"))
    p.add_argument("--figures", default=str(REPO_ROOT / "report" / "figures"))
    p.add_argument("--results", default=str(REPO_ROOT / "report" / "results"))
    p.add_argument("--predictions", help="folder with <run>_test_predictions.csv (classification) for paired tests")
    a = p.parse_args()
    pred = Path(a.predictions) if a.predictions else Path(a.metrics) / "classification_predictions"
    r = run(Path(a.metrics), Path(a.figures), Path(a.results), pred if pred.exists() else None)
    measured = sum(c["status"] == "measured" for c in r["comparisons"])
    print(f"{measured}/{len(r['comparisons'])} comparison rows measured; figures: {', '.join(r['figures']) or 'none'}")
    for rq, v in r["research_questions"].items():
        print(f"  {rq}: {v['status']} ({v['measured_comparisons']}/{v['total_comparisons']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
