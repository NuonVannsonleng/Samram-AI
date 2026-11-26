"""Levels 2 and 3 — train and evaluate YOLOv8 detection (D*) and segmentation (S*) experiments.

  python scripts/yolo_experiments.py train --exp D1 --data /content/data/merged_yolo --runs <Drive runs dir> [--smoke]
  python scripts/yolo_experiments.py evaluate --exp D1 --data /content/data/merged_yolo --runs <Drive runs dir>

Settings come from configs/training.yaml (yolo_common + detection/segmentation). Training resumes
from <run>/weights/last.pt after a Colab disconnect. Evaluation uses the best checkpoint on the
fixed test split (and the Cambodian test split when it exists) and writes:
  experiments/metrics/{detection,segmentation}_results.csv     one row per run
  experiments/metrics/{detection,segmentation}_per_class.csv   AP per class
  experiments/metrics/{detection,segmentation}_errors.csv      TP / FP types / FN by size, per class
  experiments/plots/...                                         curves, confusion matrix, examples
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, load_classes, load_yaml, make_experiment_id  # noqa: E402

DATA_YAMLS = {"taco": "data_taco.yaml", "taco_cambodia": "data_taco_cambodia.yaml"}
CAMBODIA_TEST_YAML = "data_test_cambodia.yaml"


# ============================================================ config / paths

def experiment(exp_id: str) -> tuple[dict, dict, str]:
    cfg = load_yaml("training.yaml")
    section = "detection" if exp_id.upper().startswith("D") else "segmentation"
    if exp_id not in cfg[section]:
        raise KeyError(f"{exp_id} not in training.yaml > {section}")
    return cfg, cfg[section][exp_id], section


def model_tag(model: str) -> str:
    return Path(model).stem


def find_run(runs: Path, exp_id: str, e: dict) -> Path:
    """Unfinished run of any date first (resume), else the latest finished one, else a new one."""
    found = sorted(runs.glob(f"{exp_id}_{model_tag(e['model'])}_{e['data']}_{e['imgsz']}_*"))
    for d in found:
        if (d / "weights" / "last.pt").exists() and not (d / "done.json").exists():
            return d
    done = [d for d in found if (d / "done.json").exists()]
    return done[-1] if done else runs / make_experiment_id(exp_id, model_tag(e["model"]), e["data"], e["imgsz"])


def data_yaml(data_dir: Path, key: str) -> Path:
    p = Path(data_dir) / DATA_YAMLS[key]
    if not p.exists():
        hint = " (needs the Cambodian dataset; rerun notebook 00 with it)" if key == "taco_cambodia" else ""
        raise FileNotFoundError(f"{p} not found{hint}")
    return p


# ============================================================ training

def train(exp_id: str, data_dir: str | Path, runs: str | Path, smoke: bool = False, resume: bool = True,
          device=None, epochs: int | None = None) -> Path:
    """`epochs` overrides the config, for quick local tests only (results would not be comparable)."""
    from ultralytics import YOLO

    cfg, e, _ = experiment(exp_id)
    common = cfg["yolo_common"]
    runs = Path(runs)
    runs.mkdir(parents=True, exist_ok=True)
    if smoke:
        run_dir = runs / ("SMOKE_" + make_experiment_id(exp_id, model_tag(e["model"]), e["data"], e["imgsz"]))
        shutil.rmtree(run_dir, ignore_errors=True)
        resume = False
    else:
        run_dir = find_run(runs, exp_id, e)
        if (run_dir / "done.json").exists():
            if resume:
                print(f"{run_dir.name} already trained; skipping (resume=False retrains)")
                return run_dir
            shutil.rmtree(run_dir)

    last = run_dir / "weights" / "last.pt"
    t0 = time.time()
    if resume and last.exists():
        print(f"Resuming {run_dir.name} from {last}")
        YOLO(str(last)).train(resume=True)
    else:
        aug = common["augmentation"]
        args = dict(
            data=str(data_yaml(Path(data_dir), e["data"])),
            epochs=1 if smoke else (epochs or common["epochs"]),
            imgsz=e["imgsz"],
            batch=e["batch"],
            patience=common["patience"],
            optimizer=common["optimizer"],
            lr0=common["lr0"],
            momentum=common["momentum"],
            weight_decay=common["weight_decay"],
            nbs=common["nbs"],
            amp=common["amp"],
            cache=common["cache"],
            workers=common["workers"],
            save_period=common["save_period"],
            seed=cfg["seed"],
            deterministic=True,
            project=str(runs),
            name=run_dir.name,
            exist_ok=True,
            plots=True,
            verbose=True,
            **aug,
        )
        if smoke:
            args.update(fraction=0.1, close_mosaic=0, plots=False)
        if device is not None:
            args["device"] = device
        YOLO(e["model"]).train(**args)

    import ultralytics
    meta = {"exp_id": exp_id, **e, "smoke": smoke, "ultralytics": ultralytics.__version__,
            "this_session_minutes": round((time.time() - t0) / 60, 1)}
    (run_dir / "done.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return run_dir


def training_summary(run_dir: Path) -> dict:
    """Epochs run, best epoch (Ultralytics fitness) and training time from results.csv."""
    path = run_dir / "results.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        return {}
    suffix = "(M)" if f"metrics/mAP50-95(M)" in rows[0] else "(B)"

    def fitness(r):
        return 0.1 * float(r[f"metrics/mAP50{suffix}"]) + 0.9 * float(r[f"metrics/mAP50-95{suffix}"])

    best = max(rows, key=fitness)
    out = {"epochs_run": len(rows), "best_epoch": int(float(best["epoch"])) + (0 if int(float(rows[0]["epoch"])) else 1)}
    if "time" in rows[-1]:
        out["train_minutes"] = round(float(rows[-1]["time"]) / 60, 1)
    return out


# ============================================================ evaluation helpers

def read_list(path: Path) -> list[Path]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append((path.parent / line[2:]) if line.startswith("./") else Path(line))
    return out


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_gt(img: Path, w: int, h: int) -> list[tuple[int, list[float]]]:
    """Ground truth boxes (pixels, xyxy) from a YOLO polygon or box label file."""
    out = []
    lbl = label_path(img)
    if not lbl.exists():
        return out
    for line in lbl.read_text(encoding="utf-8").splitlines():
        v = line.split()
        if not v:
            continue
        cls, vals = int(v[0]), [float(x) for x in v[1:]]
        if len(vals) == 4:
            cx, cy, bw, bh = vals
            box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
        else:
            xs, ys = vals[0::2], vals[1::2]
            box = [min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h]
        out.append((cls, box))
    return out


def iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def size_bucket(box: list[float], w: int, h: int) -> str:
    frac = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)
    return "tiny" if frac < 0.001 else "small" if frac < 0.01 else "medium" if frac < 0.1 else "large"


def predict_all(model, images: list[Path], imgsz: int, conf: float = 0.001, iou_nms: float = 0.7) -> dict:
    """Low-threshold predictions for every image (reused by COCO AP and error analysis)."""
    preds = {}
    for r in model.predict(source=[str(p) for p in images], imgsz=imgsz, conf=conf, iou=iou_nms, max_det=300,
                           stream=True, verbose=False):
        p = Path(r.path)
        h, w = r.orig_shape
        boxes = r.boxes
        preds[p] = {
            "w": w, "h": h,
            "cls": boxes.cls.int().tolist(),
            "conf": boxes.conf.tolist(),
            "xyxy": boxes.xyxy.tolist(),
        }
    return preds


def coco_box_ap(preds: dict, num_classes: int) -> dict:
    """COCO-style box AP including AP for small / medium / large objects (pixel areas at the stored 1280 px images)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, anns, dets = [], [], []
    for i, (img, p) in enumerate(sorted(preds.items())):
        images.append({"id": i, "width": p["w"], "height": p["h"], "file_name": img.name})
        for cls, b in read_gt(img, p["w"], p["h"]):
            bw, bh = b[2] - b[0], b[3] - b[1]
            anns.append({"id": len(anns) + 1, "image_id": i, "category_id": cls, "bbox": [b[0], b[1], bw, bh],
                         "area": bw * bh, "iscrowd": 0})
        for cls, c, b in zip(p["cls"], p["conf"], p["xyxy"]):
            dets.append({"image_id": i, "category_id": cls, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": c})
    if not anns or not dets:
        return {}
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": c} for c in range(num_classes)]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
        dt = gt.loadRes(dets)
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    clean = lambda x: round(float(x), 4) if x >= 0 else None  # noqa: E731  (-1 = no objects of that size)
    return {"coco_ap": clean(s[0]), "coco_ap50": clean(s[1]), "coco_ap_small": clean(s[3]),
            "coco_ap_medium": clean(s[4]), "coco_ap_large": clean(s[5]), "coco_ar100": clean(s[8])}


def error_analysis(preds: dict, num_classes: int, ea: dict) -> tuple[list[dict], dict]:
    """At a deployment threshold: true positives, false-positive types and missed objects by size."""
    stats = defaultdict(Counter)
    per_image = {}
    for img, p in preds.items():
        gts = read_gt(img, p["w"], p["h"])
        matched = [False] * len(gts)
        tp = fp = 0
        order = sorted((i for i, c in enumerate(p["conf"]) if c >= ea["conf"]), key=lambda i: -p["conf"][i])
        for i in order:
            cls, box = p["cls"][i], p["xyxy"][i]
            ious = [iou(box, g[1]) for g in gts]
            same = [(v, j) for j, v in enumerate(ious) if gts[j][0] == cls and not matched[j]]
            best_same = max(same, default=(0.0, -1))
            if best_same[0] >= ea["iou_match"]:
                matched[best_same[1]] = True
                stats[cls]["tp"] += 1
                tp += 1
                continue
            fp += 1
            any_hit = [j for j, v in enumerate(ious) if v >= ea["iou_match"]]
            if any(gts[j][0] != cls for j in any_hit):
                kind = "fp_wrong_class"
            elif any_hit:
                kind = "fp_duplicate"
            elif best_same[0] >= ea["iou_poor_localisation"]:
                kind = "fp_poor_localisation"
            else:
                kind = "fp_background"
            stats[cls][kind] += 1
            stats[cls]["fp"] += 1
        fn = 0
        for j, (cls, box) in enumerate(gts):
            stats[cls]["gt"] += 1
            stats[cls][f"gt_{size_bucket(box, p['w'], p['h'])}"] += 1
            if not matched[j]:
                fn += 1
                stats[cls]["fn"] += 1
                stats[cls][f"fn_{size_bucket(box, p['w'], p['h'])}"] += 1
        per_image[img] = {"tp": tp, "fp": fp, "fn": fn, "gt": len(gts)}

    classes = load_classes()
    rows = []
    for c in range(num_classes):
        s = stats[c]
        row = {"class": classes[c]["key"], "gt": s["gt"], "tp": s["tp"], "fp": s["fp"], "fn": s["fn"],
               "precision": round(s["tp"] / (s["tp"] + s["fp"]), 4) if s["tp"] + s["fp"] else None,
               "recall": round(s["tp"] / s["gt"], 4) if s["gt"] else None}
        for k in ("fp_background", "fp_wrong_class", "fp_poor_localisation", "fp_duplicate"):
            row[k] = s[k]
        for b in ("tiny", "small", "medium", "large"):
            row[f"recall_{b}"] = round(1 - s[f"fn_{b}"] / s[f"gt_{b}"], 4) if s[f"gt_{b}"] else None
            row[f"gt_{b}"] = s[f"gt_{b}"]
        rows.append(row)
    return rows, per_image


def latency_ms(model, images: list[Path], imgsz: int, device) -> float | None:
    """Batch-1 end-to-end time per image (pre-process + inference + NMS)."""
    if not images:
        return None
    try:
        model.predict(source=str(images[0]), imgsz=imgsz, device=device, verbose=False)  # warm-up
        total = []
        for img in images:
            r = model.predict(source=str(img), imgsz=imgsz, device=device, verbose=False)[0]
            total.append(sum(r.speed.values()))
        return round(sum(total) / len(total), 2)
    except Exception as exc:
        print(f"latency on {device} skipped: {exc}")
        return None


def draw_examples(preds: dict, per_image: dict, path: Path, title: str, conf: float, n: int = 6) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw

    classes = load_classes()
    colors = {c["id"]: c["color"] for c in classes}
    names = {c["id"]: c["name"] for c in classes}
    imgs = sorted(per_image)
    worst = sorted(imgs, key=lambda i: -(per_image[i]["fp"] + per_image[i]["fn"]))[: n // 2]
    rest = [i for i in imgs if i not in worst]
    typical = rest[:: max(1, len(rest) // max(1, n - len(worst)))][: n - len(worst)]
    picks = typical + worst
    if not picks:
        return
    cols = 3
    rows = (len(picks) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = [axes] if rows * cols == 1 else list(getattr(axes, "flat", axes))
    for ax in axes:
        ax.axis("off")
    for ax, img in zip(axes, picks):
        p = preds[img]
        with Image.open(img) as im:
            im = im.convert("RGB")
        d = ImageDraw.Draw(im)
        for _, box in read_gt(img, p["w"], p["h"]):
            d.rectangle(box, outline=(255, 255, 255), width=5)
        for cls, c, box in zip(p["cls"], p["conf"], p["xyxy"]):
            if c < conf:
                continue
            col = colors.get(cls, "#FF0000")
            d.rectangle(box, outline=col, width=3)
            d.text((box[0] + 4, box[1] + 2), f"{names.get(cls, cls)} {c:.2f}", fill=col)
        s = per_image[img]
        tag = "hardest" if img in worst else "typical"
        ax.imshow(im)
        ax.set_title(f"{tag}: {img.name}\nTP {s['tp']}  FP {s['fp']}  missed {s['fn']}  (GT {s['gt']})", fontsize=9)
    fig.suptitle(f"{title} — white = ground truth, coloured = prediction (conf ≥ {conf})")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def upsert_csv(path: Path, rows: list[dict], key: tuple[str, ...]) -> None:
    existing = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    new_keys = {tuple(str(r[k]) for k in key) for r in rows}
    keep = [r for r in existing if tuple(r[k] for k in key) not in new_keys]
    allrows = keep + [{k: ("" if v is None else str(v)) for k, v in r.items()} for r in rows]
    fields = list(dict.fromkeys(k for r in allrows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(allrows)


def copy_first(run_dir: Path, names: list[str], dst: Path) -> None:
    for n in names:
        for src in run_dir.rglob(n):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
            return


# ============================================================ evaluation

def evaluate(exp_id: str, data_dir: str | Path, runs: str | Path, metrics_dir: str | Path | None = None,
             plots_dir: str | Path | None = None, run_dir: str | Path | None = None, device=None) -> dict:
    import torch
    from ultralytics import YOLO

    cfg, e, section = experiment(exp_id)
    data_dir = Path(data_dir)
    run_dir = Path(run_dir) if run_dir else find_run(Path(runs), exp_id, e)
    metrics_dir = Path(metrics_dir or REPO_ROOT / "experiments" / "metrics")
    plots_dir = Path(plots_dir or REPO_ROOT / "experiments" / "plots")
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"{best} not found — train {exp_id} first")
    model = YOLO(str(best))
    task = model.task
    nc = len(load_classes())
    ea = cfg["error_analysis"]
    imgsz = e["imgsz"]
    gpu = torch.cuda.is_available()
    run = run_dir.name

    result = {"run": run, "exp_id": exp_id, "task": task, "model": model_tag(e["model"]), "data": e["data"],
              "imgsz": imgsz, "batch": e["batch"], **training_summary(run_dir),
              "params_millions": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2),
              "model_size_mb": round(best.stat().st_size / 1024**2, 1),
              "gpu": torch.cuda.get_device_name(0) if gpu else ""}
    per_class, errors = [], []

    test_sets = [("test", data_yaml(data_dir, "taco"))]
    if (data_dir / CAMBODIA_TEST_YAML).exists():
        test_sets.append(("cambodia", data_dir / CAMBODIA_TEST_YAML))

    for tag, yaml_path in test_sets:
        m = model.val(data=str(yaml_path), split="test", imgsz=imgsz, batch=e["batch"], conf=0.001, iou=0.7,
                      plots=True, project=str(run_dir), name=f"eval_{tag}", exist_ok=True, verbose=False,
                      **({"device": device} if device is not None else {}))
        kinds = [("box", m.box)] + ([("mask", m.seg)] if task == "segment" else [])
        for kind, met in kinds:
            result[f"{tag}_{kind}_map50"] = round(float(met.map50), 4)
            result[f"{tag}_{kind}_map50_95"] = round(float(met.map), 4)
            result[f"{tag}_{kind}_precision"] = round(float(met.mp), 4)
            result[f"{tag}_{kind}_recall"] = round(float(met.mr), 4)
            for i, c in enumerate(met.ap_class_index):
                per_class.append({"run": run, "split": tag, "kind": kind, "class": m.names[int(c)],
                                  "ap50": round(float(met.ap50[i]), 4), "ap50_95": round(float(met.ap[i]), 4)})

        data = load_yaml_file(yaml_path)
        images = read_list(Path(data["path"]) / data["test"])
        preds = predict_all(model, images, imgsz)
        result.update({f"{tag}_{k}": v for k, v in coco_box_ap(preds, nc).items()})
        rows, per_image = error_analysis(preds, nc, ea)
        errors += [{"run": run, "split": tag, **r} for r in rows]
        draw_examples(preds, per_image, plots_dir / f"{section}_examples" / f"{run}_{tag}.png", f"{run} ({tag})", ea["conf"])
        result[f"{tag}_images"] = len(images)

    bench = images_for_speed(data_dir, cfg["yolo_common"]["speed_benchmark_images"])
    result["latency_ms_gpu"] = latency_ms(model, bench, imgsz, 0) if gpu else None
    result["latency_ms_cpu"] = latency_ms(model, bench[:10], imgsz, "cpu")
    if result["latency_ms_gpu"]:
        result["fps_gpu"] = round(1000 / result["latency_ms_gpu"], 1)
    if result["latency_ms_cpu"]:
        result["fps_cpu"] = round(1000 / result["latency_ms_cpu"], 2)

    curves = plots_dir / f"{section}_curves"
    copy_first(run_dir, ["results.png"], curves / f"{run}_training.png")
    copy_first(run_dir / "eval_test", ["confusion_matrix_normalized.png"], curves / f"{run}_confusion.png")
    pr = "MaskPR_curve.png" if task == "segment" else "BoxPR_curve.png"
    copy_first(run_dir / "eval_test", [pr, "PR_curve.png"], curves / f"{run}_pr_curve.png")

    upsert_csv(metrics_dir / f"{section}_results.csv", [result], ("run",))
    upsert_csv(metrics_dir / f"{section}_per_class.csv", per_class, ("run", "split", "kind", "class"))
    upsert_csv(metrics_dir / f"{section}_errors.csv", errors, ("run", "split", "class"))
    (run_dir / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def load_yaml_file(path: Path) -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def images_for_speed(data_dir: Path, n: int) -> list[Path]:
    data = load_yaml_file(data_yaml(data_dir, "taco"))
    imgs = read_list(Path(data["path"]) / data["test"])
    return imgs[:: max(1, len(imgs) // n)][:n]


def compare(section: str = "detection", baseline: str = "D1", metrics_dir: str | Path | None = None):
    """Each experiment against the baseline: the controlled comparisons D1-D2, D1-D3, D1-D4."""
    import pandas as pd

    metrics_dir = Path(metrics_dir or REPO_ROOT / "experiments" / "metrics")
    df = pd.read_csv(metrics_dir / f"{section}_results.csv")
    df = df[~df["run"].str.startswith("SMOKE")]
    cols = [c for c in ["test_box_map50", "test_box_map50_95", "test_box_recall", "test_coco_ap_small",
                        "cambodia_box_map50", "cambodia_box_map50_95", "latency_ms_gpu", "latency_ms_cpu",
                        "params_millions", "model_size_mb", "train_minutes"] if c in df.columns]
    base = df[df["exp_id"] == baseline]
    if base.empty:
        return df[["exp_id", "run"] + cols]
    b = base.iloc[-1]
    out = df[["exp_id", "model", "data", "imgsz"] + cols].copy()
    for c in ("test_box_map50", "test_box_map50_95", "cambodia_box_map50"):
        if c in df.columns:
            out[f"diff_{c}_vs_{baseline}"] = (df[c] - b[c]).round(4)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["train", "evaluate"])
    p.add_argument("--exp", required=True)
    p.add_argument("--data", required=True, help="merged_yolo folder")
    p.add_argument("--runs", required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--device")
    p.add_argument("--epochs", type=int, help="override for quick local tests only")
    p.add_argument("--metrics-dir")
    p.add_argument("--plots-dir")
    a = p.parse_args()
    if a.action == "train":
        train(a.exp, a.data, a.runs, smoke=a.smoke, resume=not a.no_resume, device=a.device, epochs=a.epochs)
    else:
        evaluate(a.exp, a.data, a.runs, a.metrics_dir, a.plots_dir, device=a.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
