"""Phase 1 data preparation.

  python scripts/prepare_data.py taco --taco-ann <annotations.json> --taco-images <dir> [--local-ann ... --local-images ...]
  python scripts/prepare_data.py trashnet --src <dataset-resized dir>

`taco` builds one YOLO segmentation dataset (polygon labels; Ultralytics derives boxes from
them for detection models), split lists + data yaml files, classification crops, split
manifests and dataset statistics. `--no-images` computes splits and statistics from the
annotation file alone.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, load_classes, load_yaml  # noqa: E402

SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------- data model

@dataclass
class ImageRecord:
    source: str                 # "taco" or "cambodia"
    image_id: int
    file_name: str              # path relative to the source image folder
    width: int                  # size the annotations refer to
    height: int
    group: str
    anns: list[dict] = field(default_factory=list)   # mapped annotations only
    split: str = ""

    @property
    def stem(self) -> str:
        if self.source == "taco":
            return "taco_" + self.file_name.replace("batch_", "b").replace("/", "_").rsplit(".", 1)[0]
        return "kh_" + Path(self.file_name).stem

    def class_counts(self) -> Counter:
        return Counter(a["class_id"] for a in self.anns)


# ---------------------------------------------------------------- mapping

def taco_category_map(coco: dict, classes: list[dict]) -> dict[int, int]:
    mapping_cfg = load_yaml("taco_mapping.yaml")
    key_to_id = {c["key"]: c["id"] for c in classes}
    name_to_class: dict[str, int] = {}
    for key, names in mapping_cfg.items():
        if key not in key_to_id:
            raise ValueError(f"taco_mapping.yaml uses unknown class key {key!r}")
        for n in names:
            if n in name_to_class:
                raise ValueError(f"TACO category {n!r} is mapped twice")
            name_to_class[n] = key_to_id[key]
    result, unmapped = {}, []
    for cat in coco["categories"]:
        if cat["name"] not in name_to_class:
            unmapped.append(cat["name"])
        else:
            result[cat["id"]] = name_to_class[cat["name"]]
    if unmapped:
        raise ValueError(f"TACO categories missing from taco_mapping.yaml: {unmapped}")
    extra = set(name_to_class) - {c["name"] for c in coco["categories"]}
    if extra:
        raise ValueError(f"taco_mapping.yaml names not found in annotations: {sorted(extra)}")
    return result


def local_category_map(coco: dict, classes: list[dict]) -> dict[int, int]:
    """Cambodian export must use the project class keys or display names (case-insensitive)."""
    lookup = {}
    for c in classes:
        lookup[c["key"].lower()] = c["id"]
        lookup[c["name"].lower()] = c["id"]
    result, unknown = {}, []
    for cat in coco["categories"]:
        cid = lookup.get(str(cat["name"]).strip().lower())
        if cid is None:
            unknown.append(cat["name"])
        else:
            result[cat["id"]] = cid
    if unknown:
        # Roboflow exports add a parent category (e.g. "litter") with no annotations; allow that.
        used = {a["category_id"] for a in coco["annotations"]}
        real_unknown = [c["name"] for c in coco["categories"] if c["name"] in unknown and c["id"] in used]
        if real_unknown:
            raise ValueError(f"Cambodian categories not in classes.yaml: {real_unknown}")
    return result


def local_group(file_name: str) -> str:
    stem = Path(file_name).stem
    return stem.rsplit("_", 1)[0] if "_" in stem else stem


def build_records(coco: dict, source: str, cat_map: dict[int, int]) -> tuple[list[ImageRecord], Counter]:
    issues = Counter()
    records = {}
    for img in coco["images"]:
        group = img["file_name"] if source == "taco" else local_group(img["file_name"])
        records[img["id"]] = ImageRecord(source, img["id"], img["file_name"], img["width"], img["height"], group)
    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0):
            issues["skipped_crowd"] += 1
            continue
        rec = records.get(ann["image_id"])
        if rec is None:
            issues["annotation_without_image"] += 1
            continue
        if ann["category_id"] not in cat_map:
            issues["unmapped_category"] += 1
            continue
        x, y, w, h = ann["bbox"]
        if w <= 0 or h <= 0:
            issues["invalid_bbox"] += 1
            continue
        rec.anns.append({**ann, "class_id": cat_map[ann["category_id"]]})
    return sorted(records.values(), key=lambda r: r.image_id), issues


# ---------------------------------------------------------------- splitting

def search_split(records: list[ImageRecord], ratios: dict[str, float], seed: int, trials: int) -> dict[str, str]:
    """Assign whole groups to splits. Tries `trials` seeded shuffles and keeps the one whose
    per-class instance shares are closest to the target ratios. Uses labels only, never model output."""
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in records:
        groups[r.group].append(r)
    names = sorted(groups)
    g_counts = {g: sum((r.class_counts() for r in groups[g]), Counter()) for g in names}
    g_images = {g: len(groups[g]) for g in names}
    total_images = sum(g_images.values())
    class_totals = sum(g_counts.values(), Counter())
    split_names = [s for s in SPLITS if ratios.get(s, 0) > 0]

    rng = random.Random(seed)
    best, best_score = None, float("inf")
    for _ in range(trials):
        order = names[:]
        rng.shuffle(order)
        assign, filled = {}, Counter()
        bounds, acc = {}, 0.0
        for s in split_names:
            acc += ratios[s]
            bounds[s] = acc * total_images
        cursor = 0
        for g in order:
            s = next(s for s in split_names if cursor < bounds[s] - 1e-9 or s == split_names[-1])
            assign[g] = s
            filled[s] += g_images[g]
            cursor += g_images[g]
        per_split = {s: Counter() for s in split_names}
        for g, s in assign.items():
            per_split[s].update(g_counts[g])
        score = sum(abs(filled[s] / total_images - ratios[s]) for s in split_names)
        for cls, tot in class_totals.items():
            score += sum(abs(per_split[s][cls] / tot - ratios[s]) for s in split_names) / len(class_totals)
        if score < best_score:
            best, best_score = assign, score
    return best


# ---------------------------------------------------------------- geometry

def polygon_area(pts) -> float:
    n = len(pts)
    return abs(sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))) / 2


def to_points(flat) -> list[tuple[float, float]]:
    return [(float(flat[i]), float(flat[i + 1])) for i in range(0, len(flat) - 1, 2)]


_merge_fn = None
_merge_checked = False


def merge_segments(segments: list[list[float]]) -> tuple[list[tuple[float, float]], str]:
    """One polygon per instance (YOLO format). Multi-part masks are joined with Ultralytics'
    own merge when available, otherwise the largest part is kept."""
    global _merge_fn, _merge_checked
    valid = [s for s in segments if len(s) >= 6 and polygon_area(to_points(s)) > 0]
    if not valid:
        return [], "none"
    if len(valid) == 1:
        return to_points(valid[0]), "single"
    if not _merge_checked:
        _merge_checked = True
        try:
            from ultralytics.data.converter import merge_multi_segment
            _merge_fn = merge_multi_segment
        except Exception:
            _merge_fn = None
    if _merge_fn is not None:
        import numpy as np
        merged = np.concatenate(_merge_fn(valid), axis=0)
        return [(float(x), float(y)) for x, y in merged], "merged"
    largest = max(valid, key=lambda s: polygon_area(to_points(s)))
    return to_points(largest), "largest_part"


def yolo_seg_row(ann: dict, w: int, h: int, issues: Counter) -> str:
    seg = ann.get("segmentation")
    pts, how = merge_segments(seg) if isinstance(seg, list) else ([], "rle")
    issues[f"polygon_{how}"] += 1
    if not pts:
        x, y, bw, bh = ann["bbox"]
        pts = [(x, y), (x + bw, y), (x + bw, y + bh), (x, y + bh)]
    coords = []
    for px, py in pts:
        coords.append(min(max(px / w, 0.0), 1.0))
        coords.append(min(max(py / h, 0.0), 1.0))
    return f"{ann['class_id']} " + " ".join(f"{v:.6f}" for v in coords)


def relative_size(ann: dict, w: int, h: int) -> str:
    frac = ann["bbox"][2] * ann["bbox"][3] / (w * h)
    return "tiny" if frac < 0.001 else "small" if frac < 0.01 else "medium" if frac < 0.1 else "large"


# ---------------------------------------------------------------- image processing

def process_image(rec: ImageRecord, images_dir: Path, out_yolo: Path, out_cls: Path | None,
                  classes: list[dict], pre: dict, issues: Counter, crop_counts: Counter) -> str | None:
    from PIL import Image, ImageOps

    src = images_dir / rec.file_name
    if not src.exists():
        issues["missing_image"] += 1
        return None
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        issues["unreadable_image"] += 1
        return None

    W, H = im.size
    sx, sy = W / rec.width, H / rec.height
    if abs(sx - sy) > 0.02 * max(sx, sy):
        swapped = abs(W / rec.height - H / rec.width) <= 0.02 * max(W / rec.height, H / rec.width)
        issues["orientation_mismatch" if swapped else "size_mismatch"] += 1
        return None

    img_rel = Path("images") / rec.source / f"{rec.stem}.jpg"
    lbl_rel = Path("labels") / rec.source / f"{rec.stem}.txt"
    (out_yolo / img_rel).parent.mkdir(parents=True, exist_ok=True)
    (out_yolo / lbl_rel).parent.mkdir(parents=True, exist_ok=True)

    if out_cls is not None:
        keys = {c["id"]: c["key"] for c in classes}
        pad, min_side, max_side = pre["crop_padding"], pre["crop_min_side"], pre["crop_max_side"]
        for ann in rec.anns:
            x, y, bw, bh = ann["bbox"]
            if min(bw, bh) < min_side:
                issues["crop_too_small"] += 1
                continue
            x0 = max(0, (x - pad * bw) * sx)
            y0 = max(0, (y - pad * bh) * sy)
            x1 = min(W, (x + bw * (1 + pad)) * sx)
            y1 = min(H, (y + bh * (1 + pad)) * sy)
            crop = im.crop((int(x0), int(y0), int(round(x1)), int(round(y1))))
            crop.thumbnail((max_side, max_side))
            d = out_cls / split_label(rec) / keys[ann["class_id"]]
            d.mkdir(parents=True, exist_ok=True)
            crop.save(d / f"{rec.stem}_{ann['id']}.jpg", quality=pre["jpeg_quality"])
            crop_counts[(ann["class_id"], split_label(rec))] += 1

    im.thumbnail((pre["max_image_side"], pre["max_image_side"]))
    im.save(out_yolo / img_rel, quality=pre["jpeg_quality"])
    rows = [yolo_seg_row(a, rec.width, rec.height, issues) for a in rec.anns]
    (out_yolo / lbl_rel).write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    if not rows:
        issues["background_images"] += 1
    return "./" + img_rel.as_posix()


# ---------------------------------------------------------------- outputs

def write_data_yaml(out_yolo: Path, name: str, train: str, val: str, test: str, classes: list[dict]) -> None:
    data = {
        "path": str(out_yolo.resolve()).replace("\\", "/"),
        "train": train,
        "val": val,
        "test": test,
        "names": {c["id"]: c["key"] for c in classes},
    }
    with open(out_yolo / name, "w", encoding="utf-8") as f:
        f.write("# Generated by scripts/prepare_data.py. Regenerate instead of editing.\n")
        yaml.safe_dump(data, f, sort_keys=False)


def write_manifest(path: Path, records: list[ImageRecord], classes: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = {c["id"]: c["key"] for c in classes}
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "image_id", "original_file", "stem", "group", "split", "n_objects", "classes"])
        for r in records:
            cc = r.class_counts()
            w.writerow([r.source, r.image_id, r.file_name, r.stem, r.group, r.split, len(r.anns),
                        ";".join(f"{keys[k]}:{v}" for k, v in sorted(cc.items()))])


def split_label(r: ImageRecord) -> str:
    return f"{r.split}_cambodia" if r.source == "cambodia" and r.split == "test" else r.split


def write_statistics(records: list[ImageRecord], classes: list[dict], crop_counts: Counter,
                     metrics_dir: Path, plots_dir: Path) -> list[str]:
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    split_cols = ["train", "val", "test"] + (["test_cambodia"] if any(r.source == "cambodia" for r in records) else [])
    inst = Counter()
    imgs = Counter()
    sizes = Counter()
    for r in records:
        s = split_label(r)
        for cls, n in r.class_counts().items():
            inst[(cls, s)] += n
            imgs[(cls, s)] += 1
        for a in r.anns:
            sizes[(a["class_id"], relative_size(a, r.width, r.height))] += 1

    rows = []
    for c in classes:
        row = {"class_id": c["id"], "key": c["key"], "name": c["name"]}
        row["instances_total"] = sum(inst[(c["id"], s)] for s in split_cols)
        for s in split_cols:
            row[f"instances_{s}"] = inst[(c["id"], s)]
        for s in split_cols:
            row[f"images_{s}"] = imgs[(c["id"], s)]
        for s in SPLITS:
            row[f"crops_{s}"] = crop_counts[(c["id"], s)]
        for b in ("tiny", "small", "medium", "large"):
            row[f"size_{b}"] = sizes[(c["id"], b)]
        rows.append(row)
    with open(metrics_dir / "dataset_statistics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.8 / len(split_cols)
    for i, s in enumerate(split_cols):
        xs = [c["id"] + (i - (len(split_cols) - 1) / 2) * width for c in classes]
        ax.bar(xs, [inst[(c["id"], s)] for c in classes], width, label=s)
    ax.set_xticks([c["id"] for c in classes])
    ax.set_xticklabels([c["name"] for c in classes], rotation=25, ha="right")
    ax.set_ylabel("Object instances")
    ax.set_title("Samram AI — object instances per class and split")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(plots_dir / "class_distribution.png", dpi=150)
    plt.close(fig)
    return split_cols


def write_mapping_table(coco: dict, cat_map: dict[int, int], classes: list[dict], metrics_dir: Path) -> None:
    counts = Counter(a["category_id"] for a in coco["annotations"])
    keys = {c["id"]: c["key"] for c in classes}
    with open(metrics_dir / "taco_category_mapping.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["taco_id", "taco_supercategory", "taco_name", "instances", "target_id", "target_key"])
        for c in coco["categories"]:
            t = cat_map[c["id"]]
            w.writerow([c["id"], c["supercategory"], c["name"], counts[c["id"]], t, keys[t]])


# ---------------------------------------------------------------- commands

def cmd_taco(args: argparse.Namespace) -> int:
    cfg = load_yaml("training.yaml")
    pre = cfg["preprocessing"]
    seed = args.seed if args.seed is not None else cfg["seed"]
    trials = args.trials or cfg["splits"]["split_search_trials"]
    classes = load_classes()
    issues = Counter()

    taco = json.loads(Path(args.taco_ann).read_text(encoding="utf-8"))
    taco_map = taco_category_map(taco, classes)
    taco_recs, iss = build_records(taco, "taco", taco_map)
    issues.update({f"taco_{k}": v for k, v in iss.items()})
    if args.limit:
        taco_recs = taco_recs[: args.limit]
    ratios = {s: cfg["splits"][s] for s in SPLITS}
    assign = search_split(taco_recs, ratios, seed, trials)
    for r in taco_recs:
        r.split = assign[r.group]

    local_recs: list[ImageRecord] = []
    if args.local_ann:
        local = json.loads(Path(args.local_ann).read_text(encoding="utf-8"))
        local_recs, iss = build_records(local, "cambodia", local_category_map(local, classes))
        issues.update({f"cambodia_{k}": v for k, v in iss.items()})
        assign = search_split(local_recs, cfg["splits"]["local"], seed, trials)
        for r in local_recs:
            r.split = assign[r.group]
        if len({r.group for r in local_recs}) < 3:
            print("WARNING: fewer than 3 Cambodian groups; check the <site>_<n>.jpg naming convention")

    records = taco_recs + local_recs
    splits_dir = Path(args.splits_dir)
    write_manifest(splits_dir / "taco_split.csv", taco_recs, classes)
    if local_recs:
        write_manifest(splits_dir / "cambodia_split.csv", local_recs, classes)

    crop_counts = Counter()
    lists: dict[str, list[str]] = defaultdict(list)
    if not args.no_images:
        out_yolo, out_cls = Path(args.out_yolo), Path(args.out_cls)
        if args.clean:
            for d in (out_yolo, out_cls):
                if d.exists():
                    shutil.rmtree(d)
        out_yolo.mkdir(parents=True, exist_ok=True)
        try:
            from tqdm import tqdm
        except ImportError:
            def tqdm(x, **_):
                return x
        for r in tqdm(records, desc="images"):
            images_dir = Path(args.taco_images if r.source == "taco" else args.local_images)
            cls_dir = out_cls if r.source == "taco" or args.local_crops else None
            rel = process_image(r, images_dir, out_yolo, cls_dir, classes, pre, issues, crop_counts)
            if rel is None:
                r.split = "excluded"
                continue
            lists[f"{r.split}_{r.source}"].append(rel)

        def write_list(name: str, items: list[str]) -> str:
            (out_yolo / name).write_text("\n".join(sorted(items)) + "\n", encoding="utf-8")
            return name

        val = lists["val_taco"] + lists["val_cambodia"]
        write_list("train_taco.txt", lists["train_taco"])
        write_list("val.txt", val)
        write_list("test.txt", lists["test_taco"])
        write_data_yaml(out_yolo, "data_taco.yaml", "train_taco.txt", "val.txt", "test.txt", classes)
        if local_recs:
            write_list("train_taco_cambodia.txt", lists["train_taco"] + lists["train_cambodia"])
            write_list("test_cambodia.txt", lists["test_cambodia"])
            write_data_yaml(out_yolo, "data_taco_cambodia.yaml", "train_taco_cambodia.txt", "val.txt", "test.txt", classes)
            write_data_yaml(out_yolo, "data_test_cambodia.yaml", "train_taco.txt", "val.txt", "test_cambodia.txt", classes)
        # Re-write manifests so excluded images are visible.
        write_manifest(splits_dir / "taco_split.csv", taco_recs, classes)
        if local_recs:
            write_manifest(splits_dir / "cambodia_split.csv", local_recs, classes)

    kept = [r for r in records if r.split != "excluded"]
    metrics_dir, plots_dir = Path(args.metrics_dir), Path(args.plots_dir)
    split_cols = write_statistics(kept, classes, crop_counts, metrics_dir, plots_dir)
    write_mapping_table(taco, taco_map, classes, metrics_dir)

    summary = {
        "seed": seed,
        "split_search_trials": trials,
        "images_only_annotations": bool(args.no_images),
        "images": {s: sum(1 for r in kept if split_label(r) == s) for s in split_cols},
        "objects": {s: sum(len(r.anns) for r in kept if split_label(r) == s) for s in split_cols},
        "excluded_images": sum(1 for r in records if r.split == "excluded"),
        "issues": dict(sorted(issues.items())),
    }
    (metrics_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def cmd_trashnet(args: argparse.Namespace) -> int:
    cfg = load_yaml("training.yaml")
    seed = args.seed if args.seed is not None else cfg["seed"]
    src, out = Path(args.src), Path(args.out)
    class_dirs = sorted(d for d in src.iterdir() if d.is_dir() and not d.name.startswith((".", "_")))
    if not class_dirs:
        raise SystemExit(f"No class folders found in {src}")
    if args.clean and out.exists():
        shutil.rmtree(out)
    rng = random.Random(seed)
    rows, stats = [], []
    for d in class_dirs:
        files = sorted(f for f in d.iterdir() if f.suffix.lower() in IMAGE_EXTS and not f.name.startswith("."))
        rng.shuffle(files)
        n = len(files)
        n_train, n_val = round(n * cfg["splits"]["train"]), round(n * cfg["splits"]["val"])
        parts = {"train": files[:n_train], "val": files[n_train:n_train + n_val], "test": files[n_train + n_val:]}
        for split, fs in parts.items():
            (out / split / d.name).mkdir(parents=True, exist_ok=True)
            for f in fs:
                shutil.copy2(f, out / split / d.name / f.name)
                rows.append([d.name, f.name, split])
        stats.append({"class": d.name, "total": n, **{s: len(v) for s, v in parts.items()}})

    Path(args.splits_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.splits_dir) / "trashnet_split.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "file", "split"])
        w.writerows(rows)
    Path(args.metrics_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.metrics_dir) / "trashnet_statistics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)
    for s in stats:
        print(s)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    common_args = argparse.ArgumentParser(add_help=False)
    common_args.add_argument("--seed", type=int)
    common_args.add_argument("--splits-dir", default=str(REPO_ROOT / "data" / "splits"))
    common_args.add_argument("--metrics-dir", default=str(REPO_ROOT / "experiments" / "metrics"))
    common_args.add_argument("--clean", action="store_true", help="delete previous outputs first")

    t = sub.add_parser("taco", parents=[common_args])
    t.add_argument("--taco-ann", required=True)
    t.add_argument("--taco-images", help="folder containing batch_*/ (required unless --no-images)")
    t.add_argument("--local-ann", help="Cambodian COCO export (optional)")
    t.add_argument("--local-images")
    t.add_argument("--local-crops", action="store_true", help="also make classification crops from Cambodian train/val/test")
    t.add_argument("--out-yolo", default=str(REPO_ROOT / "data" / "merged_yolo"))
    t.add_argument("--out-cls", default=str(REPO_ROOT / "data" / "classification" / "taco8"))
    t.add_argument("--plots-dir", default=str(REPO_ROOT / "experiments" / "plots"))
    t.add_argument("--trials", type=int)
    t.add_argument("--limit", type=int, help="debug only: use the first N TACO images")
    t.add_argument("--no-images", action="store_true", help="splits and statistics from annotations only")

    tn = sub.add_parser("trashnet", parents=[common_args])
    tn.add_argument("--src", required=True, help="folder with one sub-folder per TrashNet class")
    tn.add_argument("--out", default=str(REPO_ROOT / "data" / "classification" / "trashnet6"))

    args = p.parse_args()
    if args.cmd == "taco":
        if not args.no_images and not args.taco_images:
            p.error("--taco-images is required unless --no-images is set")
        if args.local_ann and not args.local_images and not args.no_images:
            p.error("--local-images is required with --local-ann")
        return cmd_taco(args)
    return cmd_trashnet(args)


if __name__ == "__main__":
    raise SystemExit(main())
