"""Validate the prepared datasets and draw annotation previews.

  python scripts/validate_dataset.py [--yolo data/merged_yolo] [--cls data/classification/taco8] [--previews 8]

Checks: data yaml class names, image/label correspondence, class IDs, normalised coordinates,
polygon validity, split overlap (by path and by file content), crop-to-split leakage,
image readability. Writes experiments/metrics/dataset_validation.json; exit code 1 on errors.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, load_classes  # noqa: E402

TRAIN_LISTS = ("train_taco.txt", "train_taco_cambodia.txt")
EVAL_LISTS = ("val.txt", "test.txt", "test_cambodia.txt")
MAX_LISTED = 20


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.counts: Counter = Counter()
        self.error_types: Counter = Counter()

    def error(self, kind: str, msg: str) -> None:
        self.error_types[kind] += 1
        if self.error_types[kind] <= MAX_LISTED:
            self.errors.append(f"[{kind}] {msg}")

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)


def read_list(path: Path) -> list[Path]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append((path.parent / line[2:]) if line.startswith("./") else Path(line))
    return out


def label_for(img: Path) -> Path:
    parts = list(img.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def polygon_area(coords: list[float]) -> float:
    pts = list(zip(coords[0::2], coords[1::2]))
    n = len(pts)
    return abs(sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))) / 2


def check_label(lbl: Path, nc: int, rep: Report) -> list[tuple[int, list[float]]]:
    rows = []
    for i, line in enumerate(lbl.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        where = f"{lbl.name}:{i}"
        try:
            cls = int(parts[0])
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            rep.error("parse", where)
            continue
        if not 0 <= cls < nc:
            rep.error("class_id", f"{where} class {cls}")
        if len(vals) == 4:
            rep.counts["box_rows"] += 1
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            rep.counts["polygon_rows"] += 1
            if polygon_area(vals) <= 0:
                rep.error("zero_area_polygon", where)
        else:
            rep.error("coord_count", f"{where} has {len(vals)} values")
        if any(v < 0 or v > 1 for v in vals):
            rep.error("not_normalised", where)
        rows.append((cls, vals))
    return rows


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def draw_preview(img_path: Path, rows, classes, out: Path) -> None:
    from PIL import Image, ImageDraw

    colors = {c["id"]: c["color"] for c in classes}
    names = {c["id"]: c["name"] for c in classes}
    with Image.open(img_path) as im:
        im = im.convert("RGB")
    W, H = im.size
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for cls, vals in rows:
        col = colors.get(cls, "#FFFFFF")
        rgb = tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))
        if len(vals) == 4:
            cx, cy, w, h = vals
            pts = [((cx - w / 2) * W, (cy - h / 2) * H), ((cx + w / 2) * W, (cy + h / 2) * H)]
            d.rectangle(pts, outline=rgb + (255,), width=3)
            xs, ys = [pts[0][0]], [pts[0][1]]
        else:
            pts = [(x * W, y * H) for x, y in zip(vals[0::2], vals[1::2])]
            d.polygon(pts, fill=rgb + (90,), outline=rgb + (255,))
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            d.rectangle([min(xs), min(ys), max(xs), max(ys)], outline=rgb + (255,), width=2)
        d.text((min(xs) + 3, max(0, min(ys) - 12)), names.get(cls, str(cls)), fill=rgb + (255,))
    Image.alpha_composite(im.convert("RGBA"), overlay).convert("RGB").save(out, quality=90)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yolo", default=str(REPO_ROOT / "data" / "merged_yolo"))
    p.add_argument("--cls", default=str(REPO_ROOT / "data" / "classification" / "taco8"))
    p.add_argument("--splits-dir", default=str(REPO_ROOT / "data" / "splits"))
    p.add_argument("--metrics-dir", default=str(REPO_ROOT / "experiments" / "metrics"))
    p.add_argument("--plots-dir", default=str(REPO_ROOT / "experiments" / "plots"))
    p.add_argument("--previews", type=int, default=8)
    p.add_argument("--skip-read", action="store_true", help="skip opening every image (faster)")
    args = p.parse_args()

    rep = Report()
    classes = load_classes()
    nc = len(classes)
    expected_names = {c["id"]: c["key"] for c in classes}
    yolo = Path(args.yolo)

    # 1. data yaml files
    yamls = sorted(yolo.glob("data_*.yaml"))
    if not yamls:
        rep.error("missing_yaml", f"no data_*.yaml in {yolo}")
    for y in yamls:
        data = yaml.safe_load(y.read_text(encoding="utf-8"))
        names = {int(k): v for k, v in data.get("names", {}).items()}
        if names != expected_names:
            rep.error("yaml_names", f"{y.name} names differ from classes.yaml")
        for key in ("train", "val", "test"):
            if not (yolo / data[key]).exists():
                rep.error("yaml_missing_list", f"{y.name}: {key} -> {data[key]}")

    # 2. images and labels per list
    lists = {n: read_list(yolo / n) for n in TRAIN_LISTS + EVAL_LISTS if (yolo / n).exists()}
    labels_by_img: dict[Path, list] = {}
    class_split = Counter()
    for name, imgs in lists.items():
        rep.counts[f"images_{name}"] = len(imgs)
        if len(set(imgs)) != len(imgs):
            rep.error("duplicate_in_list", name)
        for img in imgs:
            if not img.exists():
                rep.error("missing_image", str(img))
                continue
            lbl = label_for(img)
            if not lbl.exists():
                rep.error("missing_label", str(lbl))
                continue
            if img not in labels_by_img:
                rows = check_label(lbl, nc, rep)
                labels_by_img[img] = rows
                if not rows:
                    rep.counts["background_images"] += 1
                if not args.skip_read:
                    try:
                        from PIL import Image
                        with Image.open(img) as im:
                            im.verify()
                    except Exception as exc:
                        rep.error("unreadable_image", f"{img.name}: {exc}")
            for cls, _ in labels_by_img[img]:
                class_split[(name, cls)] += 1

    # orphan label files (labels nobody points to are harmless but suspicious)
    listed_labels = {label_for(i) for i in labels_by_img}
    orphans = [l for l in (yolo / "labels").rglob("*.txt") if l not in listed_labels] if (yolo / "labels").exists() else []
    if orphans:
        rep.warn(f"{len(orphans)} label files not referenced by any split list (e.g. excluded images)")

    # 3. split overlap
    train = set().union(*(set(lists[n]) for n in TRAIN_LISTS if n in lists)) if lists else set()
    groups = {"train": train, **{n.removesuffix(".txt"): set(lists[n]) for n in EVAL_LISTS if n in lists}}
    names = list(groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = groups[a] & groups[b]
            if both:
                rep.error("split_overlap", f"{a} & {b}: {len(both)} images, e.g. {next(iter(both)).name}")
    if "train_taco.txt" in lists and "train_taco_cambodia.txt" in lists:
        if not set(lists["train_taco.txt"]) <= set(lists["train_taco_cambodia.txt"]):
            rep.error("train_subset", "train_taco is not a subset of train_taco_cambodia")

    if not args.skip_read:
        by_hash: dict[str, set[str]] = defaultdict(set)
        for g, imgs in groups.items():
            for img in imgs:
                if img.exists():
                    by_hash[file_md5(img)].add(g)
        dup = [h for h, gs in by_hash.items() if len(gs) > 1]
        if dup:
            rep.error("duplicate_content_across_splits", f"{len(dup)} identical files appear in different splits")

    # 4. classification crops vs detection splits
    cls_dir = Path(args.cls)
    split_of: dict[str, str] = {}
    for manifest in Path(args.splits_dir).glob("*_split.csv"):
        with open(manifest, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if "stem" in row:
                    split = row["split"]
                    if row["source"] == "cambodia" and split == "test":
                        split = "test_cambodia"
                    split_of[row["stem"]] = split
    if cls_dir.exists():
        for crop in cls_dir.rglob("*.jpg"):
            split, key = crop.parent.parent.name, crop.parent.name
            rep.counts[f"crops_{split}"] += 1
            if key not in expected_names.values():
                rep.error("crop_class", str(crop))
            stem = crop.stem.rsplit("_", 1)[0]
            if split_of.get(stem) != split:
                rep.error("crop_leakage", f"{crop.name} is in {split} but its image is in {split_of.get(stem)}")

    # 5. per-class coverage warnings
    for name in lists:
        for c in classes:
            if class_split[(name, c["id"])] == 0 and lists[name]:
                rep.warn(f"{name}: no '{c['key']}' objects")

    # 6. previews from the written labels (this checks the conversion visually)
    if args.previews and "val.txt" in lists:
        out = Path(args.plots_dir) / "annotation_previews"
        out.mkdir(parents=True, exist_ok=True)
        candidates = [i for i in sorted(lists["val.txt"]) if i in labels_by_img and labels_by_img[i]]
        step = max(1, len(candidates) // max(1, args.previews))
        for img in candidates[::step][: args.previews]:
            draw_preview(img, labels_by_img[img], classes, out / f"preview_{img.stem}.jpg")
        rep.counts["previews"] = min(args.previews, len(candidates[::step]))

    result = {
        "ok": not rep.error_types,
        "error_counts": dict(rep.error_types),
        "errors": rep.errors,
        "warnings": rep.warnings,
        "counts": dict(sorted(rep.counts.items())),
    }
    Path(args.metrics_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.metrics_dir) / "dataset_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("\nVALID" if result["ok"] else "\nINVALID — fix the errors above")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
