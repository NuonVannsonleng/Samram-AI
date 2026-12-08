"""Level 1 — litter image classification: custom CNN (from scratch) vs transfer learning.

  python scripts/classification.py --exp C1 --data-root data/classification --out <runs dir> [--smoke]

Experiments (configs/training.yaml > classification.experiments):
  C1 custom_cnn, C2 mobilenet_v2, C3 efficientnet_b0 on taco8; C1-TN / C2-TN on trashnet6.
Runs resume automatically from <run>/last.pth after a Colab disconnect.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO_ROOT, load_classes, load_yaml, make_experiment_id, set_seed  # noqa: E402

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PAD_FILL = (124, 116, 104)  # ImageNet mean colour, so padding normalises to ~0
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


# ============================================================ data

def class_list(data_root: Path, data_name: str) -> list[str]:
    if data_name == "taco8":
        return [c["key"] for c in load_classes()]
    return sorted(d.name for d in (data_root / data_name / "train").iterdir() if d.is_dir())


class CropDataset(Dataset):
    """<root>/<split>/<class_key>/*.jpg with a fixed class order (not alphabetical)."""

    def __init__(self, root: Path, split: str, classes: list[str], transform=None):
        self.transform = transform
        self.samples = [
            (p, i)
            for i, key in enumerate(classes)
            for p in sorted((root / split / key).glob("*"))
            if p.suffix.lower() in IMAGE_EXTS
        ]
        if not self.samples:
            raise FileNotFoundError(f"No images in {root / split}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        with Image.open(path) as im:
            img = im.convert("RGB")
        return (self.transform(img) if self.transform else img), label

    def targets(self) -> list[int]:
        return [lbl for _, lbl in self.samples]


class PadToSquare:
    """Pad instead of crop/stretch: long thin objects (straws, cigarette butts) keep their shape."""

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        s = max(w, h)
        canvas = Image.new("RGB", (s, s), PAD_FILL)
        canvas.paste(img, ((s - w) // 2, (s - h) // 2))
        return canvas


def build_transforms(img_size: int, aug: dict, train: bool):
    t = [PadToSquare(), transforms.Resize((img_size, img_size))]
    if train:
        t += [
            transforms.RandomHorizontalFlip(aug["horizontal_flip"]),
            transforms.RandomRotation(aug["rotation_degrees"], fill=PAD_FILL),
            transforms.ColorJitter(**aug["color_jitter"]),
        ]
    t += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(t)


# ============================================================ models

def conv_bn_relu(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class CustomCNN(nn.Module):
    """4 blocks of (conv-BN-ReLU) x2 + max-pool. 224 -> 112 -> 56 -> 28 -> 14, then global average pooling."""

    def __init__(self, num_classes: int, dropout: float = 0.5, channels=(32, 64, 128, 256)):
        super().__init__()
        blocks, c_in = [], 3
        for c in channels:
            blocks.append(nn.Sequential(conv_bn_relu(c_in, c), conv_bn_relu(c, c), nn.MaxPool2d(2)))
            c_in = c
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c_in, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(arch: str, num_classes: int, acfg: dict) -> nn.Module:
    pretrained = acfg.get("pretrained") == "imagenet"
    if arch == "custom_cnn":
        return CustomCNN(num_classes, acfg.get("dropout", 0.5))
    if arch == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Sequential(nn.Dropout(acfg.get("dropout", 0.2)), nn.Linear(m.last_channel, num_classes))
        return m
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        in_f = m.classifier[1].in_features
        m.classifier = nn.Sequential(nn.Dropout(acfg.get("dropout", 0.2)), nn.Linear(in_f, num_classes))
        return m
    raise ValueError(f"Unknown architecture {arch!r}")


def set_trainable(model: nn.Module, arch: str, stage: str, acfg: dict) -> None:
    if arch == "custom_cnn":
        for p in model.parameters():
            p.requires_grad = True
        return
    for p in model.features.parameters():
        p.requires_grad = False
    if stage == "finetune":
        for block in list(model.features)[-acfg["unfreeze_blocks"]:]:
            for p in block.parameters():
                p.requires_grad = True
    for p in model.classifier.parameters():
        p.requires_grad = True


def freeze_frozen_batchnorm(model: nn.Module) -> None:
    """Frozen layers must also keep their BatchNorm running statistics fixed."""
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def describe_model(model: nn.Module, img_size: int = 224) -> list[dict]:
    """Output shape and parameter count of each top-level layer, for the report."""
    rows, hooks = [], []
    named = []
    for name, child in model.named_children():
        if isinstance(child, nn.Sequential) and len(child) > 1:
            named += [(f"{name}.{i}", c) for i, c in enumerate(child)]
        else:
            named.append((name, child))
    for name, layer in named:
        def hook(mod, inp, out, name=name):
            rows.append({
                "layer": name,
                "type": type(mod).__name__,
                "output_shape": tuple(out.shape[1:]),
                "params": sum(p.numel() for p in mod.parameters()),
            })
        hooks.append(layer.register_forward_hook(hook))
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, img_size, img_size, device=next(model.parameters()).device))
    model.train(was_training)
    for h in hooks:
        h.remove()
    return rows


def schedule(arch: str, acfg: dict, smoke: bool) -> list[tuple[str, float]]:
    if arch == "custom_cnn":
        return [("full", acfg["lr"])] * (1 if smoke else acfg["epochs"])
    head = 1 if smoke else acfg["head_epochs"]
    ft = 1 if smoke else acfg["finetune_epochs"]
    return [("head", acfg["head_lr"])] * head + [("finetune", acfg["finetune_lr"])] * ft


# ============================================================ train / evaluate

def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, use_amp=False):
    train = optimizer is not None
    model.train(train)
    if train:
        freeze_frozen_batchnorm(model)
    total_loss, correct, n = 0.0, 0, 0
    y_true, y_pred, probs = [], [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        p = logits.float().softmax(1)
        total_loss += loss.item() * len(y)
        correct += (p.argmax(1) == y).sum().item()
        n += len(y)
        if not train:
            y_true += y.tolist()
            y_pred += p.argmax(1).tolist()
            probs += p.max(1).values.tolist()
    return {"loss": total_loss / n, "acc": correct / n, "y_true": y_true, "y_pred": y_pred, "conf": probs}


def classification_metrics(y_true, y_pred, classes: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    labels = list(range(len(classes)))
    # Macro averages cover classes that occur in this split; a class with no examples has no defined recall.
    present = sorted(set(y_true))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=present, average="macro", zero_division=0)
    pc_p, pc_r, pc_f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": p,
        "macro_recall": r,
        "macro_f1": f,
        "per_class": [
            {"class": c, "precision": pc_p[i], "recall": pc_r[i], "f1": pc_f[i], "support": int(support[i])}
            for i, c in enumerate(classes)
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def measure_inference_ms(model: nn.Module, img_size: int, device: torch.device, runs: int = 50) -> float:
    model = model.to(device).eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        for _ in range(10):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000


def find_run_dir(out: Path, exp_id: str, arch: str, data: str, img_size: int) -> Path:
    """Reuse an unfinished run (any date) so a disconnected Colab session resumes;
    otherwise the most recent finished run, otherwise a new run named with today's date."""
    runs = sorted(out.glob(f"{exp_id}_{arch}_{data}_{img_size}_*"))
    for d in runs:
        if (d / "last.pth").exists() and not (d / "result.json").exists():
            return d
    finished = [d for d in runs if (d / "result.json").exists()]
    return finished[-1] if finished else out / make_experiment_id(exp_id, arch, data, img_size)


def run_experiment(exp_id: str, data_root: str | Path, out: str | Path, smoke: bool = False,
                   resume: bool = True, workers: int | None = None, metrics_dir: str | Path | None = None,
                   plots_dir: str | Path | None = None) -> dict:
    cfg = load_yaml("training.yaml")
    ccfg = cfg["classification"]
    exp = ccfg["experiments"][exp_id]
    arch, data_name = exp["arch"], exp["data"]
    acfg = ccfg["architectures"][arch]
    img_size = ccfg["img_size"]
    seed = set_seed(cfg["seed"])
    data_root, out = Path(data_root), Path(out)
    metrics_dir = Path(metrics_dir or REPO_ROOT / "experiments" / "metrics")
    plots_dir = Path(plots_dir or REPO_ROOT / "experiments" / "plots")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = ccfg["amp"] and device.type == "cuda"
    workers = ccfg["num_workers"] if workers is None else workers

    classes = class_list(data_root, data_name)
    root = data_root / data_name
    aug = ccfg["augmentation_train_only"]
    train_ds = CropDataset(root, "train", classes, build_transforms(img_size, aug, train=True))
    val_ds = CropDataset(root, "val", classes, build_transforms(img_size, aug, train=False))
    test_ds = CropDataset(root, "test", classes, build_transforms(img_size, aug, train=False))
    train_counts = Counter(train_ds.targets())
    if smoke:
        rng = random.Random(seed)
        idx = rng.sample(range(len(train_ds)), max(len(classes) * 4, len(train_ds) // 10))
        train_ds = Subset(train_ds, sorted(idx))

    g = torch.Generator().manual_seed(seed)
    kw = {"batch_size": ccfg["batch_size"], "num_workers": workers, "pin_memory": device.type == "cuda"}
    train_dl = DataLoader(train_ds, shuffle=True, generator=g, drop_last=False, **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)
    test_dl = DataLoader(test_ds, shuffle=False, **kw)

    weight = None
    if ccfg["class_weighted_loss"]:
        total = sum(train_counts.values())
        w = [total / (len(classes) * train_counts[i]) if train_counts[i] else 0.0 for i in range(len(classes))]
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)

    model = build_model(arch, len(classes), acfg).to(device)
    plan = schedule(arch, acfg, smoke)
    if smoke:
        run_dir = out / ("SMOKE_" + make_experiment_id(exp_id, arch, data_name, img_size))
        shutil.rmtree(run_dir, ignore_errors=True)
        resume = False
    else:
        run_dir = find_run_dir(out, exp_id, arch, data_name, img_size)
        if (run_dir / "result.json").exists():
            if resume:
                print(f"{run_dir.name} already finished; re-exporting its saved result (use resume=False to retrain)")
                return export_finished_run(run_dir, metrics_dir, plots_dir)
            shutil.rmtree(run_dir)
    run_name = run_dir.name
    run_dir.mkdir(parents=True, exist_ok=True)

    state = {"epoch": 0, "history": [], "best_score": -1.0, "best_epoch": -1, "stale": 0, "stage": None,
             "train_seconds": 0.0}
    optimizer, scaler = None, torch.amp.GradScaler(device.type, enabled=use_amp)
    last_ckpt = run_dir / "last.pth"
    if resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        state = ck["state"]
        set_trainable(model, arch, state["stage"], acfg)
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                     lr=plan[state["epoch"] - 1][1], weight_decay=acfg["weight_decay"])
        optimizer.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        print(f"Resumed {run_name} after epoch {state['epoch']}")

    meta = {"exp_id": exp_id, "arch": arch, "data": data_name, "classes": classes, "img_size": img_size,
            "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "seed": seed}
    patience = ccfg["early_stopping_patience"]
    print(f"{run_name}: {len(train_ds)} train / {len(val_ds)} val / {len(test_ds)} test images, device {device}")

    e = state["epoch"]
    while e < len(plan):
        stage, lr = plan[e]
        if stage != state["stage"] or optimizer is None:
            set_trainable(model, arch, stage, acfg)
            optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr,
                                         weight_decay=acfg["weight_decay"])
            state["stage"], state["stale"] = stage, 0
        t0 = time.time()
        tr = run_epoch(model, train_dl, criterion, device, optimizer, scaler, use_amp)
        va = run_epoch(model, val_dl, criterion, device, use_amp=use_amp)
        state["train_seconds"] += time.time() - t0
        f1 = classification_metrics(va["y_true"], va["y_pred"], classes)["macro_f1"]
        e += 1
        state["epoch"] = e
        state["history"].append({"epoch": e, "stage": stage, "lr": lr, "train_loss": tr["loss"],
                                 "train_acc": tr["acc"], "val_loss": va["loss"], "val_acc": va["acc"],
                                 "val_macro_f1": f1, "seconds": round(time.time() - t0, 1)})
        h = state["history"][-1]
        print(f"  epoch {e:>3} [{stage}] train loss {h['train_loss']:.3f} acc {h['train_acc']:.3f} | "
              f"val loss {h['val_loss']:.3f} acc {h['val_acc']:.3f} F1 {f1:.3f} | {h['seconds']}s", flush=True)
        if f1 > state["best_score"]:
            state["best_score"], state["best_epoch"], state["stale"] = f1, e, 0
            torch.save({"model": model.state_dict(), "meta": meta}, run_dir / "best.pth")
        else:
            state["stale"] += 1
        finished = False
        if state["stale"] >= patience:
            # Early stopping ends the current stage; a transfer model still gets its fine-tuning stage.
            nxt = next((i for i in range(e, len(plan)) if plan[i][0] != stage), None)
            print(f"  early stop of stage '{stage}' (no val F1 gain for {patience} epochs)")
            model.load_state_dict(torch.load(run_dir / "best.pth", map_location=device)["model"])
            if nxt is None:
                finished = True
                state["epoch"] = len(plan)
            else:
                e = state["epoch"] = nxt
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(), "state": state}, last_ckpt)
        write_history(state["history"], run_dir / "history.csv")
        if finished:
            break

    # ---- final evaluation of the best checkpoint
    model.load_state_dict(torch.load(run_dir / "best.pth", map_location=device)["model"])
    val_m = classification_metrics(**_yt(run_epoch(model, val_dl, criterion, device, use_amp=use_amp)), classes=classes)
    te = run_epoch(model, test_dl, criterion, device, use_amp=use_amp)
    test_m = classification_metrics(te["y_true"], te["y_pred"], classes)
    total_params, _ = count_params(model)
    weights_path = run_dir / "weights.pth"
    torch.save({"model": model.state_dict(), "meta": meta}, weights_path)
    infer_dev = measure_inference_ms(model, img_size, device)
    infer_cpu = infer_dev if device.type == "cpu" else measure_inference_ms(copy.deepcopy(model).cpu(), img_size, torch.device("cpu"), runs=20)

    result = {
        "run": run_name, "exp_id": exp_id, "arch": arch, "data": data_name,
        "pretrained": acfg.get("pretrained") or "none", "num_classes": len(classes), "smoke": smoke,
        "train_images": len(train_ds), "val_images": len(val_ds), "test_images": len(test_ds),
        "epochs_run": len(state["history"]), "best_epoch": state["best_epoch"],
        "train_minutes": round(state["train_seconds"] / 60, 2), "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "",
        "params_millions": round(total_params / 1e6, 3),
        "model_size_mb": round(weights_path.stat().st_size / 1024**2, 2),
        "infer_ms_device": round(infer_dev, 2), "infer_ms_cpu": round(infer_cpu, 2),
        "val_macro_f1": round(val_m["macro_f1"], 4),
        "test_accuracy": round(test_m["accuracy"], 4),
        "test_macro_precision": round(test_m["macro_precision"], 4),
        "test_macro_recall": round(test_m["macro_recall"], 4),
        "test_macro_f1": round(test_m["macro_f1"], 4),
        "torch": torch.__version__,
    }
    (run_dir / "result.json").write_text(json.dumps({**result, "test": test_m, "val": val_m}, indent=2), encoding="utf-8")
    write_predictions(test_ds, te, classes, run_dir / "test_predictions.csv")

    curves = plots_dir / "classification_curves" / f"{run_name}.png"
    cm_png = plots_dir / "confusion_matrices" / f"{run_name}.png"
    examples = plots_dir / "classification_examples" / f"{run_name}.png"
    plot_curves(state["history"], curves, run_name)
    plot_confusion(test_m["confusion_matrix"], classes, cm_png, f"{run_name} — test")
    plot_examples(test_ds, te, classes, examples, run_name)
    for p in (curves, cm_png, examples):
        copy_file(p, run_dir / p.name.replace(".png", f"_{p.parent.name}.png"))
    if not smoke:
        copy_file(run_dir / "test_predictions.csv", metrics_dir / "classification_predictions" / f"{run_name}.csv")
        upsert_csv(metrics_dir / "classification_results.csv", result, key="run")
        for row in test_m["per_class"]:
            upsert_csv(metrics_dir / "classification_per_class.csv",
                       {"run": run_name, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}},
                       key=("run", "class"))
    print(json.dumps(result, indent=2))
    return result


PLOT_GROUPS = ("classification_curves", "confusion_matrices", "classification_examples")


def export_finished_run(run_dir: Path, metrics_dir: Path, plots_dir: Path) -> dict:
    """Write a finished run's saved result back into experiments/ (tables, plots, predictions).

    Colab resets the repository folder on every restart, so without this a run finished in an earlier
    session would be missing from the exported results.
    """
    saved = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    result = {k: v for k, v in saved.items() if k not in ("test", "val")}
    hist = run_dir / "history.csv"
    if hist.exists():  # true epoch count (older runs logged the planned count after early stopping)
        with open(hist, encoding="utf-8") as f:
            result["epochs_run"] = sum(1 for _ in csv.DictReader(f))
    upsert_csv(metrics_dir / "classification_results.csv", result, key="run")
    for row in saved.get("test", {}).get("per_class", []):
        upsert_csv(metrics_dir / "classification_per_class.csv",
                   {"run": result["run"], **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}},
                   key=("run", "class"))
    for group in PLOT_GROUPS:
        src = run_dir / f"{result['run']}_{group}.png"
        if src.exists():
            copy_file(src, plots_dir / group / f"{result['run']}.png")
    if (run_dir / "test_predictions.csv").exists():
        copy_file(run_dir / "test_predictions.csv", metrics_dir / "classification_predictions" / f"{result['run']}.csv")
    print(json.dumps(result, indent=2))
    return result


def _yt(r: dict) -> dict:
    return {"y_true": r["y_true"], "y_pred": r["y_pred"]}


# ============================================================ outputs

def write_history(history: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)


def write_predictions(ds: CropDataset, res: dict, classes: list[str], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "true", "pred", "confidence", "correct"])
        for (p, _), t, pr, c in zip(ds.samples, res["y_true"], res["y_pred"], res["conf"]):
            w.writerow([p.name, classes[t], classes[pr], round(c, 4), int(t == pr)])


def upsert_csv(path: Path, row: dict, key) -> None:
    keys = (key,) if isinstance(key, str) else tuple(key)
    rows = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if tuple(r[k] for k in keys) != tuple(str(row[k]) for k in keys)]
    rows.append({k: str(v) for k, v in row.items()})
    fields = list(dict.fromkeys(k for r in rows for k in r))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def copy_file(src: Path, dst: Path) -> None:
    if src.exists() and src.resolve() != dst.resolve():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src.read_bytes())


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_curves(history: list[dict], path: Path, title: str) -> None:
    plt = _plt()
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (a, b, label) in zip(axes, [("train_loss", "val_loss", "Loss"), ("train_acc", "val_acc", "Accuracy"),
                                         (None, "val_macro_f1", "Val macro-F1")]):
        if a:
            ax.plot(ep, [h[a] for h in history], "o-", label="train")
        ax.plot(ep, [h[b] for h in history], "o-", label="val")
        for i in range(1, len(history)):
            if history[i]["stage"] != history[i - 1]["stage"]:
                ax.axvline(history[i]["epoch"] - 0.5, color="grey", ls="--", lw=1)
        ax.set_xlabel("epoch")
        ax.set_title(label)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(cm: list[list[int]], classes: list[str], path: Path, title: str) -> None:
    plt = _plt()
    cm = np.array(cm)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.1 * len(classes) + 3, 1.0 * len(classes) + 2))
    ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_examples(ds: CropDataset, res: dict, classes: list[str], path: Path, title: str, n: int = 8) -> None:
    plt = _plt()
    idx = list(range(len(res["y_true"])))
    rng = random.Random(0)
    right = [i for i in idx if res["y_true"][i] == res["y_pred"][i]]
    wrong = [i for i in idx if res["y_true"][i] != res["y_pred"][i]]
    rows = [rng.sample(right, min(n, len(right))), rng.sample(wrong, min(n, len(wrong)))]
    if not any(rows):
        return
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 5.2))
    for ax in axes.flat:
        ax.axis("off")
    for r, picks in enumerate(rows):
        for c, i in enumerate(picks):
            ax = axes[r, c]
            with Image.open(ds.samples[i][0]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(f"T: {classes[res['y_true'][i]]}\nP: {classes[res['y_pred'][i]]} ({res['conf'][i]:.2f})",
                         fontsize=7, color="green" if r == 0 else "red")
    fig.suptitle(f"{title} — top row correct, bottom row wrong")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp", required=True, help="C1, C2, C3, C1-TN, C2-TN")
    p.add_argument("--data-root", required=True, help="folder containing taco8/ and trashnet6/")
    p.add_argument("--out", required=True, help="runs folder (on Google Drive in Colab)")
    p.add_argument("--smoke", action="store_true", help="10%% of train, 1 epoch per stage")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--workers", type=int)
    p.add_argument("--metrics-dir")
    p.add_argument("--plots-dir")
    a = p.parse_args()
    run_experiment(a.exp, a.data_root, a.out, smoke=a.smoke, resume=not a.no_resume, workers=a.workers,
                   metrics_dir=a.metrics_dir, plots_dir=a.plots_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
