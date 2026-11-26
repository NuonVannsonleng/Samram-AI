"""Phase 0 environment check. Run in Colab or locally:  python scripts/check_environment.py

Exits with code 1 if anything required is missing.
"""

from __future__ import annotations

import importlib
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import in_colab, load_classes, load_yaml, make_experiment_id, paths, set_seed  # noqa: E402

PACKAGES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("ultralytics", "ultralytics"),
    ("cv2", "opencv"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("pycocotools", "pycocotools"),
    ("yaml", "pyyaml"),
]

failures: list[str] = []


def section(title: str) -> None:
    print(f"\n== {title} ==")


def check_packages() -> None:
    section("Packages")
    for module, label in PACKAGES:
        try:
            mod = importlib.import_module(module)
            print(f"  OK   {label:<14} {getattr(mod, '__version__', '?')}")
        except Exception as exc:
            print(f"  FAIL {label:<14} {type(exc).__name__}: {exc}")
            failures.append(label)


def check_device() -> None:
    section("Compute device")
    try:
        import torch
    except ImportError:
        print("  torch not installed; skipped")
        return
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU  {props.name}, {props.total_memory / 1024**3:.1f} GB, CUDA {torch.version.cuda}")
        x = torch.randn(1024, 1024, device="cuda")
        _ = (x @ x).sum().item()
        print("  GPU matmul test passed")
    else:
        print("  No GPU. Training will fall back to CPU (much slower).")
        print("  In Colab: Runtime > Change runtime type > T4 GPU.")


def check_configs() -> None:
    section("Configs")
    try:
        classes = load_classes()
        print(f"  classes.yaml: {len(classes)} classes")
        for c in classes:
            print(f"    {c['id']}  {c['key']:<18} {c['color']}  recyclable: {c['recyclability']}")
        if len(classes) != 8:
            raise ValueError("expected 8 classes")
    except Exception as exc:
        print(f"  FAIL classes.yaml: {exc}")
        failures.append("classes.yaml")
    try:
        cfg = load_yaml("training.yaml")
        split = cfg["splits"]
        total = split["train"] + split["val"] + split["test"]
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"split ratios sum to {total}")
        print(f"  training.yaml: seed {cfg['seed']}, splits {split['train']}/{split['val']}/{split['test']}")
        print(f"  detection experiments: {', '.join(cfg['detection'])}")
        print(f"  example id: {make_experiment_id('D1', cfg['detection']['D1']['model'], 'taco', 640)}")
    except Exception as exc:
        print(f"  FAIL training.yaml: {exc}")
        failures.append("training.yaml")


def check_seed() -> None:
    section("Reproducibility")
    try:
        import numpy as np
    except ImportError:
        print("  numpy not installed; skipped")
        return
    set_seed(42)
    a = np.random.rand(3)
    set_seed(42)
    b = np.random.rand(3)
    same = bool((a == b).all())
    print(f"  Same seed gives same numbers: {same}")
    if not same:
        failures.append("seed")


def check_storage() -> None:
    section("Storage")
    print(f"  Running in Colab: {in_colab()}")
    for name, path in paths().items():
        if in_colab() and name != "local_data":
            path.mkdir(parents=True, exist_ok=True)
        print(f"  {name:<12} {path}  exists={path.exists()}")
    if in_colab() and not Path("/content/drive/MyDrive").exists():
        print("  FAIL Google Drive is not mounted")
        failures.append("drive")


def main() -> int:
    print(f"Python {sys.version.split()[0]} on {platform.platform()}")
    check_packages()
    check_device()
    check_configs()
    check_seed()
    check_storage()
    section("Result")
    if failures:
        print(f"  FAILED: {', '.join(failures)}")
        return 1
    print("  All checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
