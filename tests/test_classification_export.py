"""A run finished in an earlier Colab session must still appear in the exported results."""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
classification = pytest.importorskip("classification")


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_finished_run_is_re_exported(tmp_path):
    run = "C1_custom_cnn_taco8_224_20261128"
    run_dir = tmp_path / "runs" / run
    run_dir.mkdir(parents=True)
    saved = {"run": run, "exp_id": "C1", "epochs_run": 40, "best_epoch": 15, "test_macro_f1": 0.2418,
             "test": {"per_class": [{"class": "glass", "precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 32},
                                    {"class": "other", "precision": 0.24, "recall": 0.3461538, "f1": 0.2834646, "support": 52}]},
             "val": {}}
    (run_dir / "result.json").write_text(json.dumps(saved), encoding="utf-8")
    with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "val_macro_f1"])
        w.writerows([[e, 0.1] for e in range(1, 23)])  # early stopping after 22 epochs
    (run_dir / "test_predictions.csv").write_text("file,true,pred,confidence,correct\na.jpg,glass,other,0.4,0\n", encoding="utf-8")
    (run_dir / f"{run}_confusion_matrices.png").write_bytes(b"png")

    metrics, plots = tmp_path / "metrics", tmp_path / "plots"
    result = classification.export_finished_run(run_dir, metrics, plots)

    assert result["epochs_run"] == 22            # real count from history, not the planned 40
    rows = read(metrics / "classification_results.csv")
    assert rows[0]["run"] == run and rows[0]["test_macro_f1"] == "0.2418" and "test" not in rows[0]
    per_class = read(metrics / "classification_per_class.csv")
    assert {r["class"] for r in per_class} == {"glass", "other"}
    assert per_class[1]["recall"] == "0.3462"
    assert (plots / "confusion_matrices" / f"{run}.png").exists()
    assert (metrics / "classification_predictions" / f"{run}.csv").exists()


def test_re_export_is_idempotent(tmp_path):
    run = "C2_mobilenet_v2_taco8_224_20261129"
    run_dir = tmp_path / run
    run_dir.mkdir()
    (run_dir / "result.json").write_text(json.dumps({"run": run, "test_macro_f1": 0.5865, "test": {"per_class": []}}), encoding="utf-8")
    for _ in range(2):
        classification.export_finished_run(run_dir, tmp_path / "m", tmp_path / "p")
    assert len(read(tmp_path / "m" / "classification_results.csv")) == 1
