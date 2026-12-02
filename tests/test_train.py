from pathlib import Path

import numpy as np

from src.data import synthetic_dataset
from src.model import build_transfer_model, evaluate_model
from src.train import plot_confusion_matrix, run_synthetic_demo


def test_tiny_synthetic_training(tmp_path):
    (x_train, y_train), (x_test, y_test) = synthetic_dataset(
        n_train=24, n_test=12, img_size=64, seed=3)
    model = build_transfer_model(base="mobilenetv2", input_shape=(64, 64, 3))
    history = model.fit(x_train, y_train, epochs=1, batch_size=8, verbose=0)
    assert "accuracy" in history.history
    metrics = evaluate_model(model, x_test, y_test)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 3


def test_plot_confusion_matrix_svg(tmp_path):
    out = plot_confusion_matrix([[2, 0, 1], [0, 3, 0], [1, 0, 2]],
                                ["COVID", "Normal", "Viral Pneumonia"],
                                tmp_path / "cm.svg")
    assert out.exists()
    assert out.read_text().lstrip().startswith("<?xml")


def test_run_synthetic_demo(tmp_path):
    metrics = run_synthetic_demo(out_dir=tmp_path, epochs=1, img_size=64)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "confusion_matrix.svg").exists()
