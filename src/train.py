"""Training and evaluation entry points (real data and synthetic demo)."""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from .data import CLASSES, load_real_dataset, synthetic_dataset
from .model import build_transfer_model, evaluate_model


def plot_confusion_matrix(cm: list[list[int]], classes: list[str],
                          out_path: str | os.PathLike) -> Path:
    """Save the confusion matrix as an SVG (text, so it can be versioned)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    data = np.array(cm)
    im = ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=20, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion matrix (synthetic demo)")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, str(data[i, j]), ha="center", va="center",
                    color="white" if data[i, j] > data.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, format="svg")
    plt.close(fig)
    return out_path


def train_on_arrays(model, x_train, y_train, x_val, y_val, epochs: int,
                    batch_size: int = 16):
    """Fit on NumPy arrays; returns the Keras History."""
    return model.fit(x_train, y_train, validation_data=(x_val, y_val),
                     epochs=epochs, batch_size=batch_size, verbose=0)


def run_synthetic_demo(out_dir: str | os.PathLike = "output",
                       epochs: int = 5, img_size: int = 128,
                       base: str = "mobilenetv2", seed: int = 42,
                       weights: str | None = "imagenet") -> dict:
    """Demo: train on synthetic images, evaluate, save artefacts.

    Uses pretrained ImageNet weights by default (downloaded once, ~9 MB for
    MobileNetV2, then cached) — a random-weight frozen base cannot separate
    even simple synthetic patterns in a few epochs, so the demo would collapse
    to one class. Pass ``weights=None`` for a fully offline run; expect much
    lower accuracy there, which is itself informative. Returns the metrics
    dict. Artefacts in ``out_dir``: metrics.json and confusion_matrix.svg.
    This is a smoke test of the pipeline — the numbers describe synthetic
    shapes, not real COVID-19 detection.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (x_train, y_train), (x_test, y_test) = synthetic_dataset(
        n_train=60, n_test=30, img_size=img_size, seed=seed)
    model = build_transfer_model(base=base, input_shape=(img_size, img_size, 3),
                                 weights=weights, learning_rate=3e-3)
    train_on_arrays(model, x_train, y_train, x_test, y_test, epochs=epochs)
    metrics = evaluate_model(model, x_test, y_test)
    plot_confusion_matrix(metrics["confusion_matrix"], CLASSES,
                          out_dir / "confusion_matrix.svg")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def train_on_real_data(data_dir: str | os.PathLike, epochs: int = 10,
                       img_size: int = 128, base: str = "mobilenetv2",
                       weights: str | None = "imagenet",
                       out_dir: str | os.PathLike = "output") -> dict:
    """Train on the real COVID-19 Radiography Database in ``data_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_ds, val_ds, _ = load_real_dataset(data_dir, img_size=img_size)
    model = build_transfer_model(base=base, input_shape=(img_size, img_size, 3),
                                 weights=weights)
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=1)
    model.save(out_dir / "covid_transfer_model.keras")
    # evaluate on the validation set
    y_true, y_pred = [], []
    for x, y in val_ds:
        y_true.extend(y.numpy())
        y_pred.extend(np.argmax(model.predict(x, verbose=0), axis=1))
    from sklearn.metrics import accuracy_score, f1_score
    metrics = {"accuracy": float(accuracy_score(y_true, y_pred)),
               "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
               "n_val": len(y_true)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
