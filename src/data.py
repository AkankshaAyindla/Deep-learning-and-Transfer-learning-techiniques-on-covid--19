"""Data loading for the COVID-19 chest X-ray transfer-learning project.

Two sources:
1. Real data — the public COVID-19 Radiography Database (Kaggle), downloaded
   by the user into a directory. NOT included in this repo (no medical images
   are shipped here).
2. Synthetic data — X-ray-like images generated with NumPy, labelled SYNTHETIC.
   For smoke tests and the offline demo only. Never clinical, never a
   substitute for real data.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import tensorflow as tf

CLASSES = ["COVID", "Normal", "Viral Pneumonia"]
DEFAULT_IMG_SIZE = 128


def _lung_mask(img_size: int, rng: np.random.Generator) -> np.ndarray:
    """Two dark lung fields on a dark background, as a soft mask."""
    h = w = img_size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mask = np.zeros((h, w), dtype=np.float32)
    for cx, cy, rx, ry in (
        (0.32, 0.52, 0.17, 0.30),
        (0.68, 0.52, 0.17, 0.30),
    ):
        dx = (xx / w - cx) / rx
        dy = (yy / h - cy) / ry
        mask += np.exp(-(dx * dx + dy * dy))
    mask = np.clip(mask, 0.0, 1.0)
    # slight asymmetry, like a real chest film
    mask *= rng.uniform(0.92, 1.0)
    return mask


def generate_synthetic_image(label: str, img_size: int = DEFAULT_IMG_SIZE,
                             rng: np.random.Generator | None = None) -> np.ndarray:
    """Generate one synthetic X-ray-like image (uint8 RGB, ``img_size`` square).

    Clearly synthetic: smooth shapes + noise, no anatomy. ``label`` controls
    the pattern: COVID gets cloudy opacities, Viral Pneumonia a diffuse haze,
    Normal stays clean.
    """
    if label not in CLASSES:
        raise ValueError(f"unknown label {label!r}; expected one of {CLASSES}")
    rng = rng or np.random.default_rng()
    h = w = img_size
    base = rng.normal(18.0, 6.0, size=(h, w)).astype(np.float32)
    lungs = _lung_mask(img_size, rng)
    img = base + lungs * rng.uniform(55.0, 75.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if label == "COVID":
        # patchy cloudy opacities inside the lung fields
        for _ in range(rng.integers(3, 6)):
            cx, cy = rng.uniform(0.25, 0.75, size=2)
            r = rng.uniform(0.05, 0.13)
            dx = (xx / w - cx) / r
            dy = (yy / h - cy) / r
            img += np.exp(-(dx * dx + dy * dy)) * rng.uniform(45.0, 80.0)
    elif label == "Viral Pneumonia":
        # diffuse haze across both lung fields
        img += lungs * rng.uniform(25.0, 45.0)
        img += rng.normal(0.0, 4.0, size=(h, w))
    img += rng.normal(0.0, 5.0, size=(h, w))
    img = np.clip(img, 0, 255).astype(np.uint8)
    return np.stack([img, img, img], axis=-1)


def synthetic_dataset(n_train: int = 60, n_test: int = 30,
                      img_size: int = DEFAULT_IMG_SIZE,
                      seed: int = 42) -> tuple[tuple[np.ndarray, np.ndarray],
                                               tuple[np.ndarray, np.ndarray]]:
    """Balanced synthetic train/test sets. Returns ((X_train, y_train), (X_test, y_test))."""
    rng = np.random.default_rng(seed)
    out: dict[str, tuple[list, list]] = {"train": ([], []), "test": ([], [])}
    for split, n in (("train", n_train), ("test", n_test)):
        per_class = n // len(CLASSES)
        for idx, label in enumerate(CLASSES):
            for _ in range(per_class):
                out[split][0].append(generate_synthetic_image(label, img_size, rng))
                out[split][1].append(idx)
    x_train = np.stack(out["train"][0]).astype(np.float32) / 255.0
    y_train = np.array(out["train"][1], dtype=np.int64)
    x_test = np.stack(out["test"][0]).astype(np.float32) / 255.0
    y_test = np.array(out["test"][1], dtype=np.int64)
    return (x_train, y_train), (x_test, y_test)


def load_real_dataset(data_dir: str | os.PathLike, img_size: int = DEFAULT_IMG_SIZE,
                      batch_size: int = 32, seed: int = 42):
    """Load the real COVID-19 Radiography Database from ``data_dir``.

    Expected layout (after downloading from Kaggle and unzipping)::

        data_dir/
            train/COVID/*.png  train/Normal/*.png  train/Viral Pneumonia/*.png
            val/COVID/*.png    ...

    Returns ``(train_ds, val_ds, class_names)`` as ``tf.data.Dataset`` objects
    with images rescaled to [0, 1]. Raises FileNotFoundError if ``data_dir``
    does not exist — the dataset is not shipped in this repo.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"dataset directory not found: {data_dir}\n"
            "Download the COVID-19 Radiography Database from Kaggle "
            "(tawsifurrahman/covid19-radiography-database) and unzip it "
            "into train/ and val/ subfolders, one folder per class."
        )
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "train", labels="inferred", label_mode="int",
        class_names=CLASSES, image_size=(img_size, img_size),
        batch_size=batch_size, seed=seed)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir / "val", labels="inferred", label_mode="int",
        class_names=CLASSES, image_size=(img_size, img_size),
        batch_size=batch_size, seed=seed)
    norm = tf.keras.layers.Rescaling(1.0 / 255.0)
    return train_ds.map(lambda x, y: (norm(x), y)), val_ds.map(lambda x, y: (norm(x), y)), CLASSES
