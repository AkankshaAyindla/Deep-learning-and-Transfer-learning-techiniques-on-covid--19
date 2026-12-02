"""Transfer-learning model for COVID-19 chest X-ray classification.

A pretrained ImageNet base (MobileNetV2 by default, ResNet50 as an option)
with its weights frozen, plus a small classification head. ``weights=None``
by default so the project runs offline; pass ``weights="imagenet"`` when
training on real data with internet access to download the pretrained weights.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow import keras

from .data import CLASSES

BASES = {"mobilenetv2": keras.applications.MobileNetV2,
         "resnet50": keras.applications.ResNet50}


def _get_base(name: str, input_shape: tuple[int, int, int],
              weights: str | None):
    name = name.lower()
    if name not in BASES:
        raise ValueError(f"unknown base {name!r}; expected one of {sorted(BASES)}")
    return BASES[name](include_top=False, weights=weights,
                       input_shape=input_shape, pooling=None)


def build_transfer_model(base: str = "mobilenetv2",
                         input_shape: tuple[int, int, int] = (128, 128, 3),
                         num_classes: int = len(CLASSES),
                         weights: str | None = None,
                         dropout: float = 0.3,
                         learning_rate: float = 1e-3) -> keras.Model:
    """Build the transfer-learning model: frozen base + classification head."""
    base_model = _get_base(base, input_shape, weights)
    base_model.trainable = False
    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name=f"covid_{base}")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def unfreeze_top(model: keras.Model, fine_tune_at: int = 100) -> keras.Model:
    """Unfreeze the top ``fine_tune_at`` layers of the base for fine-tuning.

    Recompiles with a low learning rate (1e-5). Call after the head has been
    trained for a few epochs; do not fine-tune from scratch.
    """
    base_model = model.layers[1]
    base_model.trainable = True
    for layer in base_model.layers[:-fine_tune_at]:
        layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(1e-5),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def evaluate_model(model: keras.Model, x: "np.ndarray", y: "np.ndarray") -> dict:
    """Evaluate on arrays; returns accuracy/precision/recall/F1 + confusion matrix."""
    import numpy as np
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score, precision_score,
                                 recall_score)

    probs = model.predict(x, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        "report": classification_report(y, y_pred, target_names=CLASSES,
                                        zero_division=0),
    }
