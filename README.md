# COVID-19 Chest X-Ray Classification with Transfer Learning

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat)

**Chest X-ray classification (COVID / Normal / Viral Pneumonia) using a frozen
pretrained base (MobileNetV2 or ResNet50) plus a small classification head.**

> **Rebuilt December 2026 — the original repository was empty.** This is a
> clean rebuild, not a recovery of a lost notebook. No original code, data or
> results were carried over, because there was nothing in the repo to recover.

> **Educational demo, not a medical device.** This project is for learning
> transfer learning. It is **not for diagnosis**, not for clinical use, and
> its synthetic-demo numbers say nothing about real COVID-19 detection.

![Architecture](docs/architecture.svg)

## What it does

- Loads chest X-rays from the public **COVID-19 Radiography Database**
  (Kaggle, `tawsifurrahman/covid19-radiography-database`) — the dataset is
  **not** included in this repo; see [Dataset](#dataset) for how to get it.
- Builds a transfer-learning model: frozen ImageNet base + GlobalAveragePooling
  + Dense(128, ReLU) + Dropout + Softmax over 3 classes.
- Trains the head, optionally fine-tunes the top base layers
  (`src/model.py: unfreeze_top`), and evaluates with accuracy, precision,
  recall, macro F1 and a confusion matrix.
- Ships a **synthetic demo** that runs with no dataset at all, so the whole
  pipeline can be smoke-tested offline.

## Results

### Synthetic demo (measured, Dec 2026)

Command: `python main.py demo` — MobileNetV2, ImageNet weights, 128×128,
60 synthetic train / 30 synthetic test images, 5 epochs, lr 3e-3.

| Metric | Value |
|---|---|
| Accuracy | **1.0000** (30/30) |
| Precision (macro) | 1.0000 |
| Recall (macro) | 1.0000 |
| F1 (macro) | 1.0000 |

Confusion matrix (rows = true, columns = predicted):

```
COVID            [[10,  0,  0],
Normal            [ 0, 10,  0],
Viral Pneumonia   [ 0,  0, 10]]
```

![Confusion matrix — synthetic demo](docs/confusion_matrix.svg)

**Read this honestly:** the synthetic images are simple shapes with
class-specific patterns, so a pretrained base separates them easily. A 100%
score here validates that the pipeline runs end-to-end (data → model →
training → evaluation → plot). It is **not** evidence about real X-rays.
With `weights=None` (fully offline, random base) the same demo collapses to
chance level (accuracy 0.333, all predictions one class) — that failure mode
is documented in `src/train.py` and is why the demo uses pretrained weights
by default.

### Tests

`12 passed in 32s` (`pytest tests/`) — data generator, both model bases,
softmax/prediction shapes, tiny synthetic training, confusion-matrix plotting,
and the full synthetic demo.

### Real data

No real-data results are reported here yet — the Radiography Database has not
been downloaded in this build. Run `python main.py train --data-dir <dir>`
to produce them (see below); expect real-world accuracy well below the
synthetic 100%, and report it as measured.

## Dataset

The COVID-19 Radiography Database (Kaggle:
`tawsifurrahman/covid19-radiography-database`, by Tawsifur Rahman et al.)
contains chest X-ray images in 4 classes in its current version
(COVID, Normal, Viral Pneumonia, Lung Opacity). This project uses the
3 classes above; Lung Opacity images are not used.

Download it from Kaggle and unzip it into this layout:

```
data/
  train/COVID/*.png  train/Normal/*.png  train/Viral Pneumonia/*.png
  val/COVID/*.png    val/Normal/*.png    val/Viral Pneumonia/*.png
```

No medical images are shipped in this repository, and none should be added
without checking the dataset licence.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Synthetic demo — no dataset needed (~1 min, downloads MobileNetV2
# ImageNet weights once, ~9 MB, then caches them)
python main.py demo
python main.py demo --epochs 3 --base resnet50

# Fully offline demo (random base — expect chance-level accuracy)
python main.py demo --weights none

# Real data (after downloading the dataset as above)
python main.py train --data-dir data --epochs 10
python main.py train --data-dir data --epochs 10 --base resnet50 --weights imagenet
```

Outputs go to `output/`: `metrics.json` and `confusion_matrix.svg`
(`train` also saves `covid_transfer_model.keras` there).

## Tech stack

Python 3.12, TensorFlow/Keras (MobileNetV2 / ResNet50), scikit-learn,
Matplotlib, NumPy, Pillow, pytest.

## Project structure

```
├── main.py                 # CLI: demo (synthetic) / train (real data)
├── requirements.txt
├── src/
│   ├── data.py             # real dataset loader + synthetic generator
│   ├── model.py            # build_transfer_model, unfreeze_top, evaluate_model
│   └── train.py            # training, confusion-matrix plot, synthetic demo
├── scripts/make_diagram.py # generates docs/architecture.svg
├── tests/                  # pytest: data, model, training
└── docs/
    ├── architecture.svg
    └── confusion_matrix.svg   # from the synthetic demo run
```

## Limitations

- Synthetic results are not clinical results; the demo exists to test the
  pipeline, not to prove a model.
- Transfer learning from ImageNet (natural images) to X-rays is a starting
  point, not a guarantee — domain shift is real, and real-data validation
  (held-out test set, per-class metrics, calibration) is required before
  any claim about performance.
- No GPU is required for the demo; real-data training is much faster on one.
- Class imbalance, image quality, and patient-level leakage (same patient in
  train and test) must be checked on the real dataset before trusting any
  metric — this code does not do that for you.
