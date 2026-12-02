"""Generate the architecture diagram as SVG (text, versionable)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parent.parent / "docs" / "architecture.svg"


def box(ax, x, y, w, h, text, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                fc=color, ec="#334155", lw=1.2))
    ax.text(x + w / 2, y + h / 2 + 0.03, text, ha="center", va="center",
            fontsize=9, fontweight="bold", color="#0f172a")
    ax.text(x + w / 2, y + h / 2 - 0.09, sub, ha="center", va="center",
            fontsize=7, color="#475569")


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                                 mutation_scale=12, color="#334155", lw=1.2))


def main():
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")
    ax.set_title("COVID-19 Chest X-Ray Classification — Transfer Learning",
                 fontsize=11, fontweight="bold", pad=12)
    steps = [
        (0.2, "Chest X-ray", "128×128×3", "#dbeafe"),
        (2.2, "MobileNetV2", "frozen base\nImageNet", "#fef3c7"),
        (4.2, "GlobalAvgPool", "feature vector", "#dcfce7"),
        (6.2, "Dense 128", "ReLU + Dropout", "#fce7f3"),
        (8.2, "Softmax", "COVID / Normal /\nViral Pneumonia", "#e0e7ff"),
    ]
    for x, title, sub, color in steps:
        box(ax, x, 1.1, 1.6, 0.9, title, sub, color)
    for x in (1.8, 3.8, 5.8, 7.8):
        arrow(ax, x, 1.55, x + 0.4, 1.55)
    ax.text(5, 0.55, "Training: head first, then optional fine-tuning of the top base layers  •  "
            "Evaluation: accuracy, precision, recall, F1, confusion matrix",
            ha="center", fontsize=8, color="#475569")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, format="svg", bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
