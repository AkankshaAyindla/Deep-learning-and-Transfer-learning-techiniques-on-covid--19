"""CLI for the COVID-19 chest X-ray transfer-learning project.

Usage:
    python main.py demo                     # offline synthetic demo (no data needed)
    python main.py demo --epochs 3          # longer synthetic demo
    python main.py train --data-dir data --epochs 10   # real Radiography Database
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="COVID-19 chest X-ray classification with transfer learning")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="synthetic demo (no dataset needed)")
    demo.add_argument("--epochs", type=int, default=5)
    demo.add_argument("--img-size", type=int, default=128)
    demo.add_argument("--base", default="mobilenetv2",
                      choices=["mobilenetv2", "resnet50"])
    demo.add_argument("--weights", default="imagenet",
                      help="pretrained weights; use 'none' for fully offline")
    demo.add_argument("--output", default="output")

    train = sub.add_parser("train", help="train on the real Radiography Database")
    train.add_argument("--data-dir", required=True,
                       help="directory with train/ and val/ class subfolders")
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--img-size", type=int, default=128)
    train.add_argument("--base", default="mobilenetv2",
                       choices=["mobilenetv2", "resnet50"])
    train.add_argument("--weights", default="imagenet")
    train.add_argument("--output", default="output")

    args = parser.parse_args(argv)
    if args.command == "demo":
        from src.train import run_synthetic_demo
        weights = None if args.weights.lower() == "none" else args.weights
        metrics = run_synthetic_demo(out_dir=args.output, epochs=args.epochs,
                                     img_size=args.img_size, base=args.base,
                                     weights=weights)
        print("Synthetic demo (NOT clinical — synthetic shapes only):")
        print(f"  accuracy={metrics['accuracy']:.4f}  precision={metrics['precision']:.4f}"
              f"  recall={metrics['recall']:.4f}  f1={metrics['f1']:.4f}")
        print("  confusion matrix:", metrics["confusion_matrix"])
        print(f"  saved metrics.json + confusion_matrix.svg in {args.output}/")
        return 0
    from src.train import train_on_real_data
    metrics = train_on_real_data(data_dir=args.data_dir, epochs=args.epochs,
                                 img_size=args.img_size, base=args.base,
                                 weights=args.weights, out_dir=args.output)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
