"""Train the CNN and evaluate every role.

    python -m detect.run_training --out outputs/cnn_run1 [--epochs 30] [--splits splits/split_v1.csv]
        [--no-smartfall-falls] [--no-gyro] [--older-negative-weight 3.0] [--skip-field]

Writes history.csv, checkpoint .pt, and report.txt (val / test_dataset / elderly_eval / field).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .train import TrainConfig, evaluate_model, evaluate_real_falls, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/processed/harmonized")
    parser.add_argument("--splits", default="splits/split_v1.csv")
    parser.add_argument("--out", type=Path, default=Path("outputs/cnn_run1"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-smartfall-falls", action="store_true")
    parser.add_argument("--no-gyro", action="store_true")
    parser.add_argument("--older-negative-weight", type=float, default=1.0)
    parser.add_argument("--skip-field", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig(
        root=args.root, splits=args.splits, epochs=args.epochs, seed=args.seed,
        include_smartfall_falls=not args.no_smartfall_falls, use_gyro=not args.no_gyro,
        older_negative_weight=args.older_negative_weight, checkpoint=str(args.out / "fall_cnn_best.pt"),
    )
    model, history, threshold = train_model(cfg)
    history.to_csv(args.out / "history.csv", index=False)

    roles = ["val", "test_dataset", "elderly_eval", "real_fall_test"] + ([] if args.skip_field else ["fp_benchmark"])
    report = evaluate_model(model, cfg, threshold, roles=tuple(roles))
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.float_format", lambda v: f"{v:.3f}")
    text = "\n".join([
        f"CNN run: splits={args.splits} seed={args.seed} gyro={cfg.use_gyro} smartfall_falls={cfg.include_smartfall_falls} "
        f"older_negative_weight={cfg.older_negative_weight}",
        f"validation-chosen probability threshold: {threshold:.3f} (max sensitivity with trial FPR <= 10% on val)",
        "", "history:", history.to_string(index=False), "", "results at that threshold:", report.to_string(),
    ])
    real = evaluate_real_falls(model, cfg, threshold)
    (args.out / "real_falls.json").write_text(json.dumps(real, indent=2))
    text += chr(10) * 2 + "real-world falls (FARSEEING): " + json.dumps(real)
    (args.out / "report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
