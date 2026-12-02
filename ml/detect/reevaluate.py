"""Re-evaluate saved CNN checkpoints without retraining (needs torch).

Use after a change to windowing or evaluation code. Each model is scored once and reported at
  original   the threshold stored in its checkpoint (isolates the effect of the code change)
  rechosen   the threshold the standard rule picks on the current validation scores
Weights and the training-time epoch selection are NOT redone.

    python -m detect.reevaluate --runs outputs/v2/seeds --out outputs/v2_shortfix

Writes <out>/metrics.csv (one row per run x threshold kind x group) and <out>/real_falls.csv.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import torch

from .baseline import choose_threshold
from .dataset import load_store, select_table
from .evaluate import evaluate, real_fall_breakdown
from .model import FallCNN
from .train import PROB_THRESHOLDS, TrainConfig, score_store

ROLES = ("val", "test_dataset", "elderly_eval", "real_fall_test", "fp_benchmark")


def groups_of(scores):
    groups = {}
    for s in scores:
        groups.setdefault(s.meta["role"], []).append(s)
        groups.setdefault(f"{s.meta['role']} / {s.meta['dataset']}", []).append(s)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="data/processed/harmonized")
    parser.add_argument("--runs", type=Path, default=Path("outputs/v2/seeds"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cache = {}
    metrics, real_rows = [], []
    for run in sorted(p for p in args.runs.iterdir() if (p / "fall_cnn_best.pt").exists()):
        checkpoint = torch.load(run / "fall_cnn_best.pt", weights_only=False)  # our own files
        saved = checkpoint["config"]
        splits = re.search(r"splits=(\S+)", (run / "report.txt").read_text(encoding="utf-8"))[1]
        cfg = TrainConfig(root=args.root, splits=splits, use_gyro=saved["use_gyro"],
                          include_smartfall_falls=saved["include_smartfall_falls"])
        key = (splits, cfg.include_smartfall_falls)
        if key not in cache:
            table = select_table(cfg.root, cfg.splits, ROLES, cfg.include_smartfall_falls)
            cache[key] = (table, load_store(cfg.root, table))
        table, store = cache[key]
        model = FallCNN().to(cfg.device)
        model.load_state_dict(checkpoint["state"])
        scores = score_store(model, store, table, cfg)
        has_gyro = dict(zip(table["record_id"], table["has_gyro"]))
        for s in scores:
            s.meta["has_gyro"] = bool(has_gyro[s.record_id])
        groups = groups_of(scores)
        rechosen, _ = choose_threshold(groups["val"], PROB_THRESHOLDS)
        for kind, threshold in (("original", float(checkpoint["threshold"])), ("rechosen", rechosen)):
            for name, records in groups.items():
                metrics.append({"run": run.name, "kind": kind, "threshold": threshold, "group": name, **evaluate(records, threshold)})
            real = real_fall_breakdown(groups["real_fall_test"], threshold)
            real.pop("latencies_s")
            real_rows.append({"run": run.name, "kind": kind, "threshold": threshold, **real})
        print(f"{run.name}: original {checkpoint['threshold']:.2f} -> rechosen {rechosen:.2f}", flush=True)
        pd.DataFrame(metrics).to_csv(args.out / "metrics.csv", index=False)
        pd.DataFrame(real_rows).to_csv(args.out / "real_falls.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
