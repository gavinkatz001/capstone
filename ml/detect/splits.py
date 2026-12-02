"""Split rules. Locked before any model is trained.

Roles (one per record):
  train / val      subject-wise split of the non-elderly, non-held-out development records
                   (never by random window or record)
  test_dataset     one entire dataset held out (default: sfu) to measure cross-dataset transfer
  elderly_eval     every record from elderly subjects (age_group == "older"): never used for
                   training or for choosing thresholds, only for reporting
  fp_benchmark     UniVrFall on-field recordings: false-alarm-rate benchmark only
  real_fall_test   FARSEEING real-world falls: final-style test, never for training or thresholds
  excluded         everything flagged unusable by the harmonizer (low rate, unsegmented, ...)

Policy for elderly records:
  eval_only  (default)  all elderly subjects are evaluation-only
  half_train            half of the elderly subjects (by hash order, per dataset) become train
                        records, to test using elderly ADLs as hard negatives; the other half
                        stays elderly_eval

The split is deterministic (subjects are ordered by a SHA-1 hash of seed+subject) and the file
written carries a checksum so later runs can detect accidental changes.

    python -m detect.splits --root data/processed/harmonized --out splits/split_v1.csv [--holdout sfu]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from .corpus import load_manifest

ROLES = ("train", "val", "test_dataset", "elderly_eval", "fp_benchmark", "real_fall_test", "excluded")


def _hash_order(subjects: list[str], seed: int) -> list[str]:
    return sorted(subjects, key=lambda s: hashlib.sha1(f"{seed}:{s}".encode()).hexdigest())


def assign_roles(
    manifest: pd.DataFrame,
    holdout_dataset: str | None = "sfu",
    val_fraction: float = 0.2,
    elderly_policy: str = "eval_only",
    seed: int = 0,
) -> pd.Series:
    if elderly_policy not in ("eval_only", "half_train"):
        raise ValueError(elderly_policy)
    role = pd.Series("excluded", index=manifest.index, dtype=object)
    usable = manifest["usable"] == "yes"
    role[manifest["usable"] == "field_fp_benchmark"] = "fp_benchmark"
    role[manifest["usable"] == "real_fall_test"] = "real_fall_test"  # FARSEEING: never train or tune

    developed = usable.copy()
    if holdout_dataset:
        role[usable & (manifest["dataset"] == holdout_dataset)] = "test_dataset"
        developed &= manifest["dataset"] != holdout_dataset

    older = developed & (manifest["age_group"] == "older")
    role[older] = "elderly_eval"
    if elderly_policy == "half_train":
        for _, group in manifest[older].groupby("dataset"):
            ordered = _hash_order(sorted(group["subject"].unique()), seed)
            to_train = set(ordered[: len(ordered) // 2])
            role[group.index[group["subject"].isin(to_train)]] = "train"

    non_elderly = developed & (manifest["age_group"] != "older")
    for _, group in manifest[non_elderly].groupby("dataset"):
        ordered = _hash_order(sorted(group["subject"].unique()), seed)
        n_val = max(1, math.ceil(val_fraction * len(ordered))) if len(ordered) > 1 else 0
        val_subjects = set(ordered[:n_val])
        role[group.index] = group["subject"].map(lambda s: "val" if s in val_subjects else "train")
    return role


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data/processed/harmonized"))
    parser.add_argument("--out", type=Path, default=Path("splits/split_v1.csv"))
    parser.add_argument("--holdout", default="sfu", help="dataset held out for testing ('none' for no hold-out)")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--elderly-policy", choices=["eval_only", "half_train"], default="eval_only")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    manifest = load_manifest(args.root)
    holdout = None if args.holdout == "none" else args.holdout
    manifest["role"] = assign_roles(manifest, holdout, args.val_fraction, args.elderly_policy, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    manifest[["record_id", "dataset", "subject", "age_group", "label", "role"]].to_csv(args.out, index=False)
    checksum = hashlib.sha256(args.out.read_bytes()).hexdigest()
    params = {"holdout": holdout, "val_fraction": args.val_fraction, "elderly_policy": args.elderly_policy,
              "seed": args.seed, "sha256": checksum}
    args.out.with_suffix(".json").write_text(json.dumps(params, indent=2))

    summary = manifest.groupby(["role", "dataset", "label"]).agg(records=("record_id", "size"), subjects=("subject", "nunique"))
    print(summary.to_string())
    print(f"\nwrote {args.out}  sha256 {checksum[:16]}...")


if __name__ == "__main__":
    main()
