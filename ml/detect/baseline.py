"""Threshold baselines: the reference any learned model has to beat.

  impact_only        score = peak acceleration magnitude in the window (m/s^2)
  impact_posture     score = that peak, but only when, 1.0-1.5 s after the peak, the gravity
                     direction has tilted by >= TILT_DEG relative to just before it AND the
                     signal has gone still (SVM standard deviation <= STILL_STD). Otherwise 0.
                     This is the classic impact + posture change + inactivity cascade.

The operating threshold is chosen on the validation role only: the highest sensitivity whose
trial-level false-positive rate is <= 10%. Results are then reported, unchanged, for every role.

    python -m detect.baseline --root data/processed/harmonized --splits splits/split_v1.csv \
        --out outputs/baseline_report.txt [--skip-field]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .corpus import load_manifest, load_signals
from .evaluate import RecordScores, evaluate, make_record_scores
from .windows import WINDOW_N, pad_short, window_starts

TILT_DEG = 45.0
STILL_STD = 2.0  # m/s^2
POST_NEEDED_S = 1.5
THRESHOLDS = np.arange(12.5, 80.01, 2.5)  # m/s^2 (1.3 g - 8.2 g)


def _peak_scores(svm: np.ndarray, starts: np.ndarray) -> np.ndarray:
    view = np.lib.stride_tricks.sliding_window_view(svm, WINDOW_N)
    return view[starts].max(axis=1)


def score_impact_only(acc: np.ndarray) -> np.ndarray:
    starts = window_starts(len(acc))
    if len(starts) == 0:
        return np.zeros(0)
    acc = pad_short(acc)
    return _peak_scores(np.linalg.norm(acc, axis=1), starts)


def score_impact_posture(acc: np.ndarray, tilt_deg: float = TILT_DEG, still_std: float = STILL_STD) -> np.ndarray:
    starts = window_starts(len(acc))
    if len(starts) == 0:
        return np.zeros(0)
    acc = pad_short(acc)
    n = len(acc)
    fs = config.FS
    svm = np.linalg.norm(acc, axis=1)
    post_need = int(POST_NEEDED_S * fs)
    candidates = np.lib.stride_tricks.sliding_window_view(svm, WINDOW_N)[starts][:, : WINDOW_N - post_need]
    p = candidates.argmax(axis=1)
    peak = candidates[np.arange(len(starts)), p]
    q = starts + p

    cs_acc = np.vstack([np.zeros(3), np.cumsum(acc, axis=0)])
    cs_svm = np.concatenate([[0.0], np.cumsum(svm)])
    cs_svm2 = np.concatenate([[0.0], np.cumsum(svm**2)])

    def mean_range(cs, a, b):
        return (cs[b] - cs[a]) / (b - a)[:, None] if cs.ndim == 2 else (cs[b] - cs[a]) / (b - a)

    pre_a = np.maximum(q - int(0.5 * fs), 0)
    pre_b = np.maximum(q - int(0.1 * fs), pre_a + 1)
    post_a = q + int(1.0 * fs)
    post_b = np.minimum(q + int(1.5 * fs), n)
    post_a = np.minimum(post_a, post_b - 1)

    pre_dir = mean_range(cs_acc, pre_a, pre_b)
    post_dir = mean_range(cs_acc, post_a, post_b)
    cos = (pre_dir * post_dir).sum(axis=1) / (np.linalg.norm(pre_dir, axis=1) * np.linalg.norm(post_dir, axis=1) + 1e-9)
    angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    mean_svm = mean_range(cs_svm, post_a, post_b)
    var = mean_range(cs_svm2, post_a, post_b) - mean_svm**2
    still = np.sqrt(np.maximum(var, 0)) <= still_std
    return np.where((angle >= tilt_deg) & still, peak, 0.0)


METHODS = {"impact_only": score_impact_only, "impact_posture": score_impact_posture}


def score_records(root: Path, table: pd.DataFrame) -> dict[str, list[RecordScores]]:
    results: dict[str, list[RecordScores]] = {name: [] for name in METHODS}
    for i, row in enumerate(table.itertuples(index=False), start=1):
        acc, _ = load_signals(root, row.path)
        meta = {"role": row.role, "dataset": row.dataset, "age_group": row.age_group, "subject": row.subject}
        for name, fn in METHODS.items():
            results[name].append(
                make_record_scores(row.record_id, row.label, len(acc), row.onset_time_s, row.impact_time_s, fn(acc), meta)
            )
        if i % 1000 == 0:
            print(f"  scored {i}/{len(table)}", flush=True)
    return results


def choose_threshold(val: list[RecordScores], thresholds=THRESHOLDS) -> tuple[float, pd.DataFrame]:
    sweep = pd.DataFrame([{"threshold": t, **evaluate(val, t)} for t in thresholds])
    ok = sweep[sweep["trial_fpr"] <= config.TARGET_FALSE_POSITIVE_RATE]
    pick = ok.sort_values(["sensitivity", "threshold"], ascending=[False, True]).iloc[0] if len(ok) else sweep.sort_values("trial_fpr").iloc[0]
    return float(pick["threshold"]), sweep


COLUMNS = ["falls", "sensitivity", "sens_ci_low", "sens_ci_high", "latency_median_s", "latency_p95_s",
           "nonfall_trials", "trial_fpr", "false_alarms_per_hour", "hours", "neg_window_fpr"]


def report_groups(records: list[RecordScores], threshold: float) -> pd.DataFrame:
    rows = []
    groups = {"ALL": records}
    for r in records:
        groups.setdefault(r.meta["role"], []).append(r)
        groups.setdefault(f"{r.meta['role']} / {r.meta['dataset']}", []).append(r)
        if r.meta["age_group"] == "older":
            groups.setdefault("older (all datasets)", []).append(r)
    for name in sorted(groups):
        rows.append({"group": name, **evaluate(groups[name], threshold)})
    return pd.DataFrame(rows).set_index("group")[COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("data/processed/harmonized"))
    parser.add_argument("--splits", type=Path, default=Path("splits/split_v1.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/baseline_report.txt"))
    parser.add_argument("--skip-field", action="store_true", help="skip the (large) UniVrFall on-field benchmark")
    args = parser.parse_args()

    manifest = load_manifest(args.root)
    split = pd.read_csv(args.splits)[["record_id", "role"]]
    table = manifest.merge(split, on="record_id")
    keep = ["val", "test_dataset", "elderly_eval", "real_fall_test"] + ([] if args.skip_field else ["fp_benchmark"])
    table = table[table["role"].isin(keep) & (table["n_samples"] > 0)].reset_index(drop=True)
    print(f"scoring {len(table)} records ...", flush=True)
    results = score_records(args.root, table)

    pd.set_option("display.width", 220, "display.max_columns", 30, "display.float_format", lambda v: f"{v:.3f}")
    lines = [
        f"windows {config.WINDOW_S}s / stride {config.STRIDE_S}s, deadline {config.DETECTION_DEADLINE_S}s, refractory {config.REFRACTORY_S}s",
        f"splits: {args.splits}",
        "sensitivity is event-level; trial_fpr = share of non-fall trials with >= 1 alert; Wilson 95% CI on sensitivity",
    ]
    for name, records in results.items():
        val = [r for r in records if r.meta["role"] == "val"]
        threshold, sweep = choose_threshold(val)
        lines += ["", "=" * 100, f"METHOD {name}: threshold {threshold:.1f} m/s^2 ({threshold / 9.80665:.2f} g) chosen on val "
                  f"(max sensitivity with trial FPR <= {config.TARGET_FALSE_POSITIVE_RATE:.0%})", "",
                  "validation sweep:", sweep[["threshold", "sensitivity", "trial_fpr", "false_alarms_per_hour", "neg_window_fpr"]].to_string(index=False),
                  "", "results at chosen threshold:", report_groups(records, threshold).to_string()]
    text = "\n".join(lines)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
