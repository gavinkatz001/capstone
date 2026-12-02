"""Window dataset for training (numpy only; the torch wrapper lives in train.py).

Records are held in memory once; windows are cut (and optionally augmented) on demand, so the
whole corpus never has to be materialised as window arrays.

Model input per window: (WINDOW_N, 7) float32 =
  acceleration x, y, z in g | angular rate x, y, z in rad/s / 5 | SVM in g minus 1
Records without a gyroscope get zeros in the gyroscope channels (and the model is trained with
random gyroscope dropout so it copes).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .augment import AugmentConfig, augment_window, resample_segment
from .corpus import load_manifest, load_signals
from .windows import IGNORE, NEGATIVE, POSITIVE, WINDOW_N, event_zone, label_windows, pad_short, window_starts

G = 9.80665
GYRO_SCALE = 5.0
N_CHANNELS = 7


@dataclass
class RecordData:
    record_id: str
    dataset: str
    age_group: str
    label: str
    subject: str
    onset_s: float
    impact_s: float
    acc: np.ndarray  # (n, 3) float32, m/s^2
    gyr: np.ndarray | None  # (n, 3) float32, rad/s


def to_features(acc: np.ndarray, gyr: np.ndarray | None, use_gyro: bool = True) -> np.ndarray:
    n = len(acc)
    out = np.zeros((n, N_CHANNELS), dtype=np.float32)
    out[:, 0:3] = acc / G
    if use_gyro and gyr is not None:
        out[:, 3:6] = gyr / GYRO_SCALE
    out[:, 6] = np.linalg.norm(acc, axis=1) / G - 1.0
    return out


def load_store(root: str | Path, table: pd.DataFrame) -> dict[str, RecordData]:
    """Load every record in ``table`` (manifest rows merged with split roles) into memory."""
    store = {}
    for row in table.itertuples(index=False):
        acc, gyr = load_signals(root, row.path)
        store[row.record_id] = RecordData(
            row.record_id, row.dataset, row.age_group, row.label, row.subject,
            float(row.onset_time_s), float(row.impact_time_s),
            acc.astype(np.float32), None if gyr is None else gyr.astype(np.float32),
        )
    return store


def select_table(root: str | Path, splits_csv: str | Path, roles: tuple[str, ...],
                 include_smartfall_falls: bool = True) -> pd.DataFrame:
    manifest = load_manifest(root)
    split = pd.read_csv(splits_csv)[["record_id", "role"]]
    table = manifest.merge(split, on="record_id")
    table = table[table["role"].isin(roles) & (table["n_samples"] > 0)]
    if not include_smartfall_falls:
        table = table[~((table["dataset"] == "smartfallmm") & (table["label"] == "fall"))]
    return table.reset_index(drop=True)


@dataclass
class WindowIndex:
    record_ids: np.ndarray  # object array, one entry per window
    starts: np.ndarray  # window start sample
    labels: np.ndarray  # POSITIVE / NEGATIVE
    weights: np.ndarray  # sampling weight for negatives (hard-negative emphasis)


def build_index(store: dict[str, RecordData], older_negative_weight: float = 1.0) -> WindowIndex:
    ids, starts, labels, weights = [], [], [], []
    for record in store.values():
        n = len(record.acc)
        y = label_windows(n, record.label, record.onset_s, record.impact_s)
        s = window_starts(n)
        keep = y != IGNORE
        ids += [record.record_id] * int(keep.sum())
        starts.append(s[keep])
        labels.append(y[keep])
        w = np.ones(int(keep.sum()))
        if record.age_group == "older":
            w *= older_negative_weight
        weights.append(w)
    if not ids:
        return WindowIndex(np.array([], dtype=object), np.zeros(0, int), np.zeros(0, np.int8), np.zeros(0))
    return WindowIndex(np.array(ids, dtype=object), np.concatenate(starts), np.concatenate(labels), np.concatenate(weights))


def epoch_indices(index: WindowIndex, rng: np.random.Generator, neg_per_pos: float = 6.0) -> np.ndarray:
    """All positive windows plus a weighted random draw of negatives (neg_per_pos x positives)."""
    positives = np.flatnonzero(index.labels == POSITIVE)
    negatives = np.flatnonzero(index.labels == NEGATIVE)
    n_neg = min(len(negatives), int(round(neg_per_pos * max(len(positives), 1))))
    p = index.weights[negatives] / index.weights[negatives].sum()
    drawn = rng.choice(negatives, size=n_neg, replace=False, p=p)
    chosen = np.concatenate([positives, drawn])
    rng.shuffle(chosen)
    return chosen


def _label_after_stretch(record: RecordData, start: float, step: float) -> int:
    """Label of the window starting at sample ``start`` read with ``step`` source samples per output sample."""
    t0 = start / config.FS
    scale = 1.0 / step  # output samples per source sample
    impact = (record.impact_s - t0) * config.FS * scale if np.isfinite(record.impact_s) else np.nan
    zone = event_zone(record.label, record.onset_s, record.impact_s)
    if zone is None:
        return NEGATIVE
    lo = (zone[0] - t0) * config.FS * scale
    hi = (zone[1] - t0) * config.FS * scale
    margin = config.IMPACT_MARGIN_S * config.FS
    if margin <= impact <= WINDOW_N - margin:
        return POSITIVE
    if lo < WINDOW_N and hi > 0:
        return IGNORE
    return NEGATIVE


class WindowSampler:
    """Cuts (and optionally augments) model-ready windows."""

    def __init__(self, store: dict[str, RecordData], index: WindowIndex, augment: AugmentConfig | None,
                 use_gyro: bool = True, seed: int = 0):
        self.store, self.index, self.augment, self.use_gyro = store, index, augment, use_gyro
        self.rng = np.random.default_rng(seed)

    def get(self, i: int) -> tuple[np.ndarray, int]:
        record = self.store[self.index.record_ids[i]]
        start = int(self.index.starts[i])
        label = int(self.index.labels[i])
        step = 1.0
        n = len(record.acc)
        cfg = self.augment
        # records shorter than one window are padded and never time-stretched
        if cfg is not None and n >= WINDOW_N and cfg.stretch_max > 0 and self.rng.random() < cfg.stretch_prob:
            f = self.rng.uniform(1 - cfg.stretch_max, 1 + cfg.stretch_max)
            length = WINDOW_N * f
            s0 = start - (length - WINDOW_N) / 2
            if s0 >= 0 and s0 + length <= n and _label_after_stretch(record, s0, f) == label:
                start, step = s0, f
        if step == 1.0:
            full_acc = pad_short(record.acc)
            full_gyr = None if record.gyr is None else pad_short(record.gyr, fill="zero")
            acc = full_acc[int(start): int(start) + WINDOW_N].astype(np.float64)
            gyr = None if full_gyr is None else full_gyr[int(start): int(start) + WINDOW_N].astype(np.float64)
        else:
            lo = int(np.floor(start))
            hi = min(n, int(np.ceil(start + step * (WINDOW_N - 1))) + 2)
            acc = resample_segment(record.acc[lo:hi].astype(np.float64), start - lo, step, WINDOW_N)
            gyr = None if record.gyr is None else resample_segment(record.gyr[lo:hi].astype(np.float64), start - lo, step, WINDOW_N)
        if cfg is not None:
            acc, gyr = augment_window(acc, gyr, self.rng, cfg, apply_clip=record.dataset != "smartfallmm")
        return to_features(acc, gyr, self.use_gyro), label
