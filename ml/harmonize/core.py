"""Shared machinery: canonical-frame rotation, resampling, the Record type, saving."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import signal

from . import config


class LowRateError(ValueError):
    """Source is sampled too slowly to be resampled to the target rate."""


# --------------------------------------------------------------------------- orientation
def rotation_to_y_up(up_axis: int, up_sign: int) -> np.ndarray:
    """Proper rotation (det +1) mapping raw sensor axes to the canonical frame.

    ``up_axis``/``up_sign`` say which raw axis reads +1 g when the wearer is upright
    (up_sign=+1) or reads -1 g (up_sign=-1, i.e. that axis points down).
    Returns R such that canonical = raw @ R.T.
    """
    e = np.eye(3)
    ey = up_sign * e[up_axis]
    ex = e[(up_axis + 1) % 3]
    ez = np.cross(ex, ey)
    rotation = np.stack([ex, ey, ez])
    assert np.isclose(np.linalg.det(rotation), 1.0)
    return rotation


def to_canonical(x: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    return x @ rotation.T


# --------------------------------------------------------------------------- resampling
def _estimate_rate(t: np.ndarray) -> float:
    span = t[-1] - t[0]
    return (len(t) - 1) / span if span > 0 else float("nan")


def _lowpass(x: np.ndarray, rate: float) -> np.ndarray:
    if rate <= 2.5 * config.ANTI_ALIAS_CUTOFF_HZ or len(x) < 40:
        return x
    sos = signal.butter(4, config.ANTI_ALIAS_CUTOFF_HZ, btype="low", fs=rate, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0)


def _interp(t_new: np.ndarray, t: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(t_new, t, x[:, k]) for k in range(x.shape[1])], axis=1)


def resample_uniform_nominal(x: np.ndarray, rate: float, target: float = config.TARGET_RATE_HZ) -> np.ndarray:
    """Exact rational resampling for evenly sampled data with a known nominal rate."""
    if rate < config.MIN_SOURCE_RATE_HZ:
        raise LowRateError(f"source rate {rate:.1f} Hz < {config.MIN_SOURCE_RATE_HZ} Hz")
    if math.isclose(rate, target, rel_tol=1e-6):
        return x.astype(np.float64)
    ratio = Fraction(target / rate).limit_denominator(2000)
    return signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=0)


MAX_GAP_S = 0.5


def _longest_run(t: np.ndarray, x: np.ndarray):
    """Keep the longest stretch without a timestamp gap longer than MAX_GAP_S."""
    breaks = np.flatnonzero(np.diff(t) > MAX_GAP_S) + 1
    if len(breaks) == 0:
        return t, x, False
    bounds = np.r_[0, breaks, len(t)]
    k = int(np.argmax(np.diff(bounds)))
    return t[bounds[k]:bounds[k + 1]], x[bounds[k]:bounds[k + 1]], True


def resample_timed(
    streams: list[tuple[np.ndarray, np.ndarray]], target: float = config.TARGET_RATE_HZ
) -> tuple[list[np.ndarray], float, list[str]]:
    """Resample time-stamped streams (t in seconds, x of shape (n, 3)) onto one shared grid.

    Handles jittery timestamps, dropped samples (the rate is the median sample interval, not
    span / count), timestamp gaps (only the longest gap-free run of each stream is kept) and
    streams that start at slightly different times. If the secondary streams do not overlap
    the first stream after that, they are dropped (the first stream is always kept).
    Returns (arrays on a common grid, lowest source rate seen, notes). The arrays may be fewer
    than the streams passed in; the first one always corresponds to the first stream.
    """
    notes: list[str] = []
    prepared = []
    lowest = float("inf")
    def prepare(index, t, x):
        nonlocal lowest
        keep = np.isfinite(x).all(axis=1) & np.isfinite(t)
        t, x = t[keep], x[keep]
        order = np.argsort(t, kind="stable")
        t, x = t[order], x[order]
        t, first = np.unique(t, return_index=True)
        x = x[first]
        t, x, had_gap = _longest_run(t, x)
        if had_gap:
            notes.append(f"stream {index}: timestamp gap > {MAX_GAP_S}s, kept longest run ({len(t)/50:.1f}s at 50Hz)")
        if len(t) < 8:
            raise ValueError("too few samples")
        rate = 1.0 / float(np.median(np.diff(t)))
        if not np.isfinite(rate) or rate < config.MIN_SOURCE_RATE_HZ:
            raise LowRateError(f"source rate {rate:.1f} Hz < {config.MIN_SOURCE_RATE_HZ} Hz")
        lowest = min(lowest, rate)
        uniform_t = np.arange(t[0], t[-1], 1.0 / rate)
        return uniform_t, _lowpass(_interp(uniform_t, t, x), rate)

    for index, (t, x) in enumerate(streams):
        if index == 0:
            prepared.append(prepare(index, t, x))  # the primary stream must be usable
        else:
            try:
                prepared.append(prepare(index, t, x))
            except (LowRateError, ValueError) as error:
                notes.append(f"stream {index} dropped: {error}")
    first_t = prepared[0][0]
    kept = [prepared[0]]
    for index, (t, x) in enumerate(prepared[1:], start=1):
        if min(first_t[-1], t[-1]) - max(first_t[0], t[0]) >= 0.5:
            kept.append((t, x))
        else:
            notes.append(f"stream {index} dropped: does not overlap the first stream")
    start = max(t[0] for t, _ in kept)
    stop = min(t[-1] for t, _ in kept)
    if stop - start < 0.5:
        raise ValueError("streams do not overlap")
    grid = np.arange(start, stop, 1.0 / target)
    return [_interp(grid, t, x) for t, x in kept], lowest, notes


# --------------------------------------------------------------------------- records
@dataclass
class Record:
    record_id: str
    dataset: str
    subject: str
    age_group: str
    acc: np.ndarray  # (n, 3) m/s^2, canonical frame, TARGET_RATE_HZ
    gyr: np.ndarray | None  # (n, 3) rad/s, canonical frame, or None
    source_rate_hz: float
    placement: str
    label: str
    activity_code: str = ""
    activity_desc: str = ""
    fall_direction: str = ""
    fall_mechanism: str = ""
    context: str = ""
    onset_time_s: float = float("nan")
    impact_time_s: float = float("nan")
    impact_source: str = ""
    age: float = float("nan")
    orientation: str = "fixed"
    usable: str = "yes"  # "yes" or a short reason the record should be excluded by default
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def finalize_impact(self) -> None:
        """If no annotated impact time exists for a fall, use the acceleration peak."""
        if self.label == "fall" and not np.isfinite(self.impact_time_s):
            svm = np.linalg.norm(self.acc, axis=1)
            self.impact_time_s = float(np.argmax(svm) / config.TARGET_RATE_HZ)
            self.impact_source = "svm_peak"

    def manifest_row(self, relative_path: str) -> dict:
        n = len(self.acc)
        empty = n == 0
        svm = np.linalg.norm(self.acc, axis=1) if not empty else np.zeros(1)
        return {
            "record_id": self.record_id,
            "path": relative_path,
            "dataset": self.dataset,
            "subject": self.subject,
            "age_group": self.age_group,
            "age": self.age,
            "placement": self.placement,
            "source_rate_hz": round(self.source_rate_hz, 2),
            "n_samples": n,
            "duration_s": round(n / config.TARGET_RATE_HZ, 2),
            "has_gyro": self.gyr is not None,
            "label": self.label,
            "activity_code": self.activity_code,
            "activity_desc": self.activity_desc,
            "fall_direction": self.fall_direction,
            "fall_mechanism": self.fall_mechanism,
            "context": self.context,
            "onset_time_s": self.onset_time_s,
            "impact_time_s": self.impact_time_s,
            "impact_source": self.impact_source,
            "orientation": self.orientation,
            "usable": self.usable,
            "peak_svm_ms2": round(float(svm.max()), 2),
            "start_y_ms2": float("nan") if empty else round(float(np.median(self.acc[: int(2 * config.TARGET_RATE_HZ), 1])), 2),
            "notes": self.notes,
        }


def save_record(record: Record, out_dir: Path) -> dict:
    if len(record.acc) == 0:  # skipped record: audit row only, no signal file
        return record.manifest_row("")
    record.finalize_impact()
    relative = f"{record.dataset}/{record.record_id}.npz"
    path = out_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"acc": record.acc.astype(np.float32)}
    if record.gyr is not None:
        arrays["gyr"] = record.gyr.astype(np.float32)
    np.savez_compressed(path, **arrays)
    return record.manifest_row(relative)


def safe_id(*parts: str) -> str:
    return "_".join(str(p).replace("/", "-").replace(" ", "") for p in parts)
