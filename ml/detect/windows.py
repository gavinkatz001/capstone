"""Windowing and window labelling rules (see config.py for the numbers)."""

from __future__ import annotations

import numpy as np

from . import config

WINDOW_N = int(round(config.WINDOW_S * config.FS))
STRIDE_N = int(round(config.STRIDE_S * config.FS))

POSITIVE, NEGATIVE, IGNORE = 1, 0, -1


def pad_length(n_samples: int) -> int:
    """Samples of padding a record shorter than one window needs (0 otherwise)."""
    return WINDOW_N - n_samples if 0 < n_samples < WINDOW_N else 0


def pad_short(signal: np.ndarray, fill: str = "hold") -> np.ndarray:
    """Pad a (n, c) record shorter than one window at its START, up to WINDOW_N samples.

    Without this such records get no window: they could never raise an alert, yet they still
    counted as fall events (always missed) or as non-fall trials without a false alarm.
    Padding goes before the data so the one window ends where the recording really ends, and no
    artificial stillness is added after an impact. fill="hold" repeats the first sample
    (acceleration: keeps gravity); fill="zero" writes zeros (gyroscope: at rest).
    """
    pad = pad_length(len(signal))
    if pad == 0:
        return signal
    if fill == "hold":
        head = np.repeat(signal[:1], pad, axis=0)
    else:
        head = np.zeros((pad, signal.shape[1]), signal.dtype)
    return np.concatenate([head, signal], axis=0)


def window_starts(n_samples: int) -> np.ndarray:
    """Window start indices for a record of n_samples.

    A non-empty record shorter than one window has exactly one window, at index 0 of the PADDED
    signal (see pad_short); every caller that slices a signal must pad it first.
    """
    if n_samples <= 0:
        return np.zeros(0, dtype=int)
    if n_samples < WINDOW_N:
        return np.zeros(1, dtype=int)
    return np.arange(0, n_samples - WINDOW_N + 1, STRIDE_N)


def window_end_times(starts: np.ndarray, n_samples: int) -> np.ndarray:
    """Time (s, from the start of the real recording) at which each window becomes available."""
    return np.minimum(starts + WINDOW_N, n_samples) / config.FS


def event_zone(label: str, onset_s: float, impact_s: float) -> tuple[float, float] | None:
    """(start, end) in seconds of the fall event zone, or None for non-fall records."""
    if label != "fall" or not np.isfinite(impact_s):
        return None
    lo = onset_s if np.isfinite(onset_s) else impact_s - config.EVENT_PRE_S
    lo = min(lo, impact_s - 0.5)
    return lo, impact_s + config.EVENT_POST_S


def label_windows(n_samples: int, label: str, onset_s: float, impact_s: float) -> np.ndarray:
    """POSITIVE / NEGATIVE / IGNORE for every window of a record."""
    starts = window_starts(n_samples)
    y = np.full(len(starts), NEGATIVE, dtype=np.int8)
    zone = event_zone(label, onset_s, impact_s)
    if zone is None:
        return y
    t0 = (starts - pad_length(n_samples)) / config.FS  # in the real recording's time base
    t1 = t0 + config.WINDOW_S
    touches = (t0 < zone[1]) & (t1 > zone[0])
    positive = (impact_s >= t0 + config.IMPACT_MARGIN_S) & (impact_s <= t1 - config.IMPACT_MARGIN_S)
    y[touches] = IGNORE
    y[positive] = POSITIVE
    return y


def cut_windows(signal: np.ndarray, starts: np.ndarray | None = None) -> np.ndarray:
    """Stack windows of a (n, c) signal into (n_windows, WINDOW_N, c); short signals are padded."""
    signal = pad_short(signal)
    if starts is None:
        starts = window_starts(len(signal))
    if len(starts) == 0:
        return np.zeros((0, WINDOW_N, signal.shape[1]), dtype=signal.dtype)
    view = np.lib.stride_tricks.sliding_window_view(signal, WINDOW_N, axis=0)  # (n-W+1, c, W)
    return np.ascontiguousarray(view[starts].transpose(0, 2, 1))
