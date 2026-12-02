"""Evaluation code. Any detector (threshold rule, CNN, ...) is scored the same way.

A detector turns a record into one score per window (higher = more fall-like); an alert is
raised when a score reaches the operating threshold, at the time the window ends (so alert time
is causal). Alerts closer than REFRACTORY_S are merged.

Reported (per group of records):
  sensitivity            fraction of fall events with an alert between the start of the event zone
                         and impact + DETECTION_DEADLINE_S (Wilson 95% interval)
  latency                alert time minus impact time for detected falls (median, 95th percentile)
  trial false-positive   fraction of non-fall trials (ADL, near fall) with at least one alert
  false alarms / hour    alerts on non-fall data (plus alerts outside the event zone of fall
                         records) per hour of that data
  negative-window FPR    fraction of unambiguously negative windows scoring >= threshold
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import config
from .windows import NEGATIVE, event_zone, label_windows, window_end_times, window_starts


@dataclass
class RecordScores:
    record_id: str
    label: str  # fall | adl | near_fall | unlabeled
    duration_s: float
    onset_s: float
    impact_s: float
    end_times: np.ndarray  # window end times (s)
    scores: np.ndarray  # one score per window
    window_labels: np.ndarray  # POSITIVE / NEGATIVE / IGNORE per window
    meta: dict


def make_record_scores(record_id, label, n_samples, onset_s, impact_s, scores, meta=None) -> RecordScores:
    starts = window_starts(n_samples)
    assert len(scores) == len(starts)
    return RecordScores(
        record_id=record_id, label=label, duration_s=n_samples / config.FS, onset_s=onset_s, impact_s=impact_s,
        end_times=window_end_times(starts, n_samples), scores=np.asarray(scores, dtype=float),
        window_labels=label_windows(n_samples, label, onset_s, impact_s), meta=meta or {},
    )


def merge_alerts(times: np.ndarray, refractory: float = config.REFRACTORY_S) -> np.ndarray:
    kept: list[float] = []
    for t in times:
        if not kept or t - kept[-1] >= refractory:
            kept.append(float(t))
    return np.asarray(kept)


def alerts_at(record: RecordScores, threshold: float) -> np.ndarray:
    return merge_alerts(record.end_times[record.scores >= threshold])


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return float("nan"), float("nan")
    p = successes / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def evaluate(records: list[RecordScores], threshold: float) -> dict:
    fall_count = detected = 0
    latencies: list[float] = []
    nonfall_trials = nonfall_trials_with_alert = 0
    false_alarms = 0
    hours_of_data = 0.0
    neg_windows = neg_windows_firing = 0

    for record in records:
        alerts = alerts_at(record, threshold)
        negative = record.window_labels == NEGATIVE
        neg_windows += int(negative.sum())
        neg_windows_firing += int((record.scores[negative] >= threshold).sum())
        zone = event_zone(record.label, record.onset_s, record.impact_s)
        if zone is None:
            if record.label == "fall":
                continue  # fall record without a usable impact time: cannot be scored
            nonfall_trials += 1
            nonfall_trials_with_alert += int(len(alerts) > 0)
            false_alarms += len(alerts)
            hours_of_data += record.duration_s / 3600
            continue
        lo, _ = zone
        deadline = record.impact_s + config.DETECTION_DEADLINE_S
        fall_count += 1
        hits = alerts[(alerts >= lo) & (alerts <= deadline)]
        if len(hits):
            detected += 1
            latencies.append(float(hits[0] - record.impact_s))
        # alerts well outside the event are false alarms; the event zone itself is not counted as data
        excluded_hi = deadline + config.REFRACTORY_S
        false_alarms += int(((alerts < lo) | (alerts > excluded_hi)).sum())
        hours_of_data += max(0.0, record.duration_s - (min(excluded_hi, record.duration_s) - max(lo, 0.0))) / 3600

    low, high = wilson_interval(detected, fall_count)
    fpr_low, fpr_high = wilson_interval(nonfall_trials_with_alert, nonfall_trials)
    lat = np.asarray(latencies)
    return {
        "falls": fall_count,
        "detected": detected,
        "sensitivity": detected / fall_count if fall_count else float("nan"),
        "sens_ci_low": low,
        "sens_ci_high": high,
        "latency_median_s": float(np.median(lat)) if len(lat) else float("nan"),
        "latency_p95_s": float(np.percentile(lat, 95)) if len(lat) else float("nan"),
        "nonfall_trials": nonfall_trials,
        "trials_with_false_alarm": nonfall_trials_with_alert,
        "trial_fpr": nonfall_trials_with_alert / nonfall_trials if nonfall_trials else float("nan"),
        "trial_fpr_ci_high": fpr_high,
        "false_alarms": false_alarms,
        "hours": hours_of_data,
        "false_alarms_per_hour": false_alarms / hours_of_data if hours_of_data > 0 else float("nan"),
        "neg_window_fpr": neg_windows_firing / neg_windows if neg_windows else float("nan"),
    }


def real_fall_breakdown(records: list[RecordScores], threshold: float) -> dict:
    """For long real-world recordings with one fall each: detections (split by gyroscope availability)
    and false alarms per hour before and after the fall, reported separately because the time after a
    real fall includes lying, being helped up and device handling."""
    out = {"falls": 0, "detected": 0, "detected_with_gyro": 0, "falls_with_gyro": 0, "latencies_s": [],
           "alarms_before": 0, "hours_before": 0.0, "alarms_after": 0, "hours_after": 0.0}
    for record in records:
        zone = event_zone(record.label, record.onset_s, record.impact_s)
        if zone is None:
            continue
        lo = zone[0]
        deadline = record.impact_s + config.DETECTION_DEADLINE_S
        after_from = deadline + config.REFRACTORY_S
        alerts = alerts_at(record, threshold)
        hits = alerts[(alerts >= lo) & (alerts <= deadline)]
        gyro = bool(record.meta.get("has_gyro"))
        out["falls"] += 1
        out["falls_with_gyro"] += gyro
        if len(hits):
            out["detected"] += 1
            out["detected_with_gyro"] += gyro
            out["latencies_s"].append(round(float(hits[0] - record.impact_s), 2))
        out["alarms_before"] += int((alerts < lo).sum())
        out["hours_before"] += max(lo, 0.0) / 3600
        out["alarms_after"] += int((alerts > after_from).sum())
        out["hours_after"] += max(record.duration_s - after_from, 0.0) / 3600
    return out
