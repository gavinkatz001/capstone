import numpy as np
import pandas as pd
import pytest

from detect import config
from detect.baseline import score_impact_only, score_impact_posture
from detect.evaluate import evaluate, make_record_scores, merge_alerts, wilson_interval
from detect.splits import assign_roles
from detect.windows import (IGNORE, NEGATIVE, POSITIVE, WINDOW_N, cut_windows, label_windows, pad_short, window_end_times,
                            window_starts)

FS = config.FS


def synthetic_fall(seconds=20.0, impact_s=10.0):
    """Upright still, a sharp impact, then lying still (gravity moves from Y to X)."""
    n = int(seconds * FS)
    acc = np.zeros((n, 3))
    acc[:, 1] = 9.81
    k = int(impact_s * FS)
    acc[k : k + 3] = [30.0, 30.0, 0.0]
    acc[k + 3 :] = [9.81, 0.0, 0.0]
    return acc


def test_window_starts_and_cut():
    starts = window_starts(int(10 * FS))
    assert starts[0] == 0 and starts[-1] + WINDOW_N <= int(10 * FS)
    assert cut_windows(np.zeros((int(10 * FS), 6))).shape == (len(starts), WINDOW_N, 6)
    assert len(window_starts(0)) == 0


def test_label_windows_rules():
    n = int(20 * FS)
    y = label_windows(n, "fall", float("nan"), 10.0)
    t0 = window_starts(n) / FS
    positive = (10.0 >= t0 + config.IMPACT_MARGIN_S) & (10.0 <= t0 + config.WINDOW_S - config.IMPACT_MARGIN_S)
    assert (y[positive] == POSITIVE).all() and positive.any()
    assert (y[~positive & (t0 + config.WINDOW_S > 10 - 1.5) & (t0 < 13)] == IGNORE).all()
    assert y[0] == NEGATIVE and y[-1] == NEGATIVE
    assert (label_windows(n, "adl", float("nan"), float("nan")) == NEGATIVE).all()


def test_merge_alerts_and_wilson():
    assert list(merge_alerts(np.array([1.0, 2.0, 12.0, 30.0]))) == [1.0, 12.0, 30.0]
    low, high = wilson_interval(95, 100)
    assert low < 0.95 < high
    assert np.isnan(wilson_interval(0, 0)[0])


def test_baselines_detect_synthetic_fall_and_ignore_walking_impact():
    acc = synthetic_fall()
    assert score_impact_only(acc).max() > 40
    assert score_impact_posture(acc).max() > 40
    # an impact that is NOT followed by a posture change (e.g. stamping) is rejected by the cascade
    stamp = np.zeros_like(acc)
    stamp[:, 1] = 9.81
    stamp[int(10 * FS) : int(10 * FS) + 3] = [30.0, 30.0, 0.0]
    assert score_impact_only(stamp).max() > 40
    assert score_impact_posture(stamp).max() == 0


def test_evaluate_counts_detection_latency_and_false_alarms():
    fall = synthetic_fall()
    rs_fall = make_record_scores("f", "fall", len(fall), float("nan"), 10.0, score_impact_posture(fall))
    adl = np.zeros((int(60 * FS), 3))
    adl[:, 1] = 9.81
    rs_adl = make_record_scores("a", "adl", len(adl), float("nan"), float("nan"), score_impact_posture(adl))
    result = evaluate([rs_fall, rs_adl], threshold=25.0)
    assert result["falls"] == 1 and result["detected"] == 1
    assert 0 <= result["latency_median_s"] <= config.DETECTION_DEADLINE_S
    assert result["false_alarms"] == 0 and result["trial_fpr"] == 0.0
    # a threshold above the peak misses the fall
    assert evaluate([rs_fall], threshold=1000.0)["detected"] == 0


def make_manifest():
    rows = []
    for ds in ("a", "b", "c"):
        for k in range(10):
            for age in ("young", "older") if ds == "a" else ("young",):
                for t in range(2):
                    rows.append(dict(record_id=f"{ds}{k}{age}{t}", dataset=ds, subject=f"{ds}:{age}{k}",
                                     age_group=age, usable="yes", label="adl"))
    rows.append(dict(record_id="x", dataset="c", subject="c:x", age_group="young", usable="rate_below_50hz", label="adl"))
    rows.append(dict(record_id="y", dataset="d", subject="d:y", age_group="unknown", usable="field_fp_benchmark", label="unlabeled"))
    rows.append(dict(record_id="z", dataset="farseeing", subject="farseeing:s01", age_group="older",
                     usable="real_fall_test", label="fall"))
    return pd.DataFrame(rows)


def test_split_is_subject_wise_with_locked_roles():
    m = make_manifest()
    m["role"] = assign_roles(m, holdout_dataset="c", seed=1)
    assert (m[m.dataset == "c"].query("usable == 'yes'").role == "test_dataset").all()
    assert (m[(m.age_group == "older") & (m.usable == "yes")].role == "elderly_eval").all()
    assert m.set_index("record_id").loc["x", "role"] == "excluded"
    assert m.set_index("record_id").loc["y", "role"] == "fp_benchmark"
    for policy in ("eval_only", "half_train"):  # real falls can never reach training or threshold selection
        roles = assign_roles(m, holdout_dataset="c", elderly_policy=policy)
        assert roles[m.record_id == "z"].item() == "real_fall_test"
    dev = m[m.role.isin(["train", "val"])]
    assert (dev.groupby("subject").role.nunique() == 1).all()  # no subject in both train and val
    assert set(dev.role) == {"train", "val"}
    again = assign_roles(m, holdout_dataset="c", seed=1)
    assert (again == m.role).all()  # deterministic


def test_half_train_policy_keeps_some_elderly_out():
    m = make_manifest()
    role = assign_roles(m, holdout_dataset="c", elderly_policy="half_train")
    older = role[(m.age_group == "older") & (m.usable == "yes")]
    assert set(older) == {"train", "elderly_eval"}


# --- records shorter than one window (regression: they used to get no window at all) ----------
SHORT_N = WINDOW_N - 60  # 2.8 s


def test_short_record_gets_one_window_ending_at_the_real_end():
    assert list(window_starts(SHORT_N)) == [0] and list(window_starts(1)) == [0]
    padded = pad_short(np.arange(SHORT_N * 3, dtype=float).reshape(SHORT_N, 3))
    assert padded.shape == (WINDOW_N, 3)
    assert (padded[:60] == padded[60]).all() and padded[60, 0] == 0.0  # held first sample, data at the end
    assert (pad_short(np.ones((SHORT_N, 3)), fill="zero")[:60] == 0).all()
    assert pad_short(np.ones((WINDOW_N + 5, 3))).shape == (WINDOW_N + 5, 3)  # long records untouched
    assert cut_windows(np.ones((SHORT_N, 6))).shape == (1, WINDOW_N, 6)
    assert np.allclose(window_end_times(window_starts(SHORT_N), SHORT_N), SHORT_N / FS)


def test_short_record_labels_use_the_padded_time_base():
    # impact 1.0 s into a 2.8 s record sits 2.2 s into the padded 4 s window: positive
    assert list(label_windows(SHORT_N, "fall", float("nan"), 1.0)) == [POSITIVE]
    # impact 2.5 s in is only 0.3 s from the window end: ambiguous, so ignored
    assert list(label_windows(SHORT_N, "fall", float("nan"), 2.5)) == [IGNORE]
    assert list(label_windows(SHORT_N, "adl", float("nan"), float("nan"))) == [NEGATIVE]


@pytest.mark.parametrize("scorer", [score_impact_only, score_impact_posture])
def test_short_records_can_be_detected_and_can_false_alarm(scorer):
    fall = synthetic_fall(seconds=2.8, impact_s=1.0)
    scores = scorer(fall)
    assert len(scores) == 1 and scores[0] > 40
    record = make_record_scores("s", "fall", len(fall), float("nan"), 1.0, scores)
    result = evaluate([record], threshold=25.0)
    assert result["detected"] == 1 and 0 <= result["latency_median_s"] <= config.DETECTION_DEADLINE_S
    as_adl = make_record_scores("a", "adl", len(fall), float("nan"), float("nan"), scores)
    result = evaluate([as_adl], threshold=25.0)
    assert result["trials_with_false_alarm"] == 1 and np.isclose(result["hours"], 2.8 / 3600)
