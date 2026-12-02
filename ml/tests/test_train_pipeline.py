import numpy as np
import pandas as pd
import pytest

from detect import config
from detect.augment import AugmentConfig, augment_window, random_rotation
from detect.dataset import N_CHANNELS, RecordData, WindowSampler, build_index, epoch_indices, to_features
from detect.windows import NEGATIVE, POSITIVE, WINDOW_N

FS = config.FS


def make_store():
    rng = np.random.default_rng(0)
    n = int(20 * FS)
    acc = np.zeros((n, 3), dtype=np.float32)
    acc[:, 1] = 9.81
    acc += rng.normal(0, 0.05, acc.shape).astype(np.float32)
    k = int(10 * FS)
    acc[k:k + 3] = [30, 30, 0]
    gyr = rng.normal(0, 0.05, (n, 3)).astype(np.float32)
    fall = RecordData("fall1", "sisfall", "young", "fall", "s:1", float("nan"), 10.0, acc, gyr)
    adl = RecordData("adl1", "smartfallmm", "older", "adl", "s:2", float("nan"), float("nan"), acc.copy(), None)
    return {"fall1": fall, "adl1": adl}


def test_rotation_is_proper_and_keeps_vertical_magnitude_with_yaw_only():
    rng = np.random.default_rng(1)
    for _ in range(20):
        r = random_rotation(rng, AugmentConfig())
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(r), 1.0)
    r = random_rotation(rng, AugmentConfig(tilt_max_deg=0))
    assert np.allclose((r @ np.array([0, 1.0, 0])), [0, 1, 0])  # yaw-only leaves the up axis alone


def test_augment_preserves_shapes_and_gyro_none():
    rng = np.random.default_rng(2)
    acc, gyr = augment_window(np.ones((WINDOW_N, 3)), None, rng, AugmentConfig())
    assert acc.shape == (WINDOW_N, 3) and gyr is None


def test_features_shape_and_missing_gyro_is_zero():
    f = to_features(np.tile([0, 9.80665, 0], (WINDOW_N, 1)), None)
    assert f.shape == (WINDOW_N, N_CHANNELS) and np.allclose(f[:, 3:6], 0) and np.allclose(f[:, 6], 0)


def test_index_sampler_and_balance():
    store = make_store()
    index = build_index(store, older_negative_weight=3.0)
    assert (index.labels == POSITIVE).any() and (index.labels == NEGATIVE).any()
    assert set(np.unique(index.labels)) <= {POSITIVE, NEGATIVE}
    rng = np.random.default_rng(0)
    chosen = epoch_indices(index, rng, neg_per_pos=2.0)
    assert (index.labels[chosen] == POSITIVE).sum() == (index.labels == POSITIVE).sum()
    sampler = WindowSampler(store, index, AugmentConfig(stretch_prob=1.0), seed=0)
    for i in chosen[:30]:
        x, y = sampler.get(int(i))
        assert x.shape == (WINDOW_N, N_CHANNELS) and np.isfinite(x).all() and y in (0, 1)
    plain = WindowSampler(store, index, None)
    pos = int(np.flatnonzero(index.labels == POSITIVE)[0])
    x, y = plain.get(pos)
    assert y == 1 and x[:, 6].max() > 1.0  # the impact is inside a positive window


def test_stretch_keeps_labels_consistent():
    store = make_store()
    index = build_index(store)
    sampler = WindowSampler(store, index, AugmentConfig(stretch_prob=1.0, stretch_max=0.2), seed=3)
    pos = np.flatnonzero(index.labels == POSITIVE)
    for i in pos:
        x, y = sampler.get(int(i))
        assert y == 1 and x[:, 6].max() > 0.5  # impact still visible after stretching/noise


def test_model_forward_and_one_step():
    torch = pytest.importorskip("torch")
    from detect.model import FallCNN

    model = FallCNN()
    x = torch.randn(4, WINDOW_N, N_CHANNELS)
    out = model(x)
    assert out.shape == (4,)
    loss = torch.nn.BCEWithLogitsLoss()(out, torch.tensor([0.0, 1.0, 0.0, 1.0]))
    loss.backward()
    assert sum(p.numel() for p in model.parameters()) < 100_000


def test_sampler_and_inference_handle_short_records():
    pytest.importorskip("torch")
    from detect.model import FallCNN
    from detect.train import predict_record

    n = WINDOW_N - 20  # long enough that a 0.8x stretch would have fitted: must still not be stretched
    acc = np.tile(np.array([0, 9.81, 0], dtype=np.float32), (n, 1))
    acc[int(1.5 * FS)] = [30, 30, 0]
    record = RecordData("short", "kfall", "young", "fall", "s:1", float("nan"), 1.5, acc, np.ones((n, 3), np.float32))
    index = build_index({"short": record})
    assert list(index.starts) == [0] and list(index.labels) == [POSITIVE]
    sampler = WindowSampler({"short": record}, index, AugmentConfig(stretch_prob=1.0), seed=0)
    for _ in range(20):
        x, y = sampler.get(0)
        assert x.shape == (WINDOW_N, N_CHANNELS) and np.isfinite(x).all() and y == 1
    x, _ = WindowSampler({"short": record}, index, None).get(0)
    assert np.allclose(x[:20, 3:6], 0) and np.allclose(x[20:, 3:6], 0.2)  # gyroscope padding is zero
    assert predict_record(FallCNN(), record, "cpu").shape == (1,)
