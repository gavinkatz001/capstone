"""Training and evaluation of the CNN (needs torch). Written to be imported from a notebook:

    from detect.train import TrainConfig, train_model, evaluate_model
    cfg = TrainConfig(root="/content/harmonized", splits="/content/capstone/ml/splits/split_v1.csv")
    model, history, threshold = train_model(cfg)
    print(evaluate_model(model, cfg, threshold, roles=("val", "test_dataset", "elderly_eval")))

Choices (engineering choices, not published values):
  * every epoch uses all positive windows plus neg_per_pos x as many random negatives;
  * the model is selected by validation event-level sensitivity at the threshold that keeps the
    trial-level false-positive rate <= 10% (the project target), not by loss;
  * elderly subjects are only used for training when the split was made with
    --elderly-policy half_train, and older_negative_weight can up-weight their daily activities.
Training is only ever done on the "train" role; thresholds only ever on "val".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from . import config
from .augment import AugmentConfig
from .baseline import COLUMNS, choose_threshold, report_groups
from .dataset import (N_CHANNELS, RecordData, WindowSampler, build_index, epoch_indices, load_store, select_table,
                      to_features)
from .evaluate import RecordScores, make_record_scores, real_fall_breakdown
from .model import FallCNN
from .windows import WINDOW_N, pad_short, window_starts

PROB_THRESHOLDS = np.round(np.linspace(0.02, 0.98, 49), 3)


@dataclass
class TrainConfig:
    root: str = "data/processed/harmonized"
    splits: str = "splits/split_v1.csv"
    epochs: int = 30
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    neg_per_pos: float = 6.0
    older_negative_weight: float = 1.0  # >1 emphasises elderly daily activities among the negatives
    use_gyro: bool = True
    include_smartfall_falls: bool = True  # set False for the ablation without the clipped SmartFallMM falls
    patience: int = 6
    seed: int = 0
    num_workers: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    checkpoint: str = "fall_cnn_best.pt"


class _EpochDataset(Dataset):
    def __init__(self, sampler: WindowSampler, indices: np.ndarray):
        self.sampler, self.indices = sampler, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        x, y = self.sampler.get(int(self.indices[k]))
        return torch.from_numpy(x), torch.tensor(float(y))


@torch.no_grad()
def predict_record(model: nn.Module, record: RecordData, device: str, use_gyro: bool = True, batch: int = 2048) -> np.ndarray:
    """Fall probability for every window of one record (same window grid as the evaluation code)."""
    starts = window_starts(len(record.acc))
    if len(starts) == 0:
        return np.zeros(0)
    gyr = None if record.gyr is None else pad_short(record.gyr, fill="zero")
    features = to_features(pad_short(record.acc), gyr, use_gyro)
    offsets = np.arange(WINDOW_N)
    out = []
    model.eval()
    for i in range(0, len(starts), batch):
        idx = starts[i: i + batch, None] + offsets[None, :]
        x = torch.from_numpy(features[idx]).to(device)
        out.append(torch.sigmoid(model(x)).cpu().numpy())
    return np.concatenate(out)


def score_store(model: nn.Module, store: dict[str, RecordData], table: pd.DataFrame, cfg: TrainConfig) -> list[RecordScores]:
    results = []
    for row in table.itertuples(index=False):
        record = store[row.record_id]
        probs = predict_record(model, record, cfg.device, cfg.use_gyro)
        meta = {"role": row.role, "dataset": row.dataset, "age_group": row.age_group, "subject": row.subject}
        results.append(make_record_scores(row.record_id, row.label, len(record.acc), row.onset_time_s, row.impact_time_s, probs, meta))
    return results


def _val_metric(sweep: pd.DataFrame, threshold: float) -> tuple[float, float]:
    row = sweep[sweep["threshold"] == threshold].iloc[0]
    return float(row["sensitivity"]), float(row["trial_fpr"])


def train_model(cfg: TrainConfig):
    """Returns (best model, history DataFrame, validation-chosen probability threshold)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    train_table = select_table(cfg.root, cfg.splits, ("train",), cfg.include_smartfall_falls)
    val_table = select_table(cfg.root, cfg.splits, ("val",), cfg.include_smartfall_falls)
    print(f"loading {len(train_table)} train and {len(val_table)} val records ...", flush=True)
    train_store = load_store(cfg.root, train_table)
    val_store = load_store(cfg.root, val_table)
    index = build_index(train_store, cfg.older_negative_weight)
    sampler = WindowSampler(train_store, index, cfg.augment, cfg.use_gyro, cfg.seed)
    n_pos = int((index.labels == 1).sum())
    print(f"train windows: {len(index.labels)} ({n_pos} positive)", flush=True)

    model = FallCNN(N_CHANNELS).to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    # epochs are re-balanced by sampling, so the outputs are calibrated to that prior; the operating
    # threshold is chosen on the validation set afterwards, which makes plain BCE sufficient.
    loss_fn = nn.BCEWithLogitsLoss()

    best_score, best_state, best_threshold, stale = -1.0, None, 0.5, 0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        started = time.time()
        sampler.rng = np.random.default_rng(cfg.seed * 1000 + epoch)  # keep num_workers=0 so augmentation draws are not duplicated
        indices = epoch_indices(index, rng, cfg.neg_per_pos)
        loader = DataLoader(_EpochDataset(sampler, indices), batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(cfg.device), y.to(cfg.device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            total += float(loss) * len(y)
        scheduler.step()

        val_scores = score_store(model, val_store, val_table, cfg)
        threshold, sweep = choose_threshold(val_scores, PROB_THRESHOLDS)
        sensitivity, fpr = _val_metric(sweep, threshold)
        feasible = fpr <= config.TARGET_FALSE_POSITIVE_RATE
        score = sensitivity if feasible else -fpr  # prefer any model that meets the FPR target
        history.append({"epoch": epoch, "train_loss": total / len(indices), "val_sensitivity": sensitivity,
                        "val_trial_fpr": fpr, "val_threshold": threshold, "seconds": time.time() - started})
        print(history[-1], flush=True)
        if score > best_score:
            best_score, best_threshold, stale = score, threshold, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"state": best_state, "threshold": threshold, "config": cfg.__dict__ | {"augment": cfg.augment.__dict__}}, cfg.checkpoint)
        else:
            stale += 1
            if stale >= cfg.patience:
                print("early stopping", flush=True)
                break
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history), best_threshold


def evaluate_model(model: nn.Module, cfg: TrainConfig, threshold: float,
                   roles=("val", "test_dataset", "elderly_eval")) -> pd.DataFrame:
    """Report at a fixed (validation-chosen) threshold. Add "fp_benchmark" to roles for the 55 h field set
    (slow on CPU); read its false_alarms_per_hour column, ignore its trial_fpr (each trial is hours long)."""
    table = select_table(cfg.root, cfg.splits, tuple(roles), cfg.include_smartfall_falls)
    store = load_store(cfg.root, table)
    scores = score_store(model, store, table, cfg)
    return report_groups(scores, threshold)[COLUMNS]


def evaluate_real_falls(model: nn.Module, cfg: TrainConfig, threshold: float) -> dict:
    """Breakdown for the real-world (FARSEEING) recordings at a fixed, validation-chosen threshold."""
    table = select_table(cfg.root, cfg.splits, ("real_fall_test",))
    store = load_store(cfg.root, table)
    scores = score_store(model, store, table, cfg)
    for score, row in zip(scores, table.itertuples(index=False)):
        score.meta["has_gyro"] = bool(row.has_gyro)
    return real_fall_breakdown(scores, threshold)
