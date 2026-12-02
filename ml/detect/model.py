"""Small 1-D convolutional network for fall / not-fall windows (needs torch).

Input  (batch, WINDOW_N, 7) float32 from dataset.to_features
Output (batch,) logit; sigmoid gives the fall probability.
About 40k parameters, so it is plausible to run on a gateway and to shrink further later.
"""

from __future__ import annotations

import torch
from torch import nn

from .dataset import N_CHANNELS


def _block(c_in: int, c_out: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel, padding=kernel // 2),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(2),
    )


class FallCNN(nn.Module):
    def __init__(self, in_channels: int = N_CHANNELS, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            _block(in_channels, 16, 7),
            _block(16, 32, 5),
            _block(32, 64, 5),
            _block(64, 64, 3),
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, 32), nn.ReLU(inplace=True), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x.transpose(1, 2))  # (batch, 64, T)
        pooled = torch.cat([z.mean(dim=2), z.amax(dim=2)], dim=1)
        return self.head(pooled).squeeze(1)
