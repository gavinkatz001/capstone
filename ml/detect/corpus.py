"""Read the harmonized corpus (manifest + npz records)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_manifest(root: str | Path) -> pd.DataFrame:
    manifest = pd.read_csv(Path(root) / "manifest.csv")
    for column in ("notes", "fall_direction", "fall_mechanism", "context", "activity_desc", "impact_source"):
        manifest[column] = manifest[column].fillna("")
    return manifest


def load_signals(root: str | Path, path: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (acc (n,3) m/s^2, gyr (n,3) rad/s or None)."""
    with np.load(Path(root) / path) as z:
        acc = z["acc"].astype(np.float64)
        gyr = z["gyr"].astype(np.float64) if "gyr" in z.files else None
    return acc, gyr
