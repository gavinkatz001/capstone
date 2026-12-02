"""FARSEEING example set: REAL falls recorded in daily life. Evaluation only.

ACCESS TERMS apply to this data (see the PDF inside the archive): project team only, secure
storage, no redistribution, FARSEEING must be acknowledged in publications. Therefore records get
neutral ids (farseeing_s01_f1), and free-text fall descriptions, ages and dates are NOT copied into
the corpus. Never commit the data or anything derived record-by-record from it.

Each .mat holds one variable of shape (12, n): time, absolute time, acc x/y/z, gyr x/y/z,
mag x/y/z, fall indicator; a 20-minute window with the fall marked at 600 s.

What the DATA shows (it is treated as the source of truth):
  * acceleration is in m/s^2 (the description sheet says g);
  * lower-back (L5) devices: during walking gravity reads about +9 on Z, so up = +Z;
  * "MiniMod" devices clip at +-19.6 m/s^2 (+-2 g) and have no gyroscope; "Hybrid" devices have a
    gyroscope (deg/s) and reach about +-6 g;
  * the impact is taken as the acceleration peak from 2 s before to 3 s after the fall indicator.
Thigh-worn 20 Hz recordings are excluded (wrong placement, below the 50 Hz model rate).
"""

from __future__ import annotations

import io
import re

import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat

from .. import config
from ..core import Record, resample_uniform_nominal, rotation_to_y_up, safe_id, to_canonical
from ..labels import parse_fall_description

ROTATION = rotation_to_y_up(up_axis=2, up_sign=+1)
PATH = re.compile(r"^Fall examples/Signal files/F_(\d+)-(\d+a?)-[\d-]+\.mat$")
DESCRIPTIONS = "Fall examples/Descriptions.xlsx"


def _read_mat(raw: bytes) -> np.ndarray:
    """Return (n, 12). Handles both MATLAB v7.3 (HDF5) and older files."""
    try:
        with h5py.File(io.BytesIO(raw), "r") as f:
            key = [k for k in f.keys() if not k.startswith("#")][0]
            data = np.array(f[key]).T
    except OSError:
        mat = loadmat(io.BytesIO(raw))
        data = mat[[k for k in mat if not k.startswith("__")][0]]
    if data.shape[1] != 12:
        data = data.T
    return data


class Farseeing:
    name = "farseeing"
    archive = "FARSEEING_SAMPLE.zip"

    def __init__(self):
        self._meta = None

    def _metadata(self, zf):
        if self._meta is None:
            sheet = pd.read_excel(io.BytesIO(zf.read(DESCRIPTIONS)), engine="calamine", header=0).dropna(subset=["Fall no."])
            self._meta = {str(r["Fall no."]).strip(): r for _, r in sheet.iterrows()}
        return self._meta

    def list_items(self, zf):
        matches = sorted((m.group(1), m.group(2), n) for n in zf.namelist() if (m := PATH.match(n)))
        subjects = {sid: k for k, sid in enumerate(sorted({s for s, _, _ in matches}), start=1)}
        counts: dict[str, int] = {}
        items = []
        for sid, number, path in matches:
            counts[sid] = counts.get(sid, 0) + 1
            items.append({"path": path, "fall_no": f"{sid}-{number}", "alias": f"s{subjects[sid]:02d}", "k": counts[sid]})
        return items

    def load(self, zf, item):
        meta = self._metadata(zf)[item["fall_no"]]
        alias, record_id = item["alias"], safe_id("farseeing", item["alias"], f"f{item['k']}")
        location = str(meta["Sensor location"]).strip()
        age_group = "older" if float(meta["Age in years"]) >= 60 else "adult_unspecified"
        common = dict(record_id=record_id, dataset="farseeing", subject=f"farseeing:{alias}", age_group=age_group,
                      label="fall", activity_code="real_fall", activity_desc="real-world fall (FARSEEING example set)")
        data = _read_mat(zf.read(item["path"]))
        t = data[:, 0] - data[0, 0]
        rate = float(round(1.0 / np.median(np.diff(t))))
        if location != "L5" or rate < config.MIN_SOURCE_RATE_HZ:
            return [Record(acc=np.zeros((0, 3)), gyr=None, source_rate_hz=rate, placement=location.lower(),
                           usable="thigh_20hz", **common)]
        acc_raw = data[:, 2:5]
        gyr_raw = data[:, 5:8]
        if not (np.isfinite(acc_raw).all()):
            raise ValueError("non-finite acceleration samples")
        has_gyro = bool(np.isfinite(gyr_raw).all() and np.abs(gyr_raw).max() > 0)
        marked = np.flatnonzero(np.nan_to_num(data[:, 11]) > 0)
        if len(marked) == 0:
            raise ValueError("no fall indicator")
        lo, hi = max(marked[0] - int(2 * rate), 0), min(marked[0] + int(3 * rate), len(data))
        peak = lo + int(np.argmax(np.linalg.norm(acc_raw[lo:hi], axis=1)))
        acc = to_canonical(resample_uniform_nominal(acc_raw, rate), ROTATION)
        gyr = to_canonical(resample_uniform_nominal(gyr_raw, rate), ROTATION) * config.DEG_TO_RAD if has_gyro else None
        direction = parse_fall_description(str(meta["Reported fall direction"]).replace("Side", "lateral "))["fall_direction"]
        clip = "clips at +-2 g" if np.abs(acc_raw).max() < 20.5 else ""
        return [
            Record(
                acc=acc, gyr=gyr, source_rate_hz=rate, placement="lower back L5",
                fall_direction=direction, fall_mechanism="unspecified",
                impact_time_s=float(t[peak]), impact_source="svm_peak_near_annotation",
                usable="real_fall_test",
                notes="; ".join(x for x in ("gyroscope present" if has_gyro else "no gyroscope", clip) if x),
                **common,
            )
        ]
