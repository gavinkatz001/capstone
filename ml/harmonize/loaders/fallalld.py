"""FallAllD (Saleh et al.): waist, wrist and neck loggers, 238 Hz, raw counts, 20 s per trial.

File names: S<subject>_D<device>_A<activity>_T<trial>_<A|G|M|B>.dat (accelerometer, gyroscope,
magnetometer, barometer). Activities 001-044 are ADLs, 101-135 are falls.
Dataset page: accelerometer +-8 g, gyroscope +-2000 deg/s. Scale factors below follow the
sensor datasheet (LSM9DS1: 0.244 mg/LSB at +-8 g, 70 mdps/LSB at +-2000 dps); the accelerometer
scale was confirmed from the data (median SVM of a still, upright wearer is 1.0 g).
Only the waist device is used (see config.FALLALLD_WAIST_DEVICE). Upright gravity is on +X.
Subject ages are not published with the data, so age_group is "adult_unspecified".
"""

from __future__ import annotations

import io
import os
import re

import numpy as np

from .. import config
from ..core import Record, resample_uniform_nominal, rotation_to_y_up, safe_id, to_canonical

RATE = 238.0
ACC_G_PER_COUNT = 8.0 / 32768.0
GYR_DPS_PER_COUNT = 0.070
ROTATION = rotation_to_y_up(up_axis=0, up_sign=+1)
PATH = re.compile(r"^data/S(\d+)_D(\d)_A(\d+)_T(\d+)_A\.dat$")


class FallAllD:
    name = "fallalld"
    archive = "fallAID.zip"

    def list_items(self, zf):
        device = os.environ.get("FALLALLD_WAIST_DEVICE", config.FALLALLD_WAIST_DEVICE)
        items = []
        for n in zf.namelist():
            m = PATH.match(n)
            if m and m.group(2) == device:
                items.append({"path": n, "subject": m.group(1), "device": m.group(2), "activity": m.group(3), "trial": m.group(4)})
        return items

    def load(self, zf, item):
        base = item["path"][: -len("A.dat")]
        acc_raw = np.loadtxt(io.BytesIO(zf.read(base + "A.dat")), delimiter=",")
        gyr_raw = np.loadtxt(io.BytesIO(zf.read(base + "G.dat")), delimiter=",")
        n = min(len(acc_raw), len(gyr_raw))
        acc = to_canonical(resample_uniform_nominal(acc_raw[:n] * ACC_G_PER_COUNT, RATE), ROTATION) * config.STANDARD_GRAVITY
        gyr = to_canonical(resample_uniform_nominal(gyr_raw[:n] * GYR_DPS_PER_COUNT, RATE), ROTATION) * config.DEG_TO_RAD
        code = f"A{item['activity']}"
        is_fall = item["activity"].startswith("1")
        return [
            Record(
                record_id=safe_id("fallalld", f"S{item['subject']}", f"D{item['device']}", code, f"T{item['trial']}"),
                dataset="fallalld",
                subject=f"fallalld:S{item['subject']}",
                age_group="adult_unspecified",
                acc=acc,
                gyr=gyr,
                source_rate_hz=RATE,
                placement="waist",
                label="fall" if is_fall else "adl",
                activity_code=code,
                activity_desc="activity names are in the FallAllD paper, not in the archive",
                fall_direction="unspecified" if is_fall else "",
                fall_mechanism="unspecified" if is_fall else "",
                notes=f"device D{item['device']} assumed waist",
            )
        ]
