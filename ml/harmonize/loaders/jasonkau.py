"""jasonkau fall-detection-dataset-IMU (GitHub, MIT): LSM6DSO, 100 Hz, one spreadsheet per activity.

The README says m/s^2, but the data contradict it: a still sensor reads ~1000 on the vertical
axis (so milli-g), and the Y axis is vertical (+Y up). The gyroscope unit is not documented;
deg/s is ASSUMED. Spreadsheets have no header row. Each file is one long unsegmented session
(several repetitions of the same movement), with no subject, age or placement information.
Records are therefore kept as whole sessions and marked unusable for training by default.
Columns: index, accel SVM, accel X/Y/Z, gyro X/Y/Z, gyro SVM, inclination X/Y/Z.
"""

from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from .. import config
from ..core import Record, resample_uniform_nominal, rotation_to_y_up, safe_id, to_canonical

RATE = 100.0
ROTATION = rotation_to_y_up(up_axis=1, up_sign=+1)
PATH = re.compile(r"^.*/(Daily Activities|Fall Events)/(\d+)\.(.+)\.xlsx$")


class JasonKau:
    name = "jasonkau"
    archive = "jasonkau-gh-fall-detection-dataset-IMU-main.zip"

    def list_items(self, zf):
        return [{"path": n} for n in zf.namelist() if PATH.match(n)]

    def load(self, zf, item):
        folder, number, title = PATH.match(item["path"]).groups()
        df = pd.read_excel(io.BytesIO(zf.read(item["path"])), engine="calamine", header=None)
        data = df.iloc[:, :12].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(float)
        acc_g = data[:, 2:5] / 1000.0
        gyr_dps = data[:, 5:8]
        acc = to_canonical(resample_uniform_nominal(acc_g, RATE), ROTATION) * config.STANDARD_GRAVITY
        gyr = to_canonical(resample_uniform_nominal(gyr_dps, RATE), ROTATION) * config.DEG_TO_RAD
        is_fall = folder == "Fall Events"
        return [
            Record(
                record_id=safe_id("jasonkau", folder.split()[0], number, title),
                dataset="jasonkau",
                subject="jasonkau:unknown",
                age_group="unknown",
                acc=acc, gyr=gyr, source_rate_hz=RATE,
                placement="unknown",
                label="fall" if is_fall else "adl",
                activity_code=number, activity_desc=title,
                usable="unsegmented_session_unknown_placement",
                notes="whole session with repeated events; mg inferred from data; gyro unit assumed",
            )
        ]
