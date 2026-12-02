"""SisFall (Sucerquia et al. 2017): waist-worn, 200 Hz, raw ADC counts.

Accelerometer ADXL345 (columns 1-3): 13 bit, +-16 g.  Gyroscope ITG3200 (columns 4-6): 16 bit,
+-2000 deg/s.  Conversion from the dataset README: value = (2 * range / 2^bits) * counts.
The ADXL345 Y axis points DOWN when upright (reads -1 g), so up = -Y.
Elderly (SE, 60-75 y) did activities only, except SE06 who also did falls.
"""

from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from .. import config
from ..core import Record, resample_uniform_nominal, rotation_to_y_up, safe_id, to_canonical
from ..labels import parse_fall_description, parse_markdown_table_rows

RATE = 200.0
ACC_G_PER_COUNT = 2 * 16 / 2**13
GYR_DPS_PER_COUNT = 2 * 2000 / 2**16
ROTATION = rotation_to_y_up(up_axis=1, up_sign=-1)
PATH = re.compile(r"^SisFall_dataset/(S[AE]\d+)/([DF]\d+)_(S[AE]\d+)_R(\d+)\.txt$")


class SisFall:
    name = "sisfall"
    archive = "SisFall_dataset.zip"

    def __init__(self):
        self._tables = None

    def _read_tables(self, zf):
        if self._tables is None:
            readme = zf.read("SisFall_dataset/Readme.txt").decode("latin1")
            descriptions = {
                **parse_markdown_table_rows(readme, "D"),
                **parse_markdown_table_rows(readme, "F"),
            }
            ages = {}
            for line in readme.splitlines():
                match = re.match(r"\|\s*(S[AE]\d+)\s*\|\s*(\d+)\s*\|", line)
                if match:
                    ages[match.group(1)] = float(match.group(2))
            self._tables = (descriptions, ages)
        return self._tables

    def list_items(self, zf):
        return [{"path": n} for n in zf.namelist() if PATH.match(n)]

    def load(self, zf, item):
        descriptions, ages = self._read_tables(zf)
        subject, code, _, trial = PATH.match(item["path"]).groups()
        raw = zf.read(item["path"]).replace(b";", b"")
        data = pd.read_csv(io.BytesIO(raw), header=None, skipinitialspace=True, dtype=np.float64).to_numpy()
        if data.shape[1] != 9:
            raise ValueError(f"unexpected column count {data.shape[1]}")
        acc_g = data[:, 0:3] * ACC_G_PER_COUNT
        gyr_dps = data[:, 3:6] * GYR_DPS_PER_COUNT
        acc = to_canonical(resample_uniform_nominal(acc_g, RATE), ROTATION) * config.STANDARD_GRAVITY
        gyr = to_canonical(resample_uniform_nominal(gyr_dps, RATE), ROTATION) * config.DEG_TO_RAD
        description = descriptions.get(code, "")
        is_fall = code.startswith("F")
        extras = parse_fall_description(description) if is_fall else {}
        return [
            Record(
                record_id=safe_id("sisfall", subject, code, f"R{trial}"),
                dataset="sisfall",
                subject=f"sisfall:{subject}",
                age_group="older" if subject.startswith("SE") else "young",
                age=ages.get(subject, float("nan")),
                acc=acc,
                gyr=gyr,
                source_rate_hz=RATE,
                placement="waist",
                label="fall" if is_fall else "adl",
                activity_code=code,
                activity_desc=description,
                **extras,
            )
        ]
