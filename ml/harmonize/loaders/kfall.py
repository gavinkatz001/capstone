"""KFall (Yu et al. 2021): lower-back sensor, 100 Hz, acceleration in g, gyroscope in deg/s.

Two archives in <datasets>/KFall/: sensor_data_new_2.zip (SA<nn>/S<nn>T<task>R<trial>.csv) and
label_data_new_2.zip (SA<nn>_label.xlsx: task code + task id, trial id, onset and impact
FrameCounter for FALL trials only; task cells are merged, hence the forward fill).

Checked against the data: every label has a file, task ids 20-34 are exactly fall types F01-F15 for
every subject and none lacks a label (so unlabelled files are ADLs), the rate is exactly 100 Hz,
the annotated impact frame coincides with the acceleration peak, and upright gravity reads -1 g on Y
(up = -Y). KFall shares file naming and task wording with UniVrFall, but no moving signal segment
is shared between them, so they are treated as independent recordings.
All participants are young adults (published description; no ages ship with the data).
"""

from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..core import Record, resample_uniform_nominal, rotation_to_y_up, safe_id, to_canonical
from ..labels import parse_fall_description

RATE = 100.0
ROTATION = rotation_to_y_up(up_axis=1, up_sign=-1)
PATH = re.compile(r"^(SA\d+)/S\d+T(\d+)R(\d+)\.csv$")
LABEL_ARCHIVE = "label_data_new_2.zip"
FALL_TASKS = range(20, 35)


class KFall:
    name = "kfall"
    archive = "KFall/sensor_data_new_2.zip"

    def __init__(self):
        self._labels = None

    def _label_table(self, zf):
        if self._labels is None:
            table = {}
            with zipfile.ZipFile(Path(zf.filename).with_name(LABEL_ARCHIVE)) as labels:
                for name in labels.namelist():
                    subject = re.search(r"(SA\d+)_label", name)[1]
                    sheet = pd.read_excel(io.BytesIO(labels.read(name)), engine="calamine", header=None).iloc[1:]
                    sheet[[0, 1]] = sheet[[0, 1]].ffill()
                    for _, row in sheet.iterrows():
                        task = int(re.search(r"\((\d+)\)", str(row[0]))[1])
                        table[(subject, task, int(row[2]))] = (str(row[0]).split()[0], str(row[1]), int(row[3]), int(row[4]))
            self._labels = table
        return self._labels

    def list_items(self, zf):
        return [{"path": n} for n in zf.namelist() if PATH.match(n)]

    def load(self, zf, item):
        subject, task, trial = PATH.match(item["path"]).groups()
        task, trial = int(task), int(trial)
        df = pd.read_csv(io.BytesIO(zf.read(item["path"])))
        acc_g = df[["AccX", "AccY", "AccZ"]].to_numpy(float)
        gyr_dps = df[["GyrX", "GyrY", "GyrZ"]].to_numpy(float)
        acc = to_canonical(resample_uniform_nominal(acc_g, RATE), ROTATION) * config.STANDARD_GRAVITY
        gyr = to_canonical(resample_uniform_nominal(gyr_dps, RATE), ROTATION) * config.DEG_TO_RAD
        row = self._label_table(zf).get((subject, task, trial))
        extras, onset, impact, source, usable = {}, float("nan"), float("nan"), "", "yes"
        code, description = f"T{task:02d}", ""
        label = "adl"
        if row:
            code, description, onset_frame, impact_frame = row
            frames = df["FrameCounter"].to_numpy()
            onset = float(np.searchsorted(frames, onset_frame) / RATE)
            impact = float(np.searchsorted(frames, impact_frame) / RATE)
            source, label = "annotated", "fall"
            extras = parse_fall_description(description)
        elif task in FALL_TASKS:
            label, usable = "unlabeled", "fall_task_without_label"
        return [
            Record(
                record_id=safe_id("kfall", subject, f"T{task:02d}", f"R{trial:02d}"),
                dataset="kfall", subject=f"kfall:{subject}", age_group="young",
                acc=acc, gyr=gyr, source_rate_hz=RATE, placement="lower back",
                label=label, activity_code=code, activity_desc=description,
                onset_time_s=onset, impact_time_s=impact, impact_source=source, usable=usable, **extras,
            )
        ]
