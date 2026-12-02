"""UniVrFall (laboratory trials and on-field recordings). Zenodo record 18346755 (CC BY 4.0).

Per the Zenodo documentation: IMU on the lower back (L1-L2), accelerometer in mg (LIS3DH, +-16 g),
gyroscope in mdps (LSM6DS3, +-2000 dps), documented as 100 Hz. 29 laboratory participants aged
20-49 (mean 23.6) performing 21 fall types (573 events) and ADLs; 10 construction workers wore the
sensor on site (Task 88, "On-field construction site activities", documented as 42.64 h).
Upright gravity is on +X.

Documentation vs data (project decision: the data is the source of truth): the timestamps imply ~112 Hz
in the lab files and ~106.7 Hz in the field files (constant across files), not the documented 100 Hz,
and the field rows add up to 54.9 h by timestamp, not the documented 42.64 h. The timestamp-derived
rate and duration are used throughout.

laboratory/sensors_data/SA<nn>/S<nn>T<task>R<trial>.csv  with  laboratory/labels_data/SA<nn>_label.xlsx
giving, for fall trials only, the task id, trial id and onset / impact FrameCounter values.
A trial is a fall iff it appears in its subject's label file; fall-task files (ids 20-34, 37-42)
without a label row are excluded. Task numbering differs per subject,
so ADL task codes are NOT comparable between subjects.

OnField/<date>/<date>_<id>.csv are long continuous recordings of construction workers. They carry
no per-event labels; the authors label them as workplace activity. They are kept as
label="unlabeled", usable="field_fp_benchmark": intended ONLY as a false-alarm-rate benchmark under
the assumption (not independently verified) that no confirmed falls are present, never for
training or for claims about senior-care performance. Vigorous construction work is not
representative of long-term-care movement. Split at timestamp gaps longer than one second.
"""

from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from .. import config
from ..core import Record, resample_timed, rotation_to_y_up, safe_id, to_canonical
from ..labels import parse_fall_description

ROTATION = rotation_to_y_up(up_axis=0, up_sign=+1)
LAB = re.compile(r"^UniVrFall_Dataset/laboratory/sensors_data/(SA\d+)/S(\d+)T(\d+)R(\d+)\.csv$")
FIELD = re.compile(r"^UniVrFall_Dataset/OnField/(\d+)/(\d+_\d+)\.csv$")
GAP_S = 1.0


def _to_canonical_si(acc_mg: np.ndarray, gyr_mdps: np.ndarray):
    acc = to_canonical(acc_mg / 1000.0, ROTATION) * config.STANDARD_GRAVITY
    gyr = to_canonical(gyr_mdps / 1000.0, ROTATION) * config.DEG_TO_RAD
    return acc, gyr


class UniVrFallLab:
    name = "univrfall_lab"
    archive = "UniVrFall_Dataset.zip"

    def __init__(self):
        self._labels = {}

    def _subject_labels(self, zf, subject):
        if subject not in self._labels:
            sheet = pd.read_excel(
                io.BytesIO(zf.read(f"UniVrFall_Dataset/laboratory/labels_data/{subject}_label.xlsx")),
                engine="calamine", header=None,
            ).iloc[1:]
            table = {}
            for _, row in sheet.iterrows():
                task_id = int(re.search(r"\((\d+)\)", str(row[0]))[1])
                table[(task_id, int(row[2]))] = (str(row[0]), str(row[1]), int(row[3]), int(row[4]))
            self._labels[subject] = table
        return self._labels[subject]

    def list_items(self, zf):
        items = []
        for n in zf.namelist():
            m = LAB.match(n)
            if m:
                items.append({"path": n, "subject": m.group(1), "task": int(m.group(3)), "trial": int(m.group(4))})
        return items

    def load(self, zf, item):
        subject, task, trial = item["subject"], item["task"], item["trial"]
        df = pd.read_csv(io.BytesIO(zf.read(item["path"])))
        df.columns = [c.strip() or "timestamp" for c in df.columns]
        frame = df["FrameCounter"].to_numpy(float)
        ts_ms = df.iloc[:, 0].to_numpy(float)
        rate = 1000.0 * (len(df) - 1) / (ts_ms[-1] - ts_ms[0])
        t = (frame - frame[0]) / rate
        acc_mg = df[["AccX", "AccY", "AccZ"]].to_numpy(float)
        gyr_mdps = df[["GyrX", "GyrY", "GyrZ"]].to_numpy(float)
        (acc_r, gyr_r), lowest, _ = resample_timed([(t, acc_mg), (t, gyr_mdps)])
        acc, gyr = _to_canonical_si(acc_r, gyr_r)

        label_row = self._subject_labels(zf, subject).get((task, trial))
        extras, onset, impact, source = {}, float("nan"), float("nan"), ""
        if label_row:
            code, description, onset_frame, impact_frame = label_row
            extras = parse_fall_description(description)
            onset = float((onset_frame - frame[0]) / rate)
            impact = float((impact_frame - frame[0]) / rate)
            source = "annotated"
        else:
            code, description = f"T{task}", ""
        # Task ids 35 and 36 are ADLs; 20-34 and 37-42 are fall tasks. A fall-task file without a
        # label row is an unannotated fall, not an ADL.
        unannotated_fall = label_row is None and (20 <= task <= 34 or 37 <= task <= 42)
        return [
            Record(
                record_id=safe_id("univr", subject, f"T{task:02d}", f"R{trial:02d}"),
                dataset="univrfall_lab",
                subject=f"univrfall:{subject}",
                age_group="young",
                acc=acc, gyr=gyr, source_rate_hz=rate,
                placement="lower back L1-L2",
                label="fall" if label_row else "unlabeled" if unannotated_fall else "adl",
                usable="fall_task_without_label" if unannotated_fall else "yes",
                activity_code=code, activity_desc=description,
                onset_time_s=onset, impact_time_s=impact, impact_source=source,
                notes="" if label_row else "ADL task ids are not comparable between subjects",
                **extras,
            )
        ]


class UniVrFallField:
    name = "univrfall_field"
    archive = "UniVrFall_Dataset.zip"

    def list_items(self, zf):
        return [{"path": n, "date": FIELD.match(n).group(1), "file": FIELD.match(n).group(2)} for n in zf.namelist() if FIELD.match(n)]

    def load(self, zf, item):
        df = pd.read_csv(
            io.BytesIO(zf.read(item["path"])),
            usecols=["timestamp", "accX", "accY", "accZ", "gyrX", "gyrY", "gyrZ"],
            dtype=np.float64,
        )
        t = df["timestamp"].to_numpy() / 1000.0
        breaks = np.flatnonzero(np.diff(t) > GAP_S) + 1
        records = []
        for k, (lo, hi) in enumerate(zip(np.r_[0, breaks], np.r_[breaks, len(df)])):
            seg = df.iloc[lo:hi]
            if len(seg) < 500:
                continue
            ts = t[lo:hi]
            acc_mg = seg[["accX", "accY", "accZ"]].to_numpy()
            gyr_mdps = seg[["gyrX", "gyrY", "gyrZ"]].to_numpy()
            (acc_r, gyr_r), lowest, _ = resample_timed([(ts, acc_mg), (ts, gyr_mdps)])
            acc, gyr = _to_canonical_si(acc_r, gyr_r)
            records.append(
                Record(
                    record_id=safe_id("univrfield", item["file"], f"seg{k:02d}"),
                    dataset="univrfall_field",
                    subject=f"univrfield:{item['file']}",
                    age_group="adult_unspecified",
                    acc=acc, gyr=gyr, source_rate_hz=lowest,
                    placement="lower back L1-L2",
                    label="unlabeled",
                    activity_code="field", activity_desc="continuous on-field recording, no labels",
                    usable="field_fp_benchmark",
                    notes="construction workers, Task 88; no fall labels (assumed fall-free); false-alarm benchmark only",
                )
            )
        return records
