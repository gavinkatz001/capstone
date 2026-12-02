"""SFU-IMU (Aziz et al. 2017): APDM Opal sensors, 128 Hz, SI units. Waist sensor used.

10 healthy young adults (22-32 y). Falls were performed on a 30 cm mattress and subjects were
shown videos of real older-adult falls and told to imitate them; ADLs and near falls were
performed "as if frailer older adults". Folders: ADLs / Falls / Near_Falls.
The waist X axis points DOWN when upright (reads -g), so up = -X.
Scenario codes (AS, DS, slip, trip, ITCS, ...) are not decoded in the dataset README; only
slip and trip are recognised here.
"""

from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from ..core import Record, resample_uniform_nominal, rotation_to_y_up, safe_id, to_canonical

RATE = 128.0
ROTATION = rotation_to_y_up(up_axis=0, up_sign=-1)
PATH = re.compile(r"^IMU Dataset/sub(\d+)/(ADLs|Falls|Near_Falls)/([A-Z]+)_([A-Za-z]+)_trial(\d+)\.xlsx$")
LABELS = {"ADLs": "adl", "Falls": "fall", "Near_Falls": "near_fall"}


class SFUIMU:
    name = "sfu"
    archive = "SFU-IMU Dataset.zip"

    def list_items(self, zf):
        return [{"path": n} for n in zf.namelist() if PATH.match(n)]

    def load(self, zf, item):
        subject, folder, prefix, scenario, trial = PATH.match(item["path"]).groups()
        df = pd.read_excel(io.BytesIO(zf.read(item["path"])), engine="calamine")
        acc_cols = [f"waist Acceleration {a} (m/s^2)" for a in "XYZ"]
        gyr_cols = [f"waist Angular Velocity {a} (rad/s)" for a in "XYZ"]
        acc = to_canonical(resample_uniform_nominal(df[acc_cols].to_numpy(float), RATE), ROTATION)
        gyr = to_canonical(resample_uniform_nominal(df[gyr_cols].to_numpy(float), RATE), ROTATION)
        label = LABELS[folder]
        mechanism = "slip" if scenario == "slip" else "trip" if scenario == "trip" else "unspecified"
        return [
            Record(
                record_id=safe_id("sfu", f"sub{subject}", folder, prefix, scenario, f"trial{trial}"),
                dataset="sfu",
                subject=f"sfu:sub{subject}",
                age_group="young",
                acc=acc,
                gyr=gyr,
                source_rate_hz=RATE,
                placement="waist",
                label=label,
                activity_code=scenario,
                activity_desc=f"{folder} scenario {scenario}",
                fall_direction="unspecified" if label == "fall" else "",
                fall_mechanism=mechanism if label == "fall" else "",
                notes="mattress falls; imitation of older-adult fall videos" if label == "fall" else "",
            )
        ]
