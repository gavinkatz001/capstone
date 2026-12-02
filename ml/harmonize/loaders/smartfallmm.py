"""SmartFallMM (Texas State): Meta (MbientLab) hip sensor, accelerometer in g, gyroscope in deg/s.

Layout: data/<young|old>/<accelerometer|gyroscope>/meta_hip/S<subject>A<activity>T<trial>.csv
  * young files have 6 columns (epoch ms, ISO time, elapsed s, x, y, z)
  * many old files have 4 columns (datetime, x, y, z)
The README claims 50 Hz but timestamps show a substantial number of young trials at 25 Hz
(accelerometer) or ~32 Hz (gyroscope). Those cannot be resampled to 50 Hz and are marked
unusable (rate below 45 Hz), as is any trial whose rate cannot be established.
The sensor X axis is vertical but its sign differs between sessions, so the sign is inferred
per record from the first two seconds (orientation="inferred"; ambiguous ones are noted).
Falls (activities 10-14) exist for young participants only; older participants did ADLs only.
The gyroscope unit (deg/s) follows the MbientLab default and is not stated in the README.
"""

from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

from .. import config
from ..core import LowRateError, Record, resample_timed, rotation_to_y_up, safe_id, to_canonical

PATH = re.compile(r"^data/(young|old)/accelerometer/meta_hip/S(\d+)A(\d+)T(\d+)\.csv$")
ACTIVITIES = {
    1: "Drinking water", 2: "Pick up object", 3: "Put on / take off jacket", 4: "Stepping up",
    5: "Sweeping floor", 6: "Washing hands", 7: "Waving hand", 8: "TUG test / walking",
    9: "Sit / stand", 10: "Back fall", 11: "Front fall", 12: "Left fall", 13: "Right fall",
    14: "Rotate fall",
}
FALL_DIRECTION = {10: "backward", 11: "forward", 12: "lateral", 13: "lateral", 14: "rotational"}


CDT_TO_UTC_S = 5 * 3600  # ISO strings are Texas local time (CDT, UTC-5) in the 2023 sessions


def _read_stream(raw: bytes):
    """Return (t_seconds, xyz, kind). t is absolute (UTC epoch seconds) in both formats."""
    df = pd.read_csv(io.BytesIO(raw), header=None)
    values = df.iloc[:, -3:].to_numpy(float)
    first = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    if first.notna().all():
        return first.to_numpy(float) / 1000.0, values, "epoch"
    stamps = pd.to_datetime(df.iloc[:, 0])
    t = (stamps - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy() + CDT_TO_UTC_S
    return t, values, "datetime"


class SmartFallMM:
    name = "smartfallmm"
    archive = "SmartFallMM-Dataset.zip"

    def list_items(self, zf):
        items = []
        for n in zf.namelist():
            m = PATH.match(n)
            if m:
                items.append({"path": n, "group": m.group(1), "subject": m.group(2), "activity": int(m.group(3)), "trial": m.group(4)})
        return items

    def load(self, zf, item):
        group, activity = item["group"], item["activity"]
        acc_path = item["path"]
        gyr_path = acc_path.replace("/accelerometer/", "/gyroscope/")
        t_acc, acc_g, acc_kind = _read_stream(zf.read(acc_path))
        gyr_raw = None
        notes = []
        if gyr_path in zf.NameToInfo:
            t_gyr, gyr_dps, gyr_kind = _read_stream(zf.read(gyr_path))
            if abs(t_gyr[0] - t_acc[0]) > 10.0:
                # clocks disagree (timezone or format): align the starts of the two files
                t_gyr = t_gyr - t_gyr[0] + t_acc[0]
                notes.append("gyro/acc clocks disagree; aligned on file start")
            gyr_raw = (t_gyr, gyr_dps)
        # orientation: sign of the vertical (X) axis over the first two seconds
        head = acc_g[t_acc <= t_acc[0] + 2.0, 0]
        mean_x = float(np.mean(head))
        up_sign = 1 if mean_x >= 0 else -1
        rotation = rotation_to_y_up(up_axis=0, up_sign=up_sign)
        if abs(mean_x) < 0.5:
            notes.append(f"orientation ambiguous (mean x {mean_x:.2f} g in first 2 s)")

        usable = "yes"
        streams = [(t_acc, acc_g)] + ([gyr_raw] if gyr_raw else [])
        try:
            resampled, lowest, stream_notes = resample_timed(streams)
        except LowRateError as error:
            # keep a record of what was skipped so the audit is explicit
            return [
                Record(
                    record_id=safe_id("smartfallmm", group, f"S{item['subject']}", f"A{activity:02d}", f"T{item['trial']}"),
                    dataset="smartfallmm", subject=f"smartfallmm:{group}:S{item['subject']}",
                    age_group="older" if group == "old" else "young",
                    acc=np.zeros((0, 3)), gyr=None, source_rate_hz=float("nan"), placement="hip",
                    label="fall" if activity >= 10 else "adl", activity_code=f"A{activity:02d}",
                    activity_desc=ACTIVITIES.get(activity, ""), usable=f"rate_below_50hz ({error})",
                    extra={"skipped": True},
                )
            ]
        notes += stream_notes
        acc = to_canonical(resampled[0], rotation) * config.STANDARD_GRAVITY
        has_gyro = len(resampled) > 1
        gyr = to_canonical(resampled[1], rotation) * config.DEG_TO_RAD if has_gyro else None
        if not gyr_raw:
            notes.append("no gyroscope file")
        is_fall = activity >= 10
        return [
            Record(
                record_id=safe_id("smartfallmm", group, f"S{item['subject']}", f"A{activity:02d}", f"T{item['trial']}"),
                dataset="smartfallmm",
                subject=f"smartfallmm:{group}:S{item['subject']}",
                age_group="older" if group == "old" else "young",
                acc=acc,
                gyr=gyr,
                source_rate_hz=lowest,
                placement="hip",
                label="fall" if is_fall else "adl",
                activity_code=f"A{activity:02d}",
                activity_desc=ACTIVITIES.get(activity, ""),
                fall_direction=FALL_DIRECTION.get(activity, "") if is_fall else "",
                fall_mechanism="unspecified" if is_fall else "",
                orientation="inferred",
                usable=usable,
                notes="; ".join(notes),
            )
        ]
