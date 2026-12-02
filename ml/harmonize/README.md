# harmonize: public fall datasets -> one corpus

Setup (from `ml/`): `python -m venv .venv`, then `.venv/Scripts/pip install -r harmonize/requirements.txt`.
Build: `.venv/Scripts/python -m harmonize.build --datasets "<folder with the zips>" --out data/processed/harmonized`
(`--only sisfall ...` to rebuild one dataset, `--limit 20` for a quick sample).

Every record is converted to **m/s², rad/s, 50 Hz, +Y up** (see `config.py`) and saved as
`<dataset>/<record_id>.npz` (`acc`, optional `gyr`). `manifest.csv` has one row per record
(subject, age group, label, fall direction/mechanism, impact time, usable flag, notes);
`qc_report.txt` summarises counts and sanity checks. Raw archives are only read.

Horizontal axes (X, Z) have an arbitrary yaw per dataset: use yaw-invariant features or random
yaw augmentation about Y. `usable != "yes"` rows are excluded by default (rate below 50 Hz,
unsegmented or unlabeled sessions); filter on that column when building training sets.

## Known assumptions (not verified against a paper or the original authors)

- FallAllD: device D1 = waist (dataset page lists waist, wrist, neck without numbering).
  Gyroscope scale is the datasheet value; accelerometer scale was confirmed from data.
- UniVrFall: where the dataset documentation and the data disagree, the DATA is treated as correct
  (project decision): rates are derived from the timestamps (~112 Hz lab, ~107 Hz field), so the field
  set is 54.9 h. Lower-back placement and ages 20-49 come from the Zenodo page. Field = false-alarm
  benchmark only, assumed fall-free (not independently verified).
- SmartFallMM: hip accelerometer saturates at about +-2 g per axis (per-axis peaks cluster at ~20 m/s^2
  in fall records), so impact magnitude is truncated and magnitude thresholds do not transfer from
  it; gyroscope assumed deg/s; vertical-axis sign inferred per record; young trials at
  25-32 Hz are excluded; many older trials have no gyroscope file.
- jasonkau: README says m/s² but data are milli-g; gyroscope unit assumed; unsegmented.
- Gyroscope axes are assumed to match the accelerometer axes in every dataset (SisFall uses two
  different chips). An attempt to verify this from the data was inconclusive.
- SFU-IMU and UniVrFall scenario codes are only partly documented.

## Added in corpus v2

- KFall: lower back, 100 Hz, up = -Y. Labels are complete (task ids 20-34 = F01-F15). No moving
  signal segment is shared with UniVrFall.
- FARSEEING example set: real falls, **evaluation only** (`real_fall_test`). Lower-back records only
  (15 falls, 8 people); 20 Hz thigh records excluded. Data are in m/s^2 (sheet says g), up = +Z
  (from walking periods); accelerometer-only devices clip at +-2 g. ACCESS TERMS: team only,
  secure storage, no redistribution, acknowledge FARSEEING. Do not commit it or copy it elsewhere
  without checking the terms.
- UniVrFall fix: 9 unlabelled fall-task files were previously counted as ADL; now excluded.

Use `splits/split_v2.csv` (or `split_v2_halftrain.csv`). Previous corpus and results are kept as
`data/processed/harmonized_v1` and `outputs/v1`.
