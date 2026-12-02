# Fall detection ML: checkpoint, 29 November 2026

Technical and executive reference for an engineer or agent continuing this work. It records what was built, why, what the results were, and what is still unverified. Paths are relative to the repository root unless noted. FARSEEING information appears here only in aggregate (see [section 11](#11-data-access-and-compliance)).

**Read [section 3.3](#33-traps-before-you-run-anything) before running any command.** Several script defaults still point at the superseded v1 split.

---

## 1. Executive overview

**Goal.** A waist-worn fall detector with alerts for long-term-care residents. Project targets: sensitivity above 95%, false-positive rate below 10%, detection latency under 5 s.

**State.** A reproducible pipeline exists, from raw dataset archives through a harmonized corpus, locked subject-wise splits, shared evaluation code and threshold baselines to a small 1-D CNN. Training runs locally on CPU. **Nothing in `ml/detect`, `ml/harmonize`, `ml/splits`, `ml/tests` or `ml/scripts/inventory_datasets.py` was committed to git when this was written.**

**History in brief.** A first corpus ("v1") and its experiments were completed. KFall and a FARSEEING sample then arrived, so the corpus was rebuilt from the raw archives ("v2"), with a new split and retraining. **v2 is current.** A later fix to the handling of recordings shorter than one window was applied and all v2 models were re-evaluated without retraining ([section 7.5](#75-short-recording-fix)). **All v2 numbers below are post-fix**, from `ml/outputs/v2_shortfix/`.

Where this document and the code or result files disagree, the code and result files are authoritative.

**Current headline (v2 baseline CNN, 5 seeds, threshold chosen on validation only)**

| Test | Result |
|---|---|
| Real falls (FARSEEING, 15 falls, 8 people, never trained or tuned on) | 14.0/15 on average (13 to 15) |
| False alarms on that real wear (4.9 h) | 1.34/h overall; 0.16/h before the fall (2.5 h), 2.54/h after it (2.4 h) |
| Held-out dataset (SFU-IMU, 210 falls) | 99.9% sensitivity; **25.3% of non-fall trials raise an alert** |
| Field wear (construction workers, 54.9 h, assumed fall-free) | 6.3 false alarms/h |
| Elderly non-fall trials (38 people) | 5.1% raise an alert |
| Validation (unseen subjects, scripted data) | 99.7% sensitivity, 6.4% trial false-positive rate |

**What can and cannot be claimed**
- Detection on scripted falls is very high and stable across seeds.
- The real-fall result is encouraging but **does not demonstrate the 95% target**. For a single 14/15 result, the 95% Wilson interval is about 70% to 99%. Falls cluster within people (so true uncertainty is wider), and this is a published example set that may not be representative.
- **False alarms are the main unsolved problem.** If 1.3/h held all day, that is about 32 alerts per day. This is an extrapolation from a few hours.
- Elderly *fall* results on scripted data (75 falls) come from **one person**, SisFall SE06, a judo expert. Treat them as nearly uninformative about elderly falls.
- No model has been run on the physical device or on data recorded by it.

**Suggested wording for deliverables:** *A model trained on public simulated falls, adapted with augmentation, and evaluated on unseen subjects, a held-out dataset, elderly daily activities and a very small set of real falls. Real-world sensitivity and false-alarm rate in long-term-care residents remain unproven.*

---

## 2. Project context and foundational decisions

### 2.1 Research basis
A literature report preceded this work: `docs/4A/Young simulated falls versus elderly falls for wearable fall detection.docx`. Its conclusion was "Case 2": young simulated falls differ substantially from real elderly falls (high confidence), so train on public young data and adapt. A later review of that report found that its citations and DOIs had not been verified against the papers, one dataset link pointed to the wrong paper, some references lacked full details, and its augmentation ranges were its own estimates. **Verify before quoting it in any deliverable.**

Takeaways as the report states them (**unverified**):
- Young and elderly falls share the broad sequence (loss of balance, descent, impact, lying still), but most measurable details differ.
- Published algorithms tested on real falls (Bagalà et al.) averaged about 57% sensitivity, with 3 to 85 false alarms per day.
- Real older-adult falls: pelvis impact velocity about 16% lower (one study of 25 falls); mostly backward (about 67%); incorrect weight shift (about 41%) and trips (about 21%) dominate, slips are about 3%; arm bracing, stepping and multiple impacts are common.
- No single scaling factor converts young data into elderly data.
- Its 1.0-1.2× time-stretch and 0.8-1.0× amplitude ranges are the report's own estimates.

The team decision: pretraining on young-person public data plus the adaptation strategy is acceptable for first results, with limitations stated and improvements deferred to the term after the new year.

### 2.2 Adaptation strategy: planned versus implemented

| Planned | Status |
|---|---|
| Pretrain on several young simulated datasets | Done |
| Elderly daily activities (ADL) as hard negatives | Done as the optional `half_train` split; no reliable gain yet |
| Time stretch up to 20%, amplitude reduction 0 to 20%, orientation rotation (plan: 15 to 45°) | Done; tilt is uniform from 0 to 30° plus random yaw |
| Multi-stage detection (impact, posture, inactivity) | Only as a threshold **baseline**. The CNN is a single stage |
| Small classifier, waist or lower-back sensor | Done |
| Validate by holding out whole subjects and whole datasets | Done (one held-out dataset; no leave-one-dataset-out) |
| Report false alarms per hour or day | Per hour done; per day not reported by the code |
| Reweight by real-world fall mechanism or direction | **Not done** (labels exist for it, with caveats) |
| Benchmark against published elderly kinematics to estimate the residual gap | **Not done** |
| Personalization, anomaly detection, fine-tuning on elderly data | **Not done** |

### 2.3 Target device

| Item | Decision |
|---|---|
| Board | Seeed XIAO nRF52840 **Sense** (not Sense Plus), onboard LSM6DS3TR-C |
| Ranges | Accelerometer ±16 g, gyroscope ±2000 °/s |
| Rate | 104 Hz on device, downsampled to **50 Hz** for the model |
| Placement | Side of waist. Y-up is **assumed** and not confirmed |
| Barometer | Dropped |
| Where the model runs | Remote gateway, over BLE (1 to 2 s transmission interval) |

50 Hz was chosen so more public data could be used; it is engineering judgment. The planned check (train SisFall at 50 Hz and at 100 Hz and compare) **has not been run**.

---

## 3. Repository map and how to run

### 3.1 Layout

| Path | Contents |
|---|---|
| `ml/harmonize/` | Raw archives to the canonical corpus. `build.py`, `core.py` (rotation, resampling, `Record`), `config.py`, `labels.py`, `loaders/<dataset>.py` |
| `ml/detect/` | `config.py` (window and evaluation constants), `windows.py`, `splits.py`, `corpus.py`, `evaluate.py`, `baseline.py`, `augment.py`, `dataset.py`, `model.py`, `train.py`, `run_training.py`, `reevaluate.py` |
| `ml/splits/` | Locked splits and parameter/checksum JSON. **Current: `split_v2.csv`, `split_v2_halftrain.csv`** |
| `ml/tests/` | `test_detect.py`, `test_train_pipeline.py` (18 tests, passing at last run, synthetic data only) |
| `ml/scripts/inventory_datasets.py` | Lists archive contents without extracting |
| `ml/data/processed/harmonized/` | **v2 corpus** (git-ignored) |
| `ml/data/processed/harmonized_v1/` | v1 corpus (git-ignored) |
| `ml/outputs/v2/` | v2 baseline report, `run_all.sh`, `seeds/{base,half,nogyro}_s{0..4}/` (report, history, checkpoint, `real_falls.json`) |
| `ml/outputs/v2_shortfix/` | **Current numbers:** corrected baseline report, `metrics.csv` and `real_falls.csv` for all 15 saved models. `ml/outputs/v2/` holds the checkpoints and the pre-fix reports |
| `ml/outputs/v1/` | All v1 reports and logs (pre-fix, never re-evaluated) |
| `C:\Uni Stuff\CAPSTONE\datasets\` | Raw archives, outside the repo. Read only; never extracted or modified. KFall is in the `KFall\` subfolder |

**Legacy, do not build on:** `ml/falldet/`, `ml/notebooks/` (including `multisource_loaders.py`), `ml/scripts/train.py`, `ml/scripts/download_data.py`, `ml/configs/`, `ml/pyproject.toml`, `ml/README.md`, `ml/DATA_SOURCE_PLAN.md`, and the loose files in `ml/outputs/` such as `best.pt` and `last.pt`. The user asked to ignore the earlier preliminary work and start from scratch.

`ml/outputs/` and `ml/data/` are git-ignored, so **results, checkpoints and the corpus exist only on this machine**. The key numbers are copied into this document.

### 3.2 Environment and commands
Windows 11, 16 logical CPUs, no GPU used. `ml/.venv`: Python 3.12.6, torch 2.11.0 (CPU), numpy 2.4.4, pandas 3.0.2, scipy 1.17.1, plus `python-calamine`, `h5py` 3.16.0, `openpyxl`, `pyarrow`, `pypdf`, `pytest`. `ml/harmonize/requirements.txt` covers the harmonizer only (**torch and pytest are not listed**).

Run from `ml/`:

```bash
.venv/Scripts/python -m harmonize.build --datasets "C:/Uni Stuff/CAPSTONE/datasets" --out data/processed/harmonized --workers 6
.venv/Scripts/python -m detect.splits   --elderly-policy eval_only  --out splits/<new_name>.csv      # see 3.3
.venv/Scripts/python -m detect.baseline --splits splits/split_v2.csv --out outputs/<new_dir>/baseline_report.txt
.venv/Scripts/python -m detect.reevaluate --runs outputs/v2/seeds --out outputs/<new_dir>           # saved models, no retraining
.venv/Scripts/python -m detect.run_training --splits splits/split_v2.csv --seed 0 --out outputs/<run_name>
#   flags: --no-gyro --no-smartfall-falls --older-negative-weight N --skip-field --epochs N
.venv/Scripts/python -m pytest tests/test_detect.py tests/test_train_pipeline.py
```

On this machine, a full corpus build took roughly 10 minutes and an awake training-plus-evaluation run roughly 8 minutes on v2 (about 5 on v1).

### 3.3 Traps before you run anything
- **Stale defaults.** `detect.splits` writes to `splits/split_v1.csv` by default, so a bare run **overwrites the v1 locked split** using the current corpus. `detect.baseline`, `detect.run_training` and `TrainConfig` also default to `split_v1.csv`, which excludes KFall and FARSEEING (records absent from a split are silently dropped). `run_training` defaults to `--out outputs/cnn_run1`. **Always pass `--splits` and `--out`.**
- `ml/detect/README.md` still shows v1 commands and a v1 Colab snippet.
- `outputs/v2/run_all.sh` reruns all 15 jobs from the start and overwrites results.
- `harmonize.build --only <names>` merges into the existing manifest only when `--limit` is not set and the list is not the full default set. With `--limit`, use a scratch `--out`.
- **The laptop's standby pauses training** (one epoch took 1,524 s instead of about 24 s). Set sleep to "never" while plugged in for long runs. Completed runs persist; there is no mid-run resume.
- Keep `num_workers=0`; otherwise augmentation random draws are duplicated across workers.
- `train.py` emits a harmless PyTorch warning from `float(loss)`.

---

## 4. Data

### 4.1 Disposition of every source

| Source | Corpus use | Reason or note |
|---|---|---|
| SisFall | Used | Waist, 200 Hz. Includes elderly | 
| FallAllD (`fallAID.zip`) | Used, waist device only | 238 Hz |
| SFU-IMU | Used, **held out as test dataset** | 128 Hz, waist sensor |
| SmartFallMM | Used where rate permits | Hip sensor. Includes elderly ADL |
| UniVrFall, laboratory | Used | Was not in the original dataset list. Included by the assistant and flagged to the user, who later gave direction on how to use its field data. **No explicit approval of its inclusion is on record** (an earlier reading of a user reply as approval was mistaken; that reply concerned unconfirmed elderly participants) |
| UniVrFall, on-field | False-alarm benchmark only | No labels |
| KFall (added in v2) | Used for train and validation | Two archives: sensor data and labels |
| FARSEEING sample (added in v2) | **Real-fall test only** | Access terms apply |
| jasonkau | Converted, excluded by default | Unsegmented sessions; no subject or placement information |
| HAR-UP, ScienceDirect (UNIVPM) | Not converted | About 18 to 20 Hz and 33 Hz; these have been omitted as a result |

### 4.2 Canonical format (every record)
- **Units:** acceleration m/s² (g = 9.80665), angular rate rad/s (SI units at the user's request).
- **Rate:** 50 Hz. Sources below 45 Hz are never upsampled; they are excluded.
- **Axes:** +Y up when upright (gravity reads about +9.81 on Y). X and Z are horizontal with **arbitrary yaw that differs between datasets**.
- **Rotation:** always a proper rotation (det +1), applied identically to accelerometer and gyroscope. For raw up-axis `u` and sign `s`: `ey = s·e[u]`, `ex = e[(u+1) % 3]`, `ez = ex × ey`.
- **Resampling, regular nominal rate:** exact polyphase (`scipy.signal.resample_poly`): SisFall, FallAllD, SFU, KFall, FARSEEING, jasonkau.
- **Resampling, timestamped** (SmartFallMM, UniVrFall): rate = 1 / median sample interval; duplicate timestamps collapsed; for each stream keep the longest run without a gap over 0.5 s; interpolate to uniform; 4th-order Butterworth 20 Hz zero-phase low-pass (**applied only if the source rate is above 50 Hz and the run has at least 40 samples**); interpolate to a shared 50 Hz grid. A secondary stream (gyroscope) that is low-rate or does not overlap is dropped and the accelerometer kept. UniVrFall field files are also split at gaps over 1 s.
- **Storage:** `<dataset>/<record_id>.npz` (`acc` float32 n×3, optional `gyr`), plus `manifest.csv` (one row per record: subject, age group, label, fall direction, mechanism, context, onset and impact time, impact source, orientation, `usable`, notes), `qc_report.txt` and `errors.csv`. Skipped records have an audit row with no signal file.

**`usable` values:** `yes`, `real_fall_test`, `field_fp_benchmark`, `rate_below_50hz (...)`, `thigh_20hz`, `fall_task_without_label`, `unsegmented_session_unknown_placement`.

### 4.3 Per-dataset conversion rules

| Dataset | Raw format and conversion | Up axis | Labels and impact time |
|---|---|---|---|
| SisFall | `;`-terminated counts. ADXL345 columns 1-3: `×32/2^13` g. ITG3200 columns 4-6: `×4000/2^16` °/s. The MMA8451Q columns are unused | −Y | From file code (D = ADL, F = fall). Descriptions and ages parsed from README. Impact = acceleration peak |
| FallAllD | One `.dat` per sensor, counts. Accel 0.244 mg/LSB (±8 g), gyro 70 mdps/LSB | +X | A001-A044 ADL, A101-A135 fall. Names and mechanisms are not in the archive. Impact = peak |
| SFU-IMU | `.xlsx`, already m/s² and rad/s, waist columns | −X | Folder: ADLs, Falls, Near_Falls → `adl`, `fall`, `near_fall`. Only `slip` and `trip` scenario codes decoded. Impact = peak |
| SmartFallMM | `meta_hip` CSVs, g and °/s. Two timestamp formats (epoch ms; local ISO string, treated as UTC−5). If the two clocks still differ by over 10 s, streams are aligned on file start | ±X, **sign inferred per record** from the first 2 s | Activity 1-9 ADL, 10-14 fall. Impact = peak |
| UniVrFall lab | CSV, mg and mdps. Rate from timestamps | +X | Fall if listed in the subject's label sheet (annotated onset and impact frames). Unlisted files with fall task ids 20-34 or 37-42 are excluded. ADL task ids are not comparable between subjects |
| UniVrFall field | Same units, long continuous files | +X | `unlabeled` |
| KFall | CSV, g and °/s, exactly 100 Hz | −Y | Label sheets have merged cells (forward-filled), annotated onset and impact frames. Task ids 20-34 = F01-F15 |
| FARSEEING | `.mat` (v7.3 and older), shape 12×n: time, absolute time, acc, gyro, mag, fall indicator. 20-minute windows with the fall marked at 600 s. **Acc is m/s²** (the sheet says g). Gyro °/s | +Z | Impact = acceleration peak from −2 s to +3 s around the indicator. No onset |
| jasonkau | `.xlsx`. Data are milli-g (README says m/s²); gyro unit assumed °/s | +Y | One session per file |

**KFall and FARSEEING went through the same harmonization, windowing and evaluation as everything else.** Only the differences are listed here:
- KFall labels were checked: every label has a file, no fall-task file lacks a label, annotated impact matches the acceleration peak (median offset 0.00 s on a sample), and gravity reads −1 g on Y.
- KFall and UniVrFall share file naming, sheet layout and task wording. No moving 30-sample magnitude segment is shared (tolerance up to 0.05 g), and gyro quantization and axes differ, so they are treated as independent. This check would not detect a resampled and reprocessed copy.
- FARSEEING +Z-up was determined from walking periods, then confirmed by canonical +Y gravity during movement. Records get neutral ids; ages, dates and free text are not copied (only a coarse age group and a fall-direction category).
- FARSEEING: 22 falls; **15 lower-back (L5) records from 8 people used** (7 with gyroscope, 8 without). The accelerometer-only devices clip at ±19.6 m/s² (±2 g); those with a gyroscope reach about ±6 g. The other 7 falls are 20 Hz thigh recordings and are excluded. Not all subjects are 60 or older.

### 4.4 Labels
- **Primary:** `fall`, `adl`, `near_fall`, `unlabeled`. Near-falls count as non-falls (hard negatives).
- **Age groups:** `young`, `older`, `adult_unspecified`, `unknown`. FallAllD is `adult_unspecified`. UniVrFall lab (ages 20-49 per its Zenodo page) and KFall (published description) are `young`.
- **Secondary, falls only:** direction, mechanism, context, parsed by keyword (`harmonize/labels.py`). Mechanism names follow the Robinovitch video categories where possible. **Mapping scripted protocols onto them is an inference** (sit-down and get-up falls → `incorrect_weight_shift`; fainting → `loss_of_consciousness`). For 4 UniVrFall subjects the sheet's F-numbering is offset relative to task ids, so check direction and mechanism text before relying on it. SisFall F07 and UniVrFall's "use of hands in a table" case resolve to `loss_of_consciousness`.

### 4.5 v2 corpus contents
16,335 manifest rows; 15,786 with `usable == yes`.

| Dataset | Subjects | ADL | Fall | Near-fall | Age group |
|---|---|---|---|---|---|
| SisFall | 38 | 1,814 + 893 elderly | 1,723 + 75 elderly | | young / older |
| FallAllD | 14 in waist data | 1,559 | 733 | | adult unspecified |
| SFU-IMU | 10 | 240 | 210 | 150 | young |
| SmartFallMM | 43 | 728 + 887 elderly | 474 (young only) | | young / older |
| UniVrFall lab | 29 | 651 | 574 | | young |
| KFall | 32 | 2,729 | 2,346 | | young |

Also: FARSEEING 15 real falls; UniVrFall field 18 files, 54.9 h.

Elderly with `usable == yes`: **38 people** (15 SisFall, 23 SmartFallMM). Elderly SisFall participants are 60 to 75; only SE06 performed falls. SmartFallMM "older" comes from its folder name.

Exclusions: SmartFallMM 487 rows below the rate limit (mainly 25 Hz young trials, S30-S39 prominent), jasonkau 13, FARSEEING thigh 7, UniVrFall unlabelled falls 9. SmartFallMM also had 37 load errors (29 too short, 5 non-overlapping, 3 unparseable). Of usable SmartFallMM records: 63% of elderly ones have a gyroscope; 264 were aligned on file start; 126 have ambiguous orientation; 127 note a timestamp gap. Subject S47 sits in the "older" folder with an ID far outside the rest; this was not investigated.

### 4.6 Data findings that shape design
- **SmartFallMM hip accelerometer saturates at about ±2 g per axis** (inferred from per-axis peaks clustering near 20 m/s²). The peak-only baseline detects none of its validation falls. Response agreed with the user: keep it mainly for elderly negatives, clip-augment other datasets at ±19.6 m/s², and keep an ablation switch for its falls.
- **UniVrFall documentation disagrees with its data.** Documented: 100 Hz, 42.64 h field. Timestamps: about 112 Hz lab, 106.7 Hz field, 54.9 h (rows at 100 Hz would be 58.5 h). **User decision: the data is the source of truth.** If 100 Hz were nonetheless right, UniVrFall time scales would be off by up to about 12%.
- UniVrFall placement (lower back, L1-L2) comes from Zenodo record 18346755. The field wearers are construction workers. **"Fall-free" is an assumption**; it was not verified and the files were not scanned.

---

## 5. Windowing, splits and evaluation (locked design)

All constants are in `ml/detect/config.py`. They are engineering choices, not published values. Changing any of them breaks comparability.

### 5.1 Windows
- 4.0 s (200 samples), 0.5 s stride.
- Fall event zone: annotated onset (otherwise impact − 1.5 s), forced to start at least 0.5 s before impact, up to impact + 3.0 s.
- **Positive:** impact at least 1.0 s from both window edges.
- **Ignored:** touches the event zone but is not positive (excluded from training and window metrics).
- **Negative:** everything else, including fall-record windows away from the event.
- **Recordings shorter than 4 s** (`windows.pad_short`) get exactly one window, padded **at the start**: acceleration holds the first sample, gyroscope is zero. Alert times, labels and durations use the real recording's time base, so the window ends where the recording ends. Such windows are never time-stretched. Padding at the end was rejected because it would add artificial post-impact stillness. **Any new code that slices signals using `window_starts` must pad first.**

### 5.2 Splits (`detect/splits.py`)

| Role | Meaning |
|---|---|
| `train`, `val` | Subject-wise, per dataset: subjects ordered by SHA-1 of `seed:subject`, first ceil(20%) to validation |
| `test_dataset` | **All of SFU-IMU** |
| `elderly_eval` | All `older` subjects outside the held-out dataset; never trained or tuned on (default policy) |
| `fp_benchmark` | UniVrFall field |
| `real_fall_test` | FARSEEING. **Cannot reach training or threshold selection under either policy** (unit-tested) |
| `excluded` | Everything else |

`half_train` policy: half of the elderly subjects per dataset (by hash order) move to `train`; the rest stay in `elderly_eval`. In v2 that is 7 SisFall and 11 SmartFallMM subjects to train, 8 and 12 evaluated. SE06 stays in evaluation.

Current files: `split_v2.csv` (SHA-256 `106aa45170b76151e7e6a0bb5deadb7b9753dee79af1b8fdd2e918cb13615d22`), `split_v2_halftrain.csv` (`131b6388ed068c68b26452a43a96aadbdbcd8588591cb1fd2361fde5d43d8074`). The checksum is recorded but **no code verifies it at load time**. v2 record counts: train 10,408 (11,252 with `half_train`), val 2,923, elderly_eval 1,855 (1,011), test 600, field 18, real 15.

SFU-IMU was chosen as the hold-out by the assistant (waist sensor; falls imitating older-adult videos, ADL and near-falls performed as if frail; mattress falls). The user accepted it **for now, to be revisited**.

### 5.3 Metrics (`detect/evaluate.py`)
A detector only has to give one score per window. An alert occurs when score ≥ threshold, **timestamped at the window end**; alerts within 10 s are merged.

| Metric | Definition |
|---|---|
| Sensitivity (event level) | Alert between event-zone start and impact + 5 s. Wilson 95% interval, which treats falls as independent |
| Latency | Alert time − impact time. Small negatives are possible. **Excludes BLE and inference delay** |
| Trial false-positive rate | Share of non-fall records with at least one alert. This is our operational reading of the "<10% false positive rate" target |
| False alarms per hour | Alerts on non-fall records, plus alerts in fall records before the zone or after impact + 15 s, divided by that time |
| Negative-window false-positive rate | Share of negative windows at or above threshold |
| `real_fall_breakdown` | For FARSEEING: detections split by gyroscope, alarms per hour before and after the fall |

**Merging caveat:** merging runs over the whole recording before events are matched, so a false alert up to 10 s before the event zone can absorb the real alert and score the fall as missed. This is conservative; how often it happens has not been measured.

Reading cautions: trial false-positive rate is meaningless for the field set (each trial lasts hours) and undefined for FARSEEING (no non-fall records). Per-hour rates from short scripted trials are not comparable with continuous wear. The report's `ALL` and `older (all datasets)` rows mix roles (in v2 the latter includes real falls); **do not quote them**.

---

## 6. Models

### 6.1 Threshold baselines (`detect/baseline.py`)
- **`impact_only`:** window peak acceleration magnitude.
- **`impact_posture`:** the same peak, kept only if gravity tilts ≥ 45° (mean over −0.5 to −0.1 s versus +1.0 to +1.5 s around the peak) and the magnitude standard deviation in the post interval is ≤ 2.0 m/s². The peak must lie in the first 2.5 s of the window. Tilt and stillness values were fixed, not tuned.
- Threshold sweep: 12.5 to 80 m/s² in steps of 2.5.

**Threshold rule (baselines and CNN):** on `val` only, take the highest sensitivity with trial false-positive rate ≤ 10%; ties go to the lowest threshold; if none qualifies, take the lowest false-positive rate. The threshold is then fixed for all other roles.

### 6.2 CNN input and augmentation
**Input** (200×7, float32): acceleration in g (3); gyroscope in rad/s ÷ 5 (3), zeros if absent or `--no-gyro`; acceleration magnitude in g minus 1 (1).

**Augmentation** (`AugmentConfig`, training only):

| Operation | Setting |
|---|---|
| Time stretch | p 0.5, factor 0.8 to 1.2; kept only if the window label is unchanged |
| Amplitude | p 0.5, factor 0.8 to 1.0 on deviation from the window-mean acceleration; same factor on gyroscope |
| Rotation | Always: tilt uniform 0 to 30° about a random horizontal axis, then uniform yaw |
| Clipping | p 0.2, ±19.6 m/s² per axis; never on SmartFallMM windows |
| Noise | σ 0.05 m/s², 0.01 rad/s |
| Gyroscope dropout | p 0.1 |

Augmentation order is stretch, amplitude, rotation, clipping, noise. Clipping happens **after** rotation, whereas a real sensor clips in its own axes. **No ablation isolates any augmentation.**

### 6.3 Architecture and training
- **`FallCNN`:** four blocks of Conv1d → BatchNorm → ReLU → MaxPool(2), with channels 16, 32, 64, 64 and kernels 7, 5, 5, 3; mean and max global pooling concatenated; dropout 0.3; linear 128→32, ReLU, linear 32→1. **30,561 parameters** (earlier discussion said "about 40k"; the `model.py` docstring and `detect/README.md` still say so).
- AdamW (lr 1e-3, weight decay 1e-4), cosine schedule over 30 epochs, batch 256, plain BCE with logits.
- Each epoch: all positive windows plus 6× as many randomly drawn negatives. `older_negative_weight` only matters when elderly records are in training.
- Model selection: validation event-level sensitivity at the rule above (if no threshold is feasible, score = −false-positive rate). Only a strictly better score replaces the checkpoint. Patience 6.
- Probability grid 0.02 to 0.98 in steps of 0.02. Outputs are **not calibrated** because of the 6:1 sampling.
- A checkpoint stores weights, threshold and config. **Each model needs its own threshold.**
- v2 training windows **as the saved models were trained** (before the short-recording fix): 155,425 (16,710 positive); `half_train` 174,546 (same positives). v2 runs stopped after 8 to 18 epochs. At that time 198 non-fall and 21 fall training recordings (primary split) were too short to contribute, and epoch selection used the unfixed validation set. **A retrain with the current code will include them and will not reproduce the saved models.**

---

## 7. Results: v2 (current)

### 7.1 Baselines

| Detector (threshold) | Val | SFU-IMU | Elderly eval | Real falls | Field alarms/h |
|---|---|---|---|---|---|
| `impact_only` (40.0 m/s², 4.08 g) | sens 62.7%, trial FPR 7.5%, 22.4/h | sens 75.7%, FPR 2.3%, 4.1/h | sens 33.3%, FPR 1.6%, 13.5/h | 6/15, 0 alarms/h | 1.33 |
| `impact_posture` (17.5 m/s², 1.78 g) | sens 85.1%, trial FPR 8.0%, 16.8/h | sens 91.9%, FPR 16.4%, 29.5/h | sens 77.3%, FPR 4.0%, 9.8/h | 12/15, 1.42/h | 3.97 |

`impact_only` detects no SmartFallMM validation falls because of the ±2 g clipping. Median validation latency is about 0.3 s (`impact_only`) and 1.6 s (`impact_posture`).

### 7.2 CNN, mean ± standard deviation over seeds 0-4 (range)

| Metric | base | half_train | no gyroscope |
|---|---|---|---|
| Val sensitivity % | 99.67 ± 0.04 | 99.62 ± 0.05 | 99.70 ± 0.00 |
| Val trial FPR % (a selection constraint) | 6.39 ± 2.22 | 5.82 ± 2.86 | 5.82 ± 2.32 |
| Val alarms/h | 13.9 ± 4.9 | 12.8 ± 6.2 | 12.6 ± 4.9 |
| SFU sensitivity % | 99.90 ± 0.21 | 99.81 ± 0.26 | 100 ± 0 |
| SFU trial FPR % | 25.3 ± 4.1 (19.2-30.5) | 25.1 ± 3.1 (20.5-27.4) | 30.1 ± 2.7 (26.2-32.8) |
| SFU alarms/h | 45.5 ± 7.4 | 45.1 ± 5.5 | 54.0 ± 4.8 |
| Elderly sensitivity % (SE06 only) | 99.7 ± 0.6 | 99.2 ± 0.7 | 98.9 ± 1.7 |
| Elderly trial FPR % | 5.1 ± 0.9 | 3.7 ± 2.3 * | 5.2 ± 0.7 |
| Elderly alarms/h | 15.0 ± 3.3 | 9.6 ± 5.8 * | 15.0 ± 3.1 |
| Field alarms/h | 6.27 ± 1.29 (4.65-7.82) | 6.40 ± 2.13 (4.59-9.64) | 5.74 ± 1.73 (3.83-7.91) |
| **Real falls detected (of 15)** | 14.0 ± 0.7 (13-15) | 14.6 ± 0.5 (14-15) | 14 in every seed |
| Real-wear alarms/h, overall | 1.34 ± 0.11 | 1.46 ± 0.26 | 1.42 ± 0.20 |
| Real-wear alarms/h, before / after fall | 0.16 / 2.54 | 0.16 / 2.79 | 0.32 / 2.54 |
| Median real-fall latency s | 0.38 ± 0.15 | 0.45 ± 0.01 | 0.23 ± 0.21 |

\* `half_train` is evaluated on a **different, smaller elderly set** (936 non-fall trials versus 1,780), so those two rows are not like-for-like.

**Validation by dataset** (base, seed 0 only, threshold 0.04)

| Subset | Falls | Sensitivity | Trial FPR | Alarms/h |
|---|---|---|---|---|
| FallAllD | 191 | 99.5% | 13.0% | 19.5 |
| KFall | 522 | 100% | 2.1% | 6.6 |
| SisFall | 375 | 100% | 9.1% | 13.8 |
| SmartFallMM | 101 | 96.0% | 0.6% | 4.5 |
| UniVrFall | 126 | 100% | 6.5% | 15.6 |

**Interpretation**
- `half_train` shows **no reliable benefit**.
- Removing the gyroscope worsens SFU false alarms (about +5 points) with similar real-fall detection. Keep the gyroscope for now.
- Base models detected all 8 accelerometer-only real falls in 4 of 5 seeds (7 of 8 in the other), despite ±2 g clipping. Most real misses were among the 7 with gyroscope data. **It has not been checked whether the same fall is missed each time.**
- On real wear, the CNN finds about 2 more falls than `impact_posture` at a similar alarm rate. With 15 falls this is not conclusive.
- On SFU and field data the CNN has **more** false alarms than `impact_posture` (roughly 25% versus 16% of SFU trials; 6.3 versus 4.0 per hour in the field) and higher sensitivity on SFU. **The two run at different operating points, so this does not rank them.** Compare full sensitivity versus false-alarm curves before concluding which is better.
- The higher alarm rate after real falls **may** reflect being helped up or device handling. This was not verified.

### 7.3 What changed from v1 to v2 (deltas only)
- **Added** KFall (train and val) and FARSEEING (new `real_fall_test` role, `real_fall_breakdown`, `kfall.py` and `farseeing.py` loaders, `h5py`).
- **Bug fixed:** 9 unlabelled UniVrFall falls had been training as ADL.
- For the seven datasets already in the v1 manifest (from six archives; UniVrFall lab and field are separate entries), sampled records (up to 60 each) are identical between corpora. Among records in both splits, the only role changes are those 9 (train → excluded).
- Positive training windows rose from 9,664 to 16,710.
- On unchanged test sets, v1 → v2 base (5 seeds, both **pre-fix** for a like comparison): SFU sensitivity 99.6 → 99.9%; SFU trial FPR 23.5 → 25.3%; field 5.3 → 6.3/h; elderly trial FPR 4.6 → 5.1%. All are within seed variation, so **KFall did not reduce false alarms**. v1 and v2 validation numbers are not comparable (different validation sets).

### 7.4 v1-only experiments (not repeated on v2)
These predate the short-recording fix and were not re-evaluated. Single seed each, so tentative. The v1 five-seed base range is given for scale.

| Ablation | Observation | v1 base range |
|---|---|---|
| Without SmartFallMM falls | SFU sensitivity 100%; elderly 22.6 alarms/h (possibly worse); field 7.7/h. Its validation set also lost those falls | elderly 8.3-14.6/h; field 3.7-6.6/h |
| Without gyroscope | Field 9.0/h. v2 five-seed results did **not** reproduce a field penalty | field 3.7-6.6/h |
| Elderly negative weight ×3, default split | **Meaningless:** no elderly data in training, so identical to base | |
| `half_train` + weight ×3 | No gain over `half_train`; 2 of 75 SE06 falls missed | |

**Retraction on record:** a single v1 seed suggested `half_train` was a clear gain (field 6.6 → 4.3/h). Five seeds (5.3 ± 1.4 versus 4.7 ± 0.5) did not support it, and v2 does not either.

**v1 error analysis (one model, SFU):** alerts on 41% of near-falls (61/150) and 16% of ADL (38/240). Most frequent scenario codes among false alarms: DSL 30, slip 18, ITRS 15, CS 11, trip 10, HB 7. Raising the threshold to 0.5 gave 8.7% trial FPR at 97.6% sensitivity, but that was **tuned on test data** and is not a result. This analysis has not been repeated on v2.

**Gyroscope alignment check (abandoned):** testing gyro axes against accelerometer axes using the gravity-derivative relation gave residuals too large to decide anything, and the script was deleted.

### 7.5 Short-recording fix
**Bug.** Recordings shorter than 4 s produced no windows, so they could never raise an alert. They still counted as fall events (always missed) or as non-fall trials without a false alarm, and their time counted toward false alarms per hour.

| Role | Affected non-fall recordings | Affected falls |
|---|---|---|
| Validation | 28 of 1,608 | 5 of 1,315 |
| Elderly evaluation (default split) | 155 of 1,780 (all SmartFallMM, 0.6 to 4.0 s, mostly picking up objects and drinking) | 0 of 75 |
| Training (default split) | 198 of 5,873 | 21 of 4,535 |
| SFU-IMU | 0 | 0 |
| FARSEEING, field | 0 | 0 |

**Fix.** Pad at the start (section 5.1). Five tests added. Fixed in `windows.py`, with matching changes in `evaluate.py`, `baseline.py`, `train.py` and `dataset.py`.

**Re-evaluation, no retraining** (`detect/reevaluate.py`):
- **Regression check:** at the original thresholds, 150 values across SFU-IMU, FARSEEING and field for the 15 models matched the pre-fix reports. The baselines' results on those sets are also unchanged.
- **Thresholds:** re-applying the selection rule to the corrected validation set changed **none** of the 15 CNN thresholds, or the two baseline thresholds.
- **CNN validation sensitivity** rose about 0.4 points (base 99.26 → 99.67%). All five base seeds detect all 5 short validation falls. Mean validation trial FPR moved by under 0.05 points in each of the three setups; the largest single-run change was +0.22 points (base seed 4).
- **CNN elderly trial FPR is unchanged (5.10%).** None of the five base models alerts on any of the 155 short elderly clips (maximum probability about 0.02). Base seed 4 alerts on 4 of the 28 short validation non-falls; seeds 0 to 3 on none.
- **Baselines:** `impact_only` elderly trial FPR 1.4 → 1.6% and 13.1 → 13.5/h; validation trial FPR 7.0 → 7.5%. `impact_posture` validation sensitivity 84.8 → 85.1%.

**Caveat:** a padded short clip is a weak test. It holds only a few seconds of real, mostly quiet movement after an artificially still history. If those 155 clips are instead **excluded** from the elderly denominator, the CNN base elderly trial FPR is about **5.6%** (computed from the pre-fix results). An earlier estimate that the fix would raise the rate to 5.6% assumed this exclusion; scoring the clips left it at 5.1%.

**Not done:** retraining with the short recordings, re-selecting epochs, and re-evaluating v1.

---

## 8. Unverified assumptions

| Assumption | Risk if wrong |
|---|---|
| Gyroscope axes match accelerometer axes in every dataset (SisFall uses separate chips; includes FARSEEING) | Gyro channels inconsistent across sources |
| FallAllD device D1 is the waist. The dataset page lists waist, wrist, neck without numbers; D2 behaves like the wrist. Override: env var `FALLALLD_WAIST_DEVICE` | A neck sensor used as waist |
| FallAllD gyro scale (datasheet). Accel scale was checked against 1 g | Gyro magnitude error |
| SmartFallMM gyro is °/s; vertical sign per record; UTC−5 local timestamps (only checked on a few spring 2023 files) | Unit, orientation or sync errors |
| SmartFallMM ±2 g saturation (inferred) | Wrong clipping rationale |
| UniVrFall field is fall-free; timestamp rate is correct | Field alarm rate wrong |
| FARSEEING impact = peak near the indicator; gyro is °/s | Latency and event matching shift |
| Device is mounted Y-up | Deployed input would be rotated |
| Fall-mechanism mapping | Any reweighting based on it |

---

## 9. Known gaps and technical debt
1. **Train/serve mismatch.** Harmonization uses non-causal filtering (zero-phase Butterworth, centred polyphase filters). The 104 → 50 Hz **causal** device or gateway resampler does not exist and its effect is untested.
2. **No deployment path:** no streaming inference, BLE integration, quantization or export. A BLE prototype exists in the repo's nRF52840 firmware work (`fw/`); it is not connected to the model and was not reviewed in this effort.
3. `DEVICE_UP_AXIS` in `harmonize/config.py` is **defined but used by no code**. The device-to-canonical mapping must be written.
4. No recordings from the team's own device.
5. **Unstable threshold rule.** v2 CNN thresholds ranged from **0.02 to 0.08** (v1 reached 0.20). **4 of the 15 v2 runs chose 0.02, the bottom of the grid**, so the grid may be truncating the choice. With validation sensitivity nearly flat, "highest sensitivity, then lowest threshold, FPR ≤ 10%" is decided by very few falls.
6. **Checkpoint selection saturates.** Validation sensitivity is flat after the first epochs and FPR is not a tie-break, so the saved epoch is weakly determined.
7. Wilson intervals ignore clustering by subject; no subject-level bootstrap.
8. FARSEEING results have now been viewed for 15 trained models (plus 2 baselines). **Selecting a model by them would end their value as an independent test.**
9. Only one held-out dataset; no leave-one-dataset-out.
10. Stale text and defaults (section 3.3, parameter count). No dependency lock file; the legacy `pyproject.toml` does not describe the new packages.
11. Tests cover windowing (including short recordings), metrics, baselines, splits, augmentation, sampling, short-record inference and a model forward/backward pass. **No tests cover the dataset loaders.**
12. **Dataset shortcuts are possible:** the model may learn dataset-specific sensor traits (clipping, noise, filtering) that correlate with how common falls are in each source. Not tested.
13. **Scripted-data optimism:** validation shares protocols with training, and KFall and UniVrFall (and in wording, SisFall) follow closely related protocols, so cross-subject and cross-dataset results among them may flatter the model.
14. **Impact times taken from acceleration peaks** (SisFall, FallAllD, SFU-IMU, SmartFallMM, FARSEEING) may mark the wrong bump, affecting positive-window labels and latency.

---

## 10. Standing user decisions and working preferences
- **Data over documentation** when they disagree.
- Use SI units.
- Omit HAR-UP and ScienceDirect; ignore the earlier preliminary ML work.
- Hold SFU-IMU out **for now** and come back to it.
- Training: the user first wanted code only (for Colab), then asked for local CPU training, ablations, seeds and the v2 retrain. Initially "do not run the script"; local runs were later explicitly authorized. **Ask before starting new long runs.** Colab remains an option.
- Writing the pipeline so it can be imported into a notebook is expected.
- The user accepted the 50 Hz model rate on condition that performance does not suffer much (the check is still pending), and asked for KFall/FARSEEING restarts "from the bottom up if needed".

**Engineering choices made by the assistant, open to revision:** the choice of SFU-IMU as hold-out; elderly evaluation-only as the default split; FARSEEING as test-only; the +Y-up canonical frame; all window, merge and deadline constants; the threshold rule; both baselines; the CNN and augmentation settings; comparing configurations over 5 seeds (run with the user's approval); start-padding for short recordings.

---

## 11. Data access and compliance
- **FARSEEING terms** (PDF inside the sample archive): access for the approved project team only, secure storage, no transfer to others, no attempts to link records, FARSEEING named and acknowledged in publications, and the data manager kept informed. Read the PDF for the exact wording. The FARSEEING contact offered the team an example set that had been available on the FARSEEING website; confirm with the provider which terms and approvals apply to it.
- **Safeguards:** neutral record ids; no ages, dates or free-text descriptions in the corpus; the corpus and outputs are git-ignored; a temporary copy of the PDF was deleted. `split_v2*.csv` (not ignored) contain only neutral FARSEEING ids, dataset, coarse age group, label and role. **Decide whether even those may be committed or shared.** Removing rows changes the file's recorded checksum.
- `manifest.csv` also has FARSEEING rows, and `real_falls.json`, `real_falls.csv`, `metrics.csv` and run reports hold derived results. Keep them local.
- Aggregate FARSEEING results appear in this document; include the required acknowledgement in anything published.
- **Open item:** during inspection, parts of the patient-level description sheet and PDF were printed into an AI assistant chat before the terms had been reviewed. **The team or supervisor needs to determine whether this is permitted and whether anyone must be told.** Do not repeat it, and do not paste per-patient content into chats or documents.
- Do not upload the FARSEEING zip or its harmonized folder to Colab, Drive or any third party until the terms are confirmed to allow it.
- **Broader FARSEEING access** is being prepared; the contact said it will not be available before spring (2027).
- **KFall** was obtained on request; **UniVrFall** is CC BY 4.0 per Zenodo; **jasonkau** is MIT; The SmartFallMM README says "all rights reserved" and asks for acknowledgement; the local copy's README also says it was forked, so confirm against the official repository. SFU-IMU asks for citation of Aziz et al. (2017). Terms for the other datasets, including KFall, have **not been reviewed**. Review all before publishing or redistributing.

---

## 12. Recommended next steps
These are recommendations; none are started.

1. **Close the FARSEEING compliance item**, including whether the split files may be committed.
2. **Then commit the code and splits**, and back up `outputs/v2/` and `outputs/v2_shortfix/`. Fix the stale v1 defaults and docstrings, and extend the probability grid below 0.02 (for example log-spaced).
3. **Attack false alarms without using FARSEEING for decisions:** repeat the error analysis on v2 (SFU near-falls and field triggers). Because SFU is the held-out test, using its errors to design training makes it a development set, so first decide on a replacement test (for example, rotate the hold-out). Obtain near-fall or other hard negatives that are in training; there are none today.
4. **Stabilise operating-point selection** (for example a validation false-alarms-per-hour budget, subject-level resampling or probability calibration) and report sensitivity/false-alarm curves.
5. **Try a second stage** after the CNN (posture change and inactivity), or alert debouncing; measure the latency cost.
6. **Build the causal device pipeline:** 104 → 50 Hz resampler, axis mapping, streaming inference. Confirm board orientation.
7. **Record data with the team's device** (ADL, and falls under an approved safety protocol) to measure domain shift and false alarms.
8. Run the pending checks: 50 versus 100 Hz on SisFall, augmentation ablations, v2 SmartFallMM-falls ablation, leave-one-dataset-out, then the SFU revisit with a fresh test set.
9. Verify the research report's citations; then consider mechanism and direction reweighting and an elderly-kinematics gap analysis.
10. **When broader FARSEEING access arrives:** freeze the model and threshold first, then evaluate once; separate any development subset **by subject** in advance.

### Quick start for the next person
1. Read sections 3.3, 5, 7.5, 8 and 11.
2. Run the tests (section 3.2). If `ml/data/processed/harmonized/` is missing, rebuild it from the raw archives.
3. Compare any new run with section 7.2 using **several seeds** and `split_v2.csv` (a retrain now includes short recordings, so retrain the baseline configuration too before attributing a difference to your change). Single-seed differences have already misled this project once.
