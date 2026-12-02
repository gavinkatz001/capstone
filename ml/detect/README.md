# detect: windows, splits, evaluation, baselines (Step 4)

Run from `ml/` after building the harmonized corpus (see `harmonize/README.md`):

    .venv/Scripts/python -m detect.splits   --root data/processed/harmonized --out splits/split_v1.csv --holdout sfu
    .venv/Scripts/python -m detect.baseline --root data/processed/harmonized --splits splits/split_v1.csv
    .venv/Scripts/python -m pytest tests/test_detect.py

All design numbers live in `detect/config.py` (4 s windows, 0.5 s stride, impact in the middle 2 s
of a positive window, 5 s detection deadline, 10 s alert refractory). Windows that touch a fall
event but are not positive are IGNORED, not negative. Split roles are documented in
`detect/splits.py`; `splits/split_v1.csv` + `.json` (with checksum) are the locked split.

Evaluation (`detect/evaluate.py`) reports event-level sensitivity with Wilson intervals, detection
latency, trial-level false-positive rate, false alarms per hour and negative-window FPR. Any
detector only has to return one score per window.

Caveats: the field benchmark (UniVrFall on-field, construction workers, assumed fall-free) is a
false-alarm-rate check only and says nothing about long-term-care wearers. Its "trial FPR" is
meaningless (each trial is hours long); use false alarms per hour.

## Training the CNN (Colab)

Modules: `augment.py` (time stretch, amplitude, orientation, clipping, noise), `dataset.py`
(in-memory windows cut on demand), `model.py` (FallCNN, ~40k parameters), `train.py`.

    # upload the harmonized corpus (manifest.csv + <dataset>/*.npz) and splits/split_v1.csv to Colab
    import sys; sys.path.insert(0, "/content/capstone/ml")
    from detect.train import TrainConfig, train_model, evaluate_model
    cfg = TrainConfig(root="/content/harmonized", splits="/content/capstone/ml/splits/split_v1.csv")
    model, history, threshold = train_model(cfg)
    evaluate_model(model, cfg, threshold, roles=("val", "test_dataset", "elderly_eval"))

Ablations are config switches: `include_smartfall_falls=False` (SmartFallMM falls are clipped at
about +-2 g), `use_gyro=False`, `older_negative_weight=3.0`, `neg_per_pos`, `augment=AugmentConfig(...)`.
To use half of the elderly subjects as hard negatives (the rest stay evaluation-only):

    python -m detect.splits --elderly-policy half_train --out splits/split_v1_halftrain.csv

Add "fp_benchmark" to `roles` for the 55 h field benchmark (slow without a GPU).

## To come back to

- SFU-IMU is held out of training for now. Later: retrain with it included (or leave-one-dataset-out)
  and keep a fresh test set.
- The model is only as good as the SmartFallMM clipping plan allows: compare runs with and without
  its falls.
