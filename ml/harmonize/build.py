"""Build the harmonized corpus.

    python -m harmonize.build --datasets "C:/Uni Stuff/CAPSTONE/datasets" --out data/processed/harmonized
        [--only sisfall fallalld ...] [--limit 20] [--workers 6]

Raw archives are only read, never modified or extracted. Output per dataset:
    <out>/<dataset>/<record_id>.npz      acc (n,3) m/s^2, gyr (n,3) rad/s, canonical frame, 50 Hz
    <out>/manifest.csv                   one row per record (labels, subject, age group, impact time, ...)
    <out>/qc_report.txt                  counts and sanity checks
"""

from __future__ import annotations

import argparse
import sys
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .core import save_record
from .loaders import LOADERS

DEFAULT_DATASETS = ["sisfall", "fallalld", "sfu", "smartfallmm", "univrfall_lab", "univrfall_field", "kfall",
                    "farseeing", "jasonkau"]

_ZIPS: dict[str, zipfile.ZipFile] = {}


def _zip(path: str) -> zipfile.ZipFile:
    if path not in _ZIPS:
        _ZIPS[path] = zipfile.ZipFile(path)
    return _ZIPS[path]


def _work(args):
    name, zip_path, item, out_dir = args
    loader = LOADERS[name]
    rows, errors = [], []
    try:
        for record in loader.load(_zip(zip_path), item):
            rows.append(save_record(record, Path(out_dir)))
    except Exception as error:  # keep going; report at the end
        errors.append({"dataset": name, "item": str(item.get("path")), "error": f"{type(error).__name__}: {error}"})
    return rows, errors


def build(datasets_dir: Path, out_dir: Path, only: list[str], limit: int | None, workers: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows, all_errors = [], []
    for name in only:
        loader = LOADERS[name]
        zip_path = str(datasets_dir / loader.archive)
        with zipfile.ZipFile(zip_path) as zf:
            items = loader.list_items(zf)
        if limit:
            rng = np.random.default_rng(0)
            items = [items[i] for i in sorted(rng.choice(len(items), size=min(limit, len(items)), replace=False))]
        print(f"[{name}] {len(items)} items", flush=True)
        jobs = [(name, zip_path, item, str(out_dir)) for item in items]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_work, jobs, chunksize=8))
        else:
            results = [_work(j) for j in jobs]
        for rows, errors in results:
            all_rows += rows
            all_errors += errors
        print(f"[{name}] {sum(len(r) for r, _ in results)} records, {sum(len(e) for _, e in results)} errors", flush=True)

    manifest = pd.DataFrame(all_rows)
    manifest_path = out_dir / "manifest.csv"
    if manifest_path.exists() and limit is None and set(only) != set(DEFAULT_DATASETS):
        previous = pd.read_csv(manifest_path)
        manifest = pd.concat([previous[~previous["dataset"].isin(only)], manifest], ignore_index=True)
    manifest.to_csv(manifest_path, index=False)
    pd.DataFrame(all_errors).to_csv(out_dir / "errors.csv", index=False)
    write_qc(manifest, all_errors, out_dir / "qc_report.txt")
    print(f"wrote {manifest_path} ({len(manifest)} rows)")


def write_qc(manifest: pd.DataFrame, errors: list[dict], path: Path) -> None:
    lines = []
    usable = manifest[manifest["usable"] == "yes"]
    lines.append(f"records: {len(manifest)}  usable by default: {len(usable)}  load errors: {len(errors)}")
    lines.append("\n== records by dataset / label / age group (usable only) ==")
    lines.append(usable.groupby(["dataset", "label", "age_group"]).size().to_string())
    lines.append("\n== excluded by default (reason) ==")
    excluded = manifest[manifest["usable"] != "yes"]
    lines.append(excluded.groupby(["dataset", "usable"]).size().to_string() if len(excluded) else "none")
    lines.append("\n== gravity-axis check: median Y acceleration over first 2 s (m/s^2); expect ~9.8 for upright starts ==")
    check = usable[usable["label"].isin(["adl", "fall"]) & (usable["activity_code"] != "")]
    lines.append(check.groupby(["dataset"])["start_y_ms2"].describe(percentiles=[0.05, 0.5, 0.95]).round(2).to_string())
    lines.append("\n== peak acceleration magnitude of fall records (m/s^2) ==")
    falls = usable[usable["label"] == "fall"]
    lines.append(falls.groupby("dataset")["peak_svm_ms2"].describe(percentiles=[0.05, 0.5, 0.95]).round(1).to_string())
    lines.append("\n== fall mechanism / direction counts (usable falls) ==")
    lines.append(falls.groupby(["fall_mechanism"]).size().to_string())
    lines.append(falls.groupby(["fall_direction"]).size().to_string())
    lines.append("\n== elderly (older) records ==")
    older = usable[usable["age_group"] == "older"]
    lines.append(older.groupby(["dataset", "label"]).size().to_string() if len(older) else "none")
    lines.append(f"older subjects: {older['subject'].nunique()}")
    if errors:
        lines.append("\n== errors (first 30) ==")
        lines += [f"{e['dataset']} {e['item']}: {e['error']}" for e in errors[:30]]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/processed/harmonized"))
    parser.add_argument("--only", nargs="+", choices=sorted(LOADERS), default=DEFAULT_DATASETS)
    parser.add_argument("--limit", type=int, default=None, help="random sample per dataset (for quick tests)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    build(args.datasets, args.out, args.only, args.limit, args.workers)


if __name__ == "__main__":
    sys.exit(main())
