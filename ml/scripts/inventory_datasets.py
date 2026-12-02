"""Inventory every dataset archive in a folder without extracting it.

Usage:
    python inventory_datasets.py <folder_with_datasets> [output_file]

Reads every .zip and .csv in the folder and writes a plain-text report:
file counts by extension, top-level folders, sample file names, and the
first lines of a few sample data files. Uses only the Python standard library.
"""

import collections
import io
import sys
import zipfile
from pathlib import Path

TEXT_EXTENSIONS = {".txt", ".csv", ".tsv", ".dat", ".json", ".md", ".m", ".yaml", ".yml"}
SAMPLE_NAMES_PER_EXTENSION = 5
SAMPLE_FILES_TO_PREVIEW = 4
PREVIEW_LINES = 6
MAX_LINE_LENGTH = 300
MAX_NESTED_DEPTH = 2


def preview_text(raw_bytes: bytes) -> list[str]:
    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()[:PREVIEW_LINES]
    return [line[:MAX_LINE_LENGTH] for line in lines]


def describe_zip(archive: zipfile.ZipFile, label: str, out: list[str], depth: int = 0) -> None:
    indent = "  " * depth
    members = [m for m in archive.infolist() if not m.is_dir()]
    total_bytes = sum(m.file_size for m in members)
    out.append(f"{indent}ARCHIVE: {label}")
    out.append(f"{indent}  files: {len(members)}, uncompressed size: {total_bytes / 1e6:.1f} MB")

    top_level = collections.Counter(m.filename.split("/")[0] for m in members)
    out.append(f"{indent}  top-level entries (count of files under each, first 20):")
    for name, count in top_level.most_common(20):
        out.append(f"{indent}    {name}: {count}")

    by_extension: dict[str, list[str]] = collections.defaultdict(list)
    for m in members:
        by_extension[Path(m.filename).suffix.lower() or "(none)"].append(m.filename)
    out.append(f"{indent}  files by extension:")
    for extension, names in sorted(by_extension.items(), key=lambda kv: -len(kv[1])):
        out.append(f"{indent}    {extension}: {len(names)}")
        for name in names[:SAMPLE_NAMES_PER_EXTENSION]:
            out.append(f"{indent}      e.g. {name}")

    # Preview documentation first, then a few data files.
    docs = [m for m in members if Path(m.filename).name.lower().startswith(("readme", "license", "licence"))]
    data = [
        m for m in members
        if Path(m.filename).suffix.lower() in TEXT_EXTENSIONS and m not in docs
    ]
    for m in docs + data[:SAMPLE_FILES_TO_PREVIEW]:
        out.append(f"{indent}  PREVIEW: {m.filename} ({m.file_size} bytes)")
        try:
            with archive.open(m) as handle:
                raw = handle.read(4000 if m not in docs else 6000)
            limit = PREVIEW_LINES if m not in docs else 60
            lines = raw.decode("utf-8", errors="replace").splitlines()[:limit]
            for line in lines:
                out.append(f"{indent}    | {line[:MAX_LINE_LENGTH]}")
        except Exception as error:  # report and keep going
            out.append(f"{indent}    (could not read: {error})")

    # Look inside nested archives (for example a zip inside a zip).
    if depth < MAX_NESTED_DEPTH:
        for m in members:
            if m.filename.lower().endswith(".zip"):
                try:
                    with archive.open(m) as handle:
                        nested = zipfile.ZipFile(io.BytesIO(handle.read()))
                    describe_zip(nested, f"{label} -> {m.filename}", out, depth + 1)
                except Exception as error:
                    out.append(f"{indent}  nested archive {m.filename} could not be read: {error}")


def describe_csv(path: Path, out: list[str]) -> None:
    out.append(f"CSV FILE: {path.name}")
    with path.open("rb") as handle:
        head = handle.read(8000)
    for line in preview_text(head):
        out.append(f"  | {line}")
    with path.open("rb") as handle:
        row_count = sum(1 for _ in handle)
    out.append(f"  total lines: {row_count}")


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    folder = Path(sys.argv[1])
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("dataset_inventory.txt")

    out: list[str] = []
    for path in sorted(folder.iterdir()):
        out.append("=" * 100)
        try:
            if path.suffix.lower() == ".zip":
                with zipfile.ZipFile(path) as archive:
                    describe_zip(archive, path.name, out)
            elif path.suffix.lower() == ".csv":
                describe_csv(path, out)
            else:
                out.append(f"SKIPPED: {path.name}")
        except Exception as error:
            out.append(f"FAILED: {path.name}: {error}")

    output_path.write_text("\n".join(out), encoding="utf-8")
    print(f"Wrote {output_path} ({len(out)} lines)")


if __name__ == "__main__":
    main()
