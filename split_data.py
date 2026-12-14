"""Create target image manifests before feature extraction."""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
from pathlib import Path


# Zero-based gaze columns for preprocessed, whitespace-delimited gaze annotations.
GAZE_COLUMN = {"DE": 1, "DG": 5, "DM": 7, "DD": 6}
PARTS = ("adapt", "val", "test")


def annotations(file, domain, image_root=None):
    """Read a labeled CSV or a headered gaze annotation file, yielding radians."""
    base = image_root or file.parent
    with file.open(encoding="utf-8-sig", newline="") as stream:
        is_csv = file.suffix.lower() == ".csv"
        if is_csv:
            rows = csv.DictReader(stream)
            if not {"path", "yaw", "pitch"}.issubset(rows.fieldnames or []):
                raise ValueError(f"{file}: expected CSV columns path,yaw,pitch")
        else:
            next(stream, None)  # One header per annotation file.
            rows = stream
        for number, row in enumerate(rows, 2):
            if not is_csv and not row.strip():
                continue
            try:
                if is_csv:
                    name = row["path"]
                    yaw, pitch = float(row["yaw"]), float(row["pitch"])
                else:
                    fields = row.split()
                    name = fields[0]
                    yaw, pitch = map(float, fields[GAZE_COLUMN[domain]].split(","))
                    if domain == "DE":
                        yaw, pitch = pitch, yaw
                if not name or not name.strip() or not all(map(math.isfinite, (yaw, pitch))):
                    raise ValueError
            except (IndexError, TypeError, ValueError) as error:
                raise ValueError(f"{file}:{number}: invalid image path or gaze pair") from error
            yield (base / name).resolve(), yaw, pitch


def target_files(labels):
    if labels.is_file():
        return [labels]
    files = [f for f in labels.glob("*.label") if re.fullmatch(r"p\d+", f.stem)]
    if not files:
        raise ValueError(f"No participant annotations found in {labels}")
    return sorted(files, key=lambda f: (int(f.stem[1:]), f.name))


def partition(samples, seed):
    """Pool target samples and shuffle once, independently of model training."""
    rows = list(samples)
    size = len(rows) // 10
    if not size:
        raise ValueError("At least ten target samples are required")
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError("Each target image path must occur exactly once")
    random.Random(seed).shuffle(rows)
    return {"adapt": rows[:size], "val": rows[size : 2 * size], "test": rows[2 * size :]}


def relative_path(path, folder):
    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:  # Separate Windows drives cannot share a relative path.
        return path.as_posix()


def split_target(labels, output, target, seed=0, image_root=None):
    files = target_files(labels)
    splits = partition(
        (row for file in files for row in annotations(file, target, image_root)), seed
    )
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = {key: output / f"{key}.csv" for key in PARTS}
    record = output / "split.json"
    if any(p.exists() for p in [record, *paths.values()]):
        raise FileExistsError(f"Choose a new manifest directory. A split exists in {output}.")

    for key, rows in splits.items():
        with paths[key].open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["path"] if key == "adapt" else ["path", "yaw", "pitch"])
            for path, yaw, pitch in rows:
                name = relative_path(path, output)
                writer.writerow([name] if key == "adapt" else [name, yaw, pitch])

    metadata = {
        "target": target,
        "seed": seed,
        "counts": {key: len(rows) for key, rows in splits.items()},
        "sha256": {key: hashlib.sha256(p.read_bytes()).hexdigest() for key, p in paths.items()},
    }
    with record.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Reuse the same output for both source domains and both backbones.",
    )
    parser.add_argument("--tgt", choices=("DM", "DD"), required=True)
    parser.add_argument(
        "--labels",
        type=Path,
        required=True,
        help="A directory of p<number>.label files or a path,yaw,pitch CSV",
    )
    parser.add_argument(
        "--image-root", type=Path, help="Resolve image paths relative to this directory"
    )
    parser.add_argument("--output", type=Path, required=True, help="Target manifest directory")
    parser.add_argument("--seed", type=int, default=0, help="Split seed (default: 0)")
    args = parser.parse_args()
    result = split_target(args.labels, args.output, args.tgt, args.seed, args.image_root)
    print(f"{args.tgt} | seed {args.seed} | {result['counts']}")
