"""Shared storage conventions for frozen gaze features."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


DIMENSIONS = {"res18": 512, "res50": 2048}


def task_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--backbone", choices=DIMENSIONS, default="res18")
    parser.add_argument("--src", choices=["DE", "DG"], default="DG")
    parser.add_argument("--tgt", choices=["DM", "DD"], default="DD")
    return parser


def task_path(root, args):
    return root / args.backbone / f"{args.src}-{args.tgt}"


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def validate(x, y, dim):
    if x.ndim != 2 or x.shape[1] != dim or not len(x):
        raise ValueError(f"Expected nonempty (N, {dim}) features, got {x.shape}")
    if y is not None and (y.shape != (len(x), 2) or not np.isfinite(y).all()):
        raise ValueError("Expected one finite yaw/pitch pair per feature row")
    for start in range(0, len(x), 8192):
        if not np.isfinite(x[start : start + 8192]).all():
            raise ValueError("Non-finite features")


def save_split(folder, name, x, y=None):
    np.save(folder / f"{name}.npy", x, allow_pickle=False)
    if y is not None:
        np.save(folder / f"{name}_labels.npy", y, allow_pickle=False)


def read_split(folder, name, dim):
    x = np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
    y = None
    if name != "adapt":
        y = np.load(folder / f"{name}_labels.npy", allow_pickle=False)
    validate(x, y, dim)
    return x, y


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
