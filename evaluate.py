"""Evaluate saved heads on the target test split, with one vote per sample."""

import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from cmot import angular_error, transform
from data import DIMENSIONS, digest, read_split, task_parser, task_path, write_json


def load_heads(folder):
    metadata = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    with np.load(folder / "heads.npz", allow_pickle=False) as f:
        arrays = {name: f[name] for name in f.files}
    if {name: digest(w) for name, w in arrays.items()} != metadata["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    return metadata, arrays


def predict(x, weights, power):
    """Apply a saved head to raw frozen features and return radians."""
    w = torch.as_tensor(weights)
    return transform(torch.tensor(x, dtype=torch.float32), power) @ w[:-1] + w[-1]


@torch.no_grad()
def evaluate(args):
    torch.set_num_threads(2)
    if not args.seeds or len(args.seeds) != len(set(args.seeds)):
        raise ValueError("Expected distinct seeds")
    folder = task_path(args.output, args)
    data = task_path(args.data, args)
    x, y = read_split(data, "test", DIMENSIONS[args.backbone])
    split = data / "split.json"
    overlap = (
        json.loads(split.read_text(encoding="utf-8"))["test_overlap_rows"]
        if split.exists()
        else []
    )
    keep = torch.ones(len(x), dtype=torch.bool)
    keep[overlap] = False
    if not keep.any():
        raise ValueError("All test features match the development data")
    filtered = {}
    scores = {}
    signature = None
    for seed in args.seeds:
        meta, arrays = load_heads(folder / f"seed{seed}")
        for key in ("backbone", "src", "tgt"):
            if meta[key] != getattr(args, key):
                raise ValueError(f"Checkpoint {key} does not match task")
        if meta["seed"] != seed:
            raise ValueError("Checkpoint seed mismatch")
        current = (set(arrays), meta["tau"])
        if signature is not None and signature != current:
            raise ValueError("Inconsistent methods or sharpness across seeds")
        signature = current
        scores[seed] = {}
        filtered[seed] = {}
        for name, w in arrays.items():
            blocks = []
            for start in range(0, len(x), 2048):
                batch = slice(start, start + 2048)
                angles = predict(x[batch], w, meta["power"])
                blocks.append(angular_error(angles, torch.from_numpy(y[batch])))
            errors = torch.cat(blocks)
            scores[seed][name] = float(errors.mean())
            filtered[seed][name] = float(errors[keep].mean())

    summary = {}
    for name in sorted(signature[0]):
        values = [r[name] for r in scores.values()]
        summary[name] = {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else None}
    report = {"samples": len(x), "tau": signature[1], "seeds": scores, "degrees": summary}
    if overlap:
        report["excluding_exact_matches"] = {"samples": int(keep.sum()), "seeds": filtered}
    filename = "test-" + "-".join(map(str, args.seeds)) + ".json"
    write_json(folder / filename, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = task_parser(__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    evaluate(parser.parse_args())
