"""Fit CMOT on frozen source and adaptation features using labeled validation data."""

import math
from pathlib import Path

import numpy as np
import torch

from cmot import angular_error, calibrate, fit_teacher, fit_transport, transform
from data import DIMENSIONS, digest, read_split, task_parser, task_path, write_json


def load_source(folder, dim):
    shards = [read_split(folder, "source", dim)]
    if (folder / "source2.npy").exists():
        shards.append(read_split(folder, "source2", dim))
    labels = torch.from_numpy(np.concatenate([y for _, y in shards]))
    indices = (labels.abs().amax(1) < 0.6).nonzero().flatten()
    if len(indices) < 2:
        raise ValueError("Insufficient source coverage inside the gaze range")
    return [x for x, _ in shards], labels, indices


def sample_source(shards, labels, eligible, rng, device):
    rows = eligible
    if len(rows) > 64000:
        rows = rows[torch.randperm(len(rows), generator=rng)[:64000]]
    # Fetch only sampled rows, retaining their order across source shards.
    x = np.empty((len(rows), shards[0].shape[1]), dtype=np.float32)
    offset = 0
    for shard in shards:
        ids = rows.numpy() - offset
        valid = (ids >= 0) & (ids < len(shard))
        x[valid] = shard[ids[valid]]
        offset += len(shard)
    return torch.from_numpy(x).to(device), labels[rows].to(device)


@torch.no_grad()
def fit(args):
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = task_path(args.data, args)
    out = task_path(args.output, args) / f"seed{args.seed}"
    if out.exists():
        raise FileExistsError(f"{out} already exists. Choose a different output root.")
    dim = DIMENSIONS[args.backbone]
    rng = torch.Generator().manual_seed(args.seed)
    x, y = sample_source(*load_source(folder, dim), rng, args.device)
    target, _ = read_split(folder, "adapt", dim)
    val, labels = read_split(folder, "val", dim)
    target, val, labels = [
        torch.tensor(z, dtype=torch.float32, device=args.device) for z in (target, val, labels)
    ]
    print(f"Source {len(x)} | Adaptation {len(target)} | Validation {len(val)}", flush=True)
    (power, w, bias, pilot), history = fit_teacher(x, y, target, val, labels, args.backbone)
    x, target, val = [transform(z, power) for z in (x, target, val)]
    w, bias, calibration = calibrate(w, bias, target, val, labels)
    src = torch.randperm(len(x), generator=rng)[:2048]
    tgt = torch.randperm(len(target), generator=rng)[:1024]
    models = {"teacher": (w, bias)}
    transport = {}
    for method in args.methods:
        (head, intercept, choice), grid = fit_transport(
            x[src], y[src], target[tgt], w, bias, val, labels, method, args.tau
        )
        models[method] = head, intercept
        transport[method] = {"best": choice, "grid": grid}
    arrays = {}
    for method, (head, intercept) in models.items():
        score = float(angular_error(val @ head + intercept, labels).mean())
        if not math.isfinite(score):
            raise ValueError("Invalid validation error")
        print(f"{method}: {score:.6f} deg (validation)")
        arrays[method] = torch.cat([head, intercept[None]]).cpu().numpy()
    out.mkdir(parents=True)
    np.savez(out / "heads.npz", **arrays)
    write_json(
        out / "selection.json",
        {
            "backbone": args.backbone,
            "src": args.src,
            "tgt": args.tgt,
            "seed": args.seed,
            "power": power,
            "tau": args.tau,
            "teacher": {"best": pilot, "grid": history},
            "calibration": calibration,
            "transport": transport,
            "sha256": {name: digest(arr) for name, arr in arrays.items()},
        },
    )


if __name__ == "__main__":
    parser = task_parser(__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--methods", nargs="+", choices=("cmot", "collapsed", "hard"), default=["cmot"]
    )
    parser.add_argument("--tau", type=float, default=64.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not math.isfinite(args.tau) or args.tau <= 0 or args.threads < 1:
        parser.error("tau and threads must be positive")
    fit(args)
