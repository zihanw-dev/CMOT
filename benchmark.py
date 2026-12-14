"""Run four transfers and aggregate test errors by seed."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys


TASKS = ("DE-DM", "DE-DD", "DG-DM", "DG-DD")


def execute(script, *options):
    cmd = [sys.executable, str(Path(__file__).with_name(script)), *map(str, options)]
    subprocess.run(cmd, check=True)


def summarize(reports, seeds):
    rows = []
    methods = set(reports[TASKS[0]]["degrees"])
    for task in TASKS:
        if set(reports[task]["degrees"]) != methods:
            raise ValueError("Inconsistent methods across tasks")
    for method in sorted(methods):
        matrix = {
            task: [reports[task]["seeds"][str(seed)][method] for seed in seeds] for task in TASKS
        }
        matrix["macro"] = [mean(values) for values in zip(*matrix.values())]
        for name, values in matrix.items():
            row = dict(
                method=method,
                task=name,
                mean_deg=mean(values),
                sd_deg=stdev(values) if len(values) > 1 else None,
            )
            row.update({f"seed_{seed}": score for seed, score in zip(seeds, values)})
            rows.append(row)
    return rows


def run(args):
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 for s in args.seeds):
        raise ValueError("Expected distinct nonnegative seed values")
    shared = ["--data", args.data, "--backbone", args.backbone]
    common = [*shared, "--output", args.output]
    splits = {}
    for task in TASKS:
        target = task.split("-")[1]
        path = args.data / args.backbone / task / "split.json"
        record = json.loads(path.read_text(encoding="utf-8")).get("target_split")
        if not record or record["target"] != target:
            raise ValueError(f"Expected a matching split from images.py extract in {path}")
        if splits.setdefault(target, record["sha256"]) != record["sha256"]:
            raise ValueError(f"Use the same {target} manifests for both source domains")
    for task in TASKS:
        src, tgt = task.split("-")
        options = ["--src", src, "--tgt", tgt]
        for seed in args.seeds:
            execute(
                "adapt.py",
                *common,
                *options,
                "--seed",
                seed,
                "--tau",
                args.tau,
                "--methods",
                *args.methods,
            )
    # Complete selection for all tasks before opening the held-out partitions.
    reports = {}
    suffix = "-".join(map(str, args.seeds))
    for task in TASKS:
        src, tgt = task.split("-")
        execute("evaluate.py", *common, "--src", src, "--tgt", tgt, "--seeds", *args.seeds)
        path = args.output / args.backbone / task / f"test-{suffix}.json"
        reports[task] = json.loads(path.read_text(encoding="utf-8"))
    rows = summarize(reports, args.seeds)
    path = args.output / args.backbone / f"summary-{suffix}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", choices=("res18", "res50"), default="res18")
    parser.add_argument(
        "--data", type=Path, default=Path("data"), help="Features from images.py extract"
    )
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--tau", type=float, default=64.0)
    parser.add_argument(
        "--methods", nargs="+", choices=["cmot", "collapsed", "hard"], default=["cmot", "hard"]
    )
    run(parser.parse_args())
