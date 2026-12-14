"""Convert GLSGE-style MAT files into separate source and target partitions."""

from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

from data import DIMENSIONS, digest, save_split, task_parser, task_path, validate, write_json


ARCHIVES = {
    "res18": ("feature-res18.zip", "Feature"),
    "res50": ("Feature_res50_256_128_14_50.zip", "Feature_res50_256_128_14_50"),
}


def read_mat(root, backbone, name):
    archive, directory = ARCHIVES[backbone]
    path = Path(directory) / name
    if (root / path).is_file():
        mat = loadmat(root / path)
    else:
        with ZipFile(root / archive) as z, z.open(path.as_posix()) as stream:
            mat = loadmat(stream)
    x = np.asarray(mat[f"{backbone}_features"], dtype=np.float32)
    y = np.asarray(mat["labels"], dtype=np.float32)
    validate(x, y, DIMENSIONS[backbone])
    return x, y


def group_rows(labels):
    groups = defaultdict(list)
    for i, row in enumerate(labels):
        groups[tuple(row)].append(i)
    return groups


def partitions(pool, adapt, test18, backbone):
    """Match adaptation rows first. Resolve repeated labels by feature distance."""
    x, y = pool
    groups = group_rows(y)

    def match(part):
        features, labels = part
        indices = np.empty(len(labels), dtype=np.int64)
        for key, rows in group_rows(labels).items():
            candidates = groups[key]
            if len(candidates) < len(rows):
                raise ValueError(f"Incompatible label multiplicity for {key}")
            if len(candidates) == 1:
                indices[rows[0]] = candidates.pop()
                continue
            delta = features[rows, None, :] - x[candidates][None, :, :]
            left, right = linear_sum_assignment(np.linalg.norm(delta, axis=-1))
            indices[np.asarray(rows)[left]] = np.asarray(candidates)[right]
            for j in sorted(right, reverse=True):
                candidates.pop(j)
        for start in range(0, len(indices), 512):
            block = indices[start : start + 512]
            if not np.allclose(
                features[start : start + len(block)], x[block], atol=5e-4, rtol=1e-4
            ):
                raise ValueError("Feature mismatch during target partition recovery")
        return indices

    train = match(adapt)
    ambiguous = 0
    if backbone == "res18":
        test = match(test18)
    else:
        # The ResNet-50 archive has no test file. Use the ResNet-18 label counts.
        chosen = []
        for key, count in Counter(map(tuple, test18[1])).items():
            rows = groups[key]
            if len(rows) < count:
                raise ValueError("The two backbones have incompatible target labels")
            ambiguous += int(len(rows) > count)
            chosen.extend(rows[:count])
            del rows[:count]
        test = np.asarray(sorted(chosen), dtype=np.int64)

    val = np.asarray(sorted(i for g in groups.values() for i in g), dtype=np.int64)
    all_rows = np.concatenate((train, val, test))
    if (
        not len(val)
        or len(val) != len(train)
        or not np.array_equal(np.sort(all_rows), np.arange(len(y)))
    ):
        raise ValueError(
            "Expected disjoint partitions with equally sized adaptation and validation sets"
        )
    return train, val, test, ambiguous


def prepare(args):
    src, tgt, net = args.src, args.tgt, args.backbone
    out = task_path(args.data, args)
    if out.exists():
        raise FileExistsError(f"Choose a new data directory. {out} already exists.")
    prefix = f"{src}-{tgt}-{tgt}"
    adapt = read_mat(args.input, net, f"{prefix}train-{net}-2-pretrain.mat")
    pool = read_mat(args.input, net, f"{prefix}total-{net}-2-pretrain.mat")
    test18 = read_mat(args.input, "res18", f"{prefix}test-res18-2-pretrain.mat")
    train, val, test, ambiguous = partitions(pool, adapt, test18, net)
    if ambiguous:
        print(f"Resolved {ambiguous} ambiguous label groups by original row order.")
    out.mkdir(parents=True)
    save_split(out, "adapt", adapt[0])
    for name, index in (("val", val), ("test", test)):
        save_split(out, name, pool[0][index], pool[1][index])
    # Row membership and feature equality are distinct checks.
    fingerprints = [digest(x) for x in pool[0]]
    seen = {fingerprints[i] for i in np.concatenate((train, val))}
    overlap = [j for j, i in enumerate(test) if fingerprints[i] in seen]
    if overlap:
        print(f"{len(overlap)} test rows match an adaptation or validation feature exactly.")
    del pool, adapt, test18

    files = [f"{src}-{tgt}-{src}train-{net}-2-pretrain.mat"]
    if net == "res50" and src == "DE":
        files = [f"DE-DD-DEtrain-res50-2-pretrain{i}.mat" for i in (1, 2)]
    for i, name in enumerate(files):
        x, y = read_mat(args.input, net, name)
        save_split(out, "source" if i == 0 else "source2", x, y)
        del x, y
    splits = {"adapt": train, "val": val, "test": test}
    info = {
        "counts": {k: len(v) for k, v in splits.items()},
        "row_sha256": {k: digest(v.astype("<i8")) for k, v in splits.items()},
        "ambiguous_groups": ambiguous,
        "test_overlap_rows": overlap,
    }
    write_json(out / "split.json", info)
    print(out, info["counts"])


if __name__ == "__main__":
    parser = task_parser(__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory containing feature archives or MAT folders",
    )
    prepare(parser.parse_args())
