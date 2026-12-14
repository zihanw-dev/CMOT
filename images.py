"""Optional source training and feature extraction from preprocessed face crops."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from data import DIMENSIONS, task_parser, task_path, write_json
from split_data import PARTS, annotations


def conv(in_channels, out_channels, size, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, size, stride, padding=size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
    )


class ResidualBlock(nn.Module):
    def __init__(self, channels, width, stride, bottleneck):
        super().__init__()
        output = width * 4 if bottleneck else width
        if bottleneck:
            self.branch = nn.Sequential(
                conv(channels, width, 1),
                nn.ReLU(),
                conv(width, width, 3, stride),
                nn.ReLU(),
                conv(width, output, 1),
            )
        else:
            self.branch = nn.Sequential(
                conv(channels, width, 3, stride), nn.ReLU(), conv(width, width, 3)
            )
        self.shortcut = (
            nn.Identity()
            if channels == output and stride == 1
            else conv(channels, output, 1, stride)
        )

    def forward(self, x):
        return torch.relu(self.shortcut(x) + self.branch(x))


def encoder(backbone):
    bottleneck = backbone == "res50"
    counts = (3, 4, 6, 3) if bottleneck else (2, 2, 2, 2)
    layers = [conv(3, 64, 7, 2), nn.ReLU(), nn.MaxPool2d(3, 2, 1)]
    channels = 64
    for level, count in enumerate(counts):
        width = 64 * (2**level)
        for i in range(count):
            stride = 2 if level and i == 0 else 1
            layers.append(ResidualBlock(channels, width, stride, bottleneck))
            channels = width * 4 if bottleneck else width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())


class Faces(Dataset):
    def __init__(self, manifest, domain=None, image_root=None):
        self.inputs = []
        self.labels = None
        if domain is None:
            with manifest.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != ["path"]:
                    raise ValueError("The adaptation manifest must contain only image paths")
                self.inputs = [(manifest.parent / row["path"]).resolve() for row in reader]
        else:
            labels = []
            for path, yaw, pitch in annotations(manifest, domain, image_root):
                self.inputs.append(path)
                labels.append((yaw, pitch))
            self.labels = np.asarray(labels, dtype=np.float32)
        if not self.inputs or len(set(self.inputs)) != len(self.inputs):
            raise ValueError(f"Empty manifest or repeated image paths in {manifest}")
        if self.labels is not None and not np.isfinite(self.labels).all():
            raise ValueError("Non-finite gaze labels")

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        with Image.open(self.inputs[index]) as image:
            # Preserve the BGR convention of the feature pipeline.
            bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        x = torch.from_numpy(bgr).permute(2, 0, 1).float() / 255.0
        return x if self.labels is None else (x, self.labels[index])


def source_faces(args):
    source = args.source or args.manifests / "source.csv"
    return Faces(source, args.src, args.source_root)


def target_faces(folder, target):
    """Check split provenance before extracting any target features."""
    record = json.loads((folder / "split.json").read_text(encoding="utf-8"))
    if record["target"] != target:
        raise ValueError("Target domain does not match the saved split")
    datasets = {}
    for key in PARTS:
        manifest = folder / f"{key}.csv"
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != record["sha256"][key]:
            raise ValueError(f"Manifest changed after splitting: {manifest}")
        datasets[key] = Faces(manifest, None if key == "adapt" else target)
        if len(datasets[key]) != record["counts"][key]:
            raise ValueError(f"Manifest size mismatch: {manifest}")
    return datasets, record


def pretrain(args):
    torch.manual_seed(args.seed)
    dataset = source_faces(args)
    model = encoder(args.backbone)
    network = nn.Sequential(
        model,
        nn.Linear(DIMENSIONS[args.backbone], 256),
        nn.LeakyReLU(0.2),
        nn.Linear(256, 128),
        nn.Tanh(),
        nn.Linear(128, 2),
    ).to(args.device)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-4, betas=(0.9, 0.95))
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 10, gamma=0.1)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers
    )
    for epoch in range(args.epochs):
        loss_sum = 0.0
        for x, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.l1_loss(network(x.to(args.device)), y.to(args.device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.detach() * len(x)
        if args.src == "DE":
            scheduler.step()
        print(f"Epoch {epoch + 1} | source L1 {float(loss_sum) / len(dataset):.6f}", flush=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open("xb") as f:
        np.savez(
            f,
            **{name: t.cpu().numpy() for name, t in model.state_dict().items()},
            source=args.src,
            backbone=args.backbone,
        )


@torch.no_grad()
def extract(args):
    model = encoder(args.backbone)
    with np.load(args.checkpoint, allow_pickle=False) as saved:
        if str(saved["source"]) != args.src or str(saved["backbone"]) != args.backbone:
            raise ValueError("Checkpoint source or backbone mismatch")
        model.load_state_dict({k: torch.from_numpy(saved[k]) for k in model.state_dict()})
    model.to(args.device).eval()
    targets, record = target_faces(args.manifests, args.tgt)
    datasets = {"source": source_faces(args), **targets}
    paths = set()
    for dataset in datasets.values():
        if paths.intersection(dataset.inputs):
            raise ValueError("An image path occurs in more than one partition")
        paths.update(dataset.inputs)
    out = task_path(args.data, args)
    out.mkdir(parents=True)
    for key, dataset in datasets.items():
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
        x = np.lib.format.open_memmap(
            out / f"{key}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(dataset), DIMENSIONS[args.backbone]),
        )
        offset = 0
        for batch in loader:
            images = batch if key == "adapt" else batch[0]
            x[offset : offset + len(images)] = model(images.to(args.device)).cpu().numpy()
            offset += len(images)
        del x
        if dataset.labels is not None:
            np.save(out / f"{key}_labels.npy", dataset.labels, allow_pickle=False)
        print(key, len(dataset))
    write_json(
        out / "split.json",
        dict(counts={k: len(v) for k, v in datasets.items()}, target_split=record),
    )


if __name__ == "__main__":
    parser = task_parser(__doc__)
    parser.add_argument("action", choices=("pretrain", "extract"))
    parser.add_argument(
        "--source", type=Path, help="Labeled source training CSV or headered gaze annotations"
    )
    parser.add_argument("--source-root", type=Path, help="Base directory for source image paths")
    parser.add_argument(
        "--manifests", type=Path, help="Target manifests produced by split_data.py"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.action == "extract" and args.manifests is None:
        parser.error("extract requires --manifests from split_data.py")
    if args.source is None and args.manifests is None:
        parser.error("Provide --source or a manifest directory containing source.csv")
    if args.epochs is None:
        args.epochs = 100 if args.src == "DG" else 25
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0:
        parser.error("Invalid epoch, batch size, or worker count")
    if args.action == "pretrain":
        pretrain(args)
    else:
        extract(args)
