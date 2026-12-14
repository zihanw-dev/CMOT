"""Small CPU checks. No benchmark data are required."""

import csv
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from split_data import annotations, partition, split_target
from images import target_faces

import torch
import adapt
from benchmark import TASKS, summarize
from cmot import angular_error, membership, sinkhorn, residual_head, teacher_grid
from evaluate import evaluate
from data import digest


class TransportTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(5)

    def test_angle_units(self):
        pred = torch.tensor([[0.0, 0.0], [torch.pi / 2, 0.0], [0.0, torch.pi]])
        errors = angular_error(pred, torch.zeros_like(pred))
        torch.testing.assert_close(
            errors, torch.tensor([0.0, 90.0, 180.0], dtype=torch.double), atol=1e-4, rtol=0
        )

    def test_sharpness(self):
        y = torch.rand(512, 2) * 1.2 - 0.6
        soft = membership(y, 4, 1)
        sharp = membership(y, 4, 64)
        torch.testing.assert_close(sharp.sum(1), torch.ones(len(y)))
        self.assertTrue((sharp.amax(1) + 1e-6 >= soft.amax(1)).all())

    def test_discrete_recovery(self):
        a = torch.eye(3).repeat(4, 1) / 4
        b = torch.eye(3).repeat(3, 1) / 3
        r = torch.tensor([0.2, 0.3, 0.5])
        cost = torch.rand(12, 9)
        p, res = sinkhorn(cost, a, b, r, 0.25)
        q, _ = sinkhorn(cost, a, b, r, 0.25, collapsed=True)
        torch.testing.assert_close(p, q)
        self.assertLess(res, 1e-5)
        self.assertTrue((p[a @ b.T == 0] == 0).all())

    def test_overlapping_channels(self):
        a = torch.tensor([[0.8, 0.5, 0.15], [0.2, 0.5, 0.85]])
        b = torch.tensor([[0.2, 0.65, 0.9], [0.8, 0.35, 0.1]])
        prior = torch.tensor([0.2, 0.35, 0.45])
        cost = 1 - torch.eye(2)
        p, _ = sinkhorn(cost, a, b, prior, 0.2, steps=500)
        q, _ = sinkhorn(cost, a, b, prior, 0.2, collapsed=True, steps=500)
        torch.testing.assert_close(p.sum(1), a @ prior)
        torch.testing.assert_close(p.sum(0), b @ prior)
        self.assertGreater(float((p - q).abs().sum()), 0.01)

    def test_residual_normal_equations(self):
        x, pred, y = torch.randn(30, 8), torch.randn(30, 2), torch.randn(40, 2)
        plan = torch.rand(40, 30)
        plan /= plan.sum()
        w, bias = residual_head(x, pred, plan, y)
        mass = plan.sum(0)
        rho = (mass[:, None] * (x - mass @ x).square()).sum() / len(x)
        residual = mass[:, None] * (x @ w + bias + pred) - plan.T @ y
        self.assertLess(float(residual.sum(0).abs().max()), 1e-5)
        self.assertLess(float((x.T @ residual + rho * w).abs().max()), 1e-5)

    def test_grid_sizes(self):
        for bb, expected in [("res18", 40), ("res50", 261)]:
            presets, weights = teacher_grid(bb)
            self.assertEqual(len(presets) * len(weights), expected)


class SplitTests(unittest.TestCase):
    def test_seed_counts_and_coverage(self):
        for n, counts in [(45000, (4500, 4500, 36000)), (16674, (1667, 1667, 13340))]:
            rows = [(i, 0.1, 0.1) for i in range(n)]
            result = partition(rows, 7)
            self.assertEqual(tuple(map(len, result.values())), counts)
            self.assertEqual(result, partition(rows, 7))
            self.assertNotEqual(result["adapt"], partition(rows, 8)["adapt"])
            self.assertEqual(sorted(r for part in result.values() for r in part), rows)

    def test_invalid_samples(self):
        with self.assertRaisesRegex(ValueError, "ten"):
            partition([(i, 0.1, 0.2) for i in range(9)], 0)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            partition([("image", 0.1, 0.2)] * 10, 0)

    def test_target_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = root / "labels"
            labels.mkdir()
            images = root / "face images"
            out = root / "manifests"
            for i in (1, 0):
                rows = [f"face{i}_{j}.jpg L R p{i} day gaze head 0.1,-0.2 0,0" for j in range(10)]
                (labels / f"p{i:02}.label").write_text(
                    "header\n" + "\n".join(rows), encoding="utf-8"
                )
            record = split_target(labels, out, "DM", 3, images)
            self.assertEqual(record["counts"], {"adapt": 2, "val": 2, "test": 16})
            sets, meta = target_faces(out, "DM")
            self.assertEqual(record, meta)
            self.assertIsNone(sets["adapt"].labels)
            self.assertTrue(
                all(p.parent == images.resolve() for d in sets.values() for p in d.inputs)
            )
            np.testing.assert_allclose(sets["val"].labels[0], [0.1, -0.2])
            with self.assertRaises(FileExistsError):
                split_target(labels, out, "DM", 4, images)
            with self.assertRaisesRegex(ValueError, "Target domain"):
                target_faces(out, "DD")
            (out / "val.csv").write_text("path,yaw,pitch", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                target_faces(out, "DM")

    def test_csv_and_coordinate_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "train_label"
            for domain, line in [
                ("DE", "img.jpg -0.3,0.1 other"),
                ("DG", "img.jpg L R p gaze 0.1,-0.3"),
                ("DD", "img.jpg L R p gaze head 0.1,-0.3 other"),
            ]:
                src.write_text("header\n" + line, encoding="utf-8")
                self.assertEqual(list(annotations(src, domain))[0][1:], (0.1, -0.3))
            csv_path = root / "input.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["path", "yaw", "pitch"])
                writer.writerows([(f"face, {i}.png", 0.2, 0.3) for i in range(11)])
            out = root / "out"
            split_target(csv_path, out, "DD")
            sets, _ = target_faces(out, "DD")
            self.assertEqual(len(sets["test"]), 9)
            self.assertEqual(len(sets["adapt"]), 1)
            np.testing.assert_allclose(sets["test"].labels[0], [0.2, 0.3])
            csv_path.write_text("path,yaw,pitch\na.jpg,nan,0", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid"):
                list(annotations(csv_path, "DD"))


class ProtocolTests(unittest.TestCase):
    def test_macro_uses_matched_seeds(self):
        reports = {
            task: {"degrees": {"cmot": {}}, "seeds": {"0": {"cmot": i}, "1": {"cmot": 3 - i}}}
            for i, task in enumerate(TASKS)
        }
        macro = summarize(reports, [0, 1])[-1]
        self.assertEqual(macro["mean_deg"], 1.5)
        self.assertEqual(macro["sd_deg"], 0)

    def test_validation_only_fit(self):
        args = SimpleNamespace(
            data=Path("data"),
            output=Path("unused"),
            seed=0,
            device="cpu",
            backbone="res18",
            src="DG",
            tgt="DD",
            threads=1,
            tau=64,
            methods=["cmot"],
        )
        x = np.random.default_rng(6).random((40, 8), dtype=np.float32)
        y = x[:, :2] * 0.3 - 0.15

        def read(_, split, dim):
            if split == "test":
                raise AssertionError("Test features accessed during training")
            return x, None if split == "adapt" else y

        with (
            patch.object(adapt, "read_split", side_effect=read),
            patch.object(Path, "exists", return_value=False),
            patch.object(Path, "mkdir"),
            patch.object(np, "savez"),
            patch.object(adapt, "write_json") as save,
        ):
            adapt.fit(args)
        record = save.call_args.args[1]
        selection = record["transport"]["cmot"]
        self.assertEqual(len(selection["grid"]), 90)
        self.assertEqual(selection["best"], int(np.argmin([r["val"] for r in selection["grid"]])))

    def test_sample_weighted_evaluation(self):
        x = np.ones((2049, 512), dtype=np.float32)
        y = np.zeros((2049, 2), dtype=np.float32)
        y[-1, 0] = np.pi / 2
        w = np.zeros((513, 2), dtype=np.float32)
        args = SimpleNamespace(
            data=Path("data"), output=Path("runs"), seeds=[0], backbone="res18", src="DG", tgt="DD"
        )
        meta = dict(
            backbone="res18",
            src="DG",
            tgt="DD",
            seed=0,
            tau=64,
            power=1,
            sha256={"cmot": digest(w)},
        )
        with (
            patch("evaluate.read_split", return_value=(x, y)),
            patch("evaluate.load_heads", return_value=(meta, {"cmot": w})),
            patch("evaluate.write_json") as save,
            patch.object(Path, "exists", return_value=False),
        ):
            evaluate(args)
        self.assertAlmostEqual(
            save.call_args.args[1]["degrees"]["cmot"]["mean"], 90 / 2049, places=6
        )


if __name__ == "__main__":
    unittest.main()
