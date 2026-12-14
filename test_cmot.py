"""Small CPU checks. No benchmark data are required."""

import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from prepare import partitions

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


class ProtocolTests(unittest.TestCase):
    def test_macro_uses_matched_seeds(self):
        reports = {
            task: {"degrees": {"cmot": {}}, "seeds": {"0": {"cmot": i}, "1": {"cmot": 3 - i}}}
            for i, task in enumerate(TASKS)
        }
        macro = summarize(reports, [0, 1])[-1]
        self.assertEqual(macro["mean_deg"], 1.5)
        self.assertEqual(macro["sd_deg"], 0)

    def test_repeated_labels(self):
        x = np.arange(20, dtype=np.float32).reshape(10, 2)
        y = x.copy()
        y[3] = y[1]
        idx = np.arange(2, 10)
        pool = x, y
        tr = x[:1], y[:1]
        test = x[idx], y[idx]
        a, v, t, n = partitions(pool, tr, test, "res18")
        np.testing.assert_array_equal(v, [1])
        np.testing.assert_array_equal(t, idx)
        self.assertEqual(n, 0)
        a, v, t, n = partitions(pool, tr, test, "res50")
        self.assertEqual(n, 1)
        np.testing.assert_array_equal(np.sort(np.concatenate((a, v, t))), np.arange(10))

    def test_missing_reference_rows(self):
        a = np.ones((1, 2))
        with self.assertRaises(ValueError):
            partitions((a, a), (a, a), (a, a), "res18")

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
