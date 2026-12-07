"""Tests for stage 120's train.py (export format, early stopping) and summary.py (rules C, M, L), on stand-in data.

/home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover -s out/burden_feasibility_20261102/causal/stage120 -p 'test_stage120.py'
"""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "stage115b_autoencoder_images"))
import summary as SUM  # noqa: E402
import test_render as TR  # noqa: E402  (its stand-in brains)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


T64 = load(HERE / "train.py", "stage120_train")
T16 = load(HERE.parent / "stage115b_autoencoder" / "train.py", "follow_up_train")


def bank(tmp, n=4):
    rng = np.random.default_rng(1)
    root = tmp / "bank"
    root.mkdir()
    for split in T64.SPLITS:
        np.save(root / f"{split}_ids.npy", np.array([f"{split}{i}" for i in range(n)]))
        for view in T64.VIEWS:
            np.save(root / f"{split}_{view}.npy", TR.stand_in(rng, view, n))
    return root


class Train(unittest.TestCase):
    def test_export_matches_the_follow_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = bank(tmp)
            T16.train(root, tmp / "ae16", 42, 1, "cpu")
            T64.train(root, tmp / "ae64", 42, 2, 1, "cpu")
            for name in ("trained", "untrained"):
                a, b = np.load(tmp / "ae16" / f"{name}.npz"), np.load(tmp / "ae64" / f"{name}.npz")
                self.assertEqual(sorted(a.files), sorted(b.files))
                for key in a.files:
                    self.assertEqual(a[key].shape, b[key].shape, key)
                    if key.startswith("ids_"):
                        np.testing.assert_array_equal(a[key], b[key])
                self.assertEqual(b["code_test"].shape, (2, 4, 14))
            weights = torch.load(tmp / "ae64" / "models.pt", weights_only=True)
            self.assertEqual(sorted(weights), ["flair", "t1"])
            model = T64.Autoencoder()
            model.load_state_dict(weights["t1"])
            info = json.loads((tmp / "ae64" / "training.json").read_text())
            self.assertEqual(info["edge"], 64)
            for view in T64.VIEWS:
                self.assertIn(info["views"][view]["stopped"], ("patience", "cap"))
                self.assertEqual(len(info["views"][view]["curve"]), info["views"][view]["epochs_run"])

    def test_untrained_codes_are_the_starting_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root = bank(tmp)
            T64.train(root, tmp / "ae64", 42, 1, 1, "cpu")
            torch.manual_seed(42)
            fresh = T64.Autoencoder().eval()
            x = T64.images(root / "val_t1.npy")
            with torch.no_grad():
                expected = fresh.encoder(x).numpy()
            np.testing.assert_allclose(np.load(tmp / "ae64" / "untrained.npz")["code_val"][0], expected, atol=1e-5)

    def test_early_stopping(self):
        data = {split: torch.zeros((2, 1, 64, 64, 64)) for split in T64.SPLITS}
        rising = iter([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        with mock.patch.object(T64, "validation", lambda *a: next(rising)):
            _, metrics, _ = T64.fit(data, 42, 8, 3, "cpu")
        self.assertEqual((metrics["epoch"], metrics["epochs_run"], metrics["stopped"]), (1, 4, "patience"))
        falling = iter([8.0, 7.0, 6.0, 5.0, 4.0])
        with mock.patch.object(T64, "validation", lambda *a: next(falling)):
            _, metrics, _ = T64.fit(data, 42, 5, 3, "cpu")
        self.assertEqual((metrics["epoch"], metrics["epochs_run"], metrics["stopped"]), (5, 5, "cap"))

    def test_refuses_other_grids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.npy"
            np.save(path, np.zeros((2, 16, 16, 16), dtype=np.float16))
            with self.assertRaises(ValueError):
                T64.images(path)


def graphs(path, overrides):
    """A stand-in graphs.csv: every cell .10, then overrides {(test, factor, column): (T1, FLAIR)} for all subjects with
    background knowledge on."""
    with open(path, "w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["subset", "view", "test", "graph", "factor", *SUM.COLUMNS])
        for subset in ("all", "heldout"):
            for v, view in enumerate(SUM.VIEWS):
                for test in ("kernel", "linear"):
                    for graph in ("plain", "knowledge"):
                        for factor in SUM.FACTORS:
                            cells = []
                            for column in SUM.COLUMNS:
                                value = 0.10
                                if subset == "all" and (test, factor, column) in overrides:
                                    value = overrides[(test, factor, column)][v]
                                cells.append(value)
                            w.writerow([subset, view, test, graph, factor, *cells])


class Summary(unittest.TestCase):
    def read(self, new, stopped=("patience", "patience")):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            chart = {("kernel", "mmse", "contrastive_chart"): (0.60, 0.94)}
            graphs(tmp / "ref.csv", {**chart, ("kernel", "mmse", "autoencoder"): (0.16, 0.04)})
            graphs(tmp / "graphs.csv", {**chart, **new})
            views = {v: {"epoch": 120, "validation_loss": 0.02, "epochs_run": 170, "stopped": s}
                     for v, s in zip(("t1", "flair"), stopped)}
            (tmp / "training.json").write_text(json.dumps({"views": views}))
            return SUM.read(tmp, reference=tmp / "ref.csv")

    def test_rule_m(self):
        result, text = self.read({("kernel", "mmse", "autoencoder"): (0.20, 0.30)})
        self.assertEqual(result["m"], "the chart's MMSE link survives a full-resolution baseline")
        self.assertIn("d was 0.44 / 0.90", text)
        result, _ = self.read({("kernel", "mmse", "autoencoder"): (0.55, 0.90)})
        self.assertTrue(result["m"].startswith("the edge was resolution"))
        result, _ = self.read({("kernel", "mmse", "autoencoder"): (0.45, 0.30)})
        self.assertEqual(result["m"], "unresolved")

    def test_rule_l(self):
        result, _ = self.read({("linear", "nfl", "autoencoder"): (0.10, 0.45)})
        self.assertTrue(result["l"].startswith("stands"))
        result, _ = self.read({("linear", "nfl", "autoencoder"): (0.10, 0.15),
                               ("linear", "nfl", "untrained_autoencoder"): (0.05, 0.20)})
        self.assertEqual(result["l"], "loses this baseline's support")
        result, _ = self.read({("linear", "nfl", "untrained_autoencoder"): (0.30, 0.10)})
        self.assertEqual(result["l"], "unresolved")

    def test_convergence_flag(self):
        result, text = self.read({}, stopped=("patience", "cap"))
        self.assertFalse(result["converged"])
        self.assertIn("NOT CONVERGED", text)
        self.assertIn("(flagged: not converged)", text)
        result, text = self.read({})
        self.assertTrue(result["converged"])
        self.assertIn("match the 16³ comparison's exactly", text)


if __name__ == "__main__":
    unittest.main()
