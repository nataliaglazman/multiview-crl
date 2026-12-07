"""Tests for stage 130's resolution_check.py and summary.py on toy banks (no ADNI data).

The toy subjects have a fine cortical stripe pattern, period 3 voxels on a 48^3 grid, whose amplitude is their
"thickness" anchor. Block means of 3 (the "3 mm" bank, 16^3) cancel the stripes exactly; block means of 2 (the "2 mm"
bank, 24^3) keep them. So the check must find a thickness gain at 2 mm, and none for an anchor with no image signal.

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage130:out/burden_feasibility_20261102:. \
    /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover -s out/burden_feasibility_20261102/causal/stage130 -p 'test_*.py'
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adni_anchors as A  # noqa: E402
import resolution_check as RC  # noqa: E402
import summary as S  # noqa: E402

SIZES = {"train": 80, "val": 30, "test": 30}


def blocks(x, k):
    n = x.shape[0] // k
    return x.reshape(n, k, n, k, n, k).mean((1, 3, 5))


def finish(x):
    brain = x != 0
    x[brain] = (x[brain] - x[brain].mean()) / x[brain].std()
    return x.astype(np.float16)


def toy(tmp):
    rng = np.random.default_rng(2)
    g = np.mgrid[0:48, 0:48, 0:48].astype(np.float32) - 23.5
    radius = np.sqrt((g ** 2).sum(0))
    # two stripe patterns along the first axis, period 3: equal variance, orthogonal, each zero over every 3-block.
    # Thickness sets their mix, so it never moves a scan's SD (which z-scoring would spread to every voxel), and block
    # means of 3 cancel both while block means of 2 keep them apart.
    first = np.array([1.0, 0.0, -1.0], dtype=np.float32)[np.arange(48) % 3][:, None, None].repeat(48, 1).repeat(48, 2)
    second = (np.array([1.0, -2.0, 1.0], dtype=np.float32) / np.sqrt(3))[np.arange(48) % 3][:, None, None]
    second = second.repeat(48, 1).repeat(48, 2)
    rows, ids = [], {}
    banks = {label: tmp / label for label in ("3mm", "2mm")}
    for path in banks.values():
        path.mkdir()
    count = 0
    for split, n in SIZES.items():
        ids[split] = [f"{100 + count + i:03d}_S_{2000 + count + i:04d}" for i in range(n)]
        count += n
        volumes = {label: {key: [] for key in RC.KEYS} for label in banks}
        for s in ids[split]:
            size, thickness = rng.normal(), rng.normal()
            r = 18 + 1.5 * size
            brain = radius < r
            shell = brain & (radius > r - 6)
            for key, (inner, cortex) in zip(RC.KEYS, ((1.0, 0.6), (0.7, 1.0))):
                x = np.where(brain, inner, 0.0).astype(np.float32)
                angle = 0.5 * thickness
                x[shell] = cortex + 0.5 * (np.cos(angle) * first[shell] + np.sin(angle) * second[shell])
                x[brain] += 0.02 * rng.normal(size=int(brain.sum()))
                volumes["3mm"][key].append(finish(blocks(x, 3)))
                volumes["2mm"][key].append(finish(blocks(x, 2)))
            rows.append({"subject": s, "pair_gap_days": "5", "icv": f"{1500 + 100 * size:.3f}",
                         "brain": f"{1000 + 70 * size + 5 * rng.normal():.3f}", "ventricle": f"{rng.normal():.3f}",
                         "hippocampus": f"{rng.normal():.3f}", "thickness": f"{2.5 + 0.1 * thickness:.4f}",
                         "wmh": f"{rng.normal():.3f}", "asymmetry": f"{rng.normal():.3f}"})
        for label, path in banks.items():
            np.save(path / f"{split}_ids.npy", np.array(ids[split]))
            for key in RC.KEYS:
                np.save(path / f"{split}_{key}.npy", np.stack(volumes[label][key]))
    with open(tmp / "anchors.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return banks


class Check(unittest.TestCase):
    def test_finds_the_fine_anatomy(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            banks = toy(tmp)
            with mock.patch.object(A, "BOOT", 200):
                report = RC.check(tmp / "out" / "check.json", tmp / "anchors.csv", None, banks, pca=False)
            voxels = report["results"]["voxels_linear"]
            for view in A.VIEWS:
                self.assertGreater(voxels[view]["thickness"]["diff"], 0.3)
                self.assertGreater(voxels[view]["thickness"]["lo"], 0.0)
                self.assertLess(abs(voxels[view]["hippocampus"]["diff"]), 0.3)  # no image signal at either size
                self.assertGreater(voxels[view]["icv"]["3mm"], 0.5)  # head size reads at both
            self.assertEqual(report["banks"]["3mm"]["shape"], [16, 16, 16])
            self.assertEqual(report["banks"]["2mm"]["shape"], [24, 24, 24])
            text = (tmp / "out" / "check.json").read_text()
            self.assertNotIn("_S_", text)
            result, out = S.read(tmp / "out" / "check.json")
            self.assertTrue(result["R"].startswith("gain"))
            self.assertIn("rule R:", out)

    def test_refuses_other_subjects(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            banks = toy(tmp)
            ids = np.load(banks["2mm"] / "val_ids.npy")
            np.save(banks["2mm"] / "val_ids.npy", ids[::-1])
            with self.assertRaises(SystemExit):
                RC.check(tmp / "check.json", tmp / "anchors.csv", None, banks, pca=False)

    def test_dual_ridge_is_ridge(self):
        from sklearn.linear_model import Ridge

        rng = np.random.default_rng(0)
        x_train, x_held = rng.normal(size=(60, 200)), rng.normal(size=(20, 200))
        y = np.column_stack([x_train[:, :3].sum(1), rng.normal(size=60)])
        k_train, k_held = RC.kernels(x_train, x_held)
        with mock.patch.object(RC, "SCALES", np.array([0.5])):
            pred, best = RC.dual_ridge(k_train, k_held, y)
        primal = Ridge(alpha=float(best[0])).fit(x_train, y).predict(x_held)
        np.testing.assert_allclose(pred, primal, atol=1e-6)

    def test_pca_readout_without_panel_check(self):
        """The cluster has no panel_check.py: the readout falls back to adni_anchors.predict's ridge half, unchanged."""
        rng = np.random.default_rng(1)
        x_train, x_held = rng.normal(size=(50, 8)), rng.normal(size=(20, 8))
        y = np.column_stack([x_train[:, 0] + 0.1 * rng.normal(size=50), rng.normal(size=50)])
        full = RC.pca_predict(x_train, x_held, y)  # panel_check is on the PC
        self.assertEqual(sorted(full), ["kernel", "linear"])

        def no_panel_check(*args):
            raise ModuleNotFoundError("No module named 'panel_check'")

        with mock.patch.object(A, "predict", no_panel_check):
            ridge_only = RC.pca_predict(x_train, x_held, y)
        self.assertEqual(sorted(ridge_only), ["linear"])
        np.testing.assert_allclose(ridge_only["linear"], full["linear"], atol=1e-10)

    def test_rule(self):
        cell = lambda d, lo: {"diff": d, "lo": lo}  # noqa: E731
        both = lambda d, lo: {v: cell(d, lo) for v in S.VIEWS}  # noqa: E731
        self.assertTrue(S.rule_r({"thickness": both(0.08, 0.01), "hippocampus": both(0.0, -0.05)}).startswith("gain"))
        self.assertTrue(S.rule_r({"thickness": both(0.01, -0.02), "hippocampus": both(0.015, -0.01)})
                        .startswith("no gain"))
        self.assertTrue(S.rule_r({"thickness": both(0.08, -0.01), "hippocampus": both(0.0, -0.05)})
                        .startswith("unresolved"))


if __name__ == "__main__":
    unittest.main()
