"""Tests for stage 133's why_transfer.py (toy data only; no ADNI data).

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage133/test_why_transfer.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parents[1] / "stage90", HERE.parents[0] / "stage122", HERE):
    sys.path.insert(0, str(p))  # the pinned adni_anchors.py and adni_confounding.py (this folder's) come first
import adni_anchors as A  # noqa: E402
import test_stage122 as T122  # noqa: E402
import why_transfer as W  # noqa: E402


class CrossView(unittest.TestCase):
    def test_shared_and_view_specific(self):
        rng = np.random.default_rng(0)
        shared = rng.normal(size=(400, 4))
        mix = rng.normal(size=(4, 6))
        v1 = np.tanh(shared @ mix) + 0.05 * rng.normal(size=(400, 6))
        v2 = shared @ rng.normal(size=(4, 6)) + 0.05 * rng.normal(size=(400, 6))
        self.assertGreater(W.cross_view_cv(v1, v2)["kernel"], 0.8)
        style = rng.normal(size=(400, 6))
        self.assertLess(W.cross_view_cv(style, v2)["kernel"], 0.1)
        half = np.column_stack([v1[:, :3], style[:, :3]])
        self.assertTrue(0.3 < W.cross_view_cv(half, v2)["kernel"] < 0.7)


class Style(unittest.TestCase):
    def test_zscoring_removes_gain_and_bias(self):
        rng = np.random.default_rng(1)
        mask = np.zeros((8, 8, 8), bool)
        mask[1:7, 1:7, 1:7] = True

        def scans(n):
            anatomy = rng.normal(size=(n, 3))
            base = anatomy @ rng.normal(size=(3, mask.sum())) * 0.1 + np.linspace(0.3, 1.0, mask.sum())
            gain, bias, noise = rng.uniform(0.7, 1.3, n), rng.uniform(-0.1, 0.1, n), rng.uniform(0.01, 0.06, n)
            x = np.zeros((n, 8, 8, 8), np.float32)
            x[:, mask] = gain[:, None] * base + bias[:, None] + noise[:, None] * rng.normal(size=base.shape)
            return x, np.column_stack([gain, bias, noise])

        train, _ = scans(300)
        test, targets = scans(300)
        old = W.COMPONENTS
        W.COMPONENTS = 8
        try:
            raw, _ = W.summaries(train, test, False)
            z, _ = W.summaries(train, test, True)
        finally:
            W.COMPONENTS = old
        r_raw, r_z = W.ridge_r2_cv(raw, targets), W.ridge_r2_cv(z, targets)
        self.assertGreater(min(r_raw[:2]), 0.5)
        self.assertLess(max(r_z[:2]), 0.1)


class Project(unittest.TestCase):
    def test_it_removes_linear_predictability(self):
        rng = np.random.default_rng(2)
        t = rng.normal(size=(500, 2))
        block = np.column_stack([t @ rng.normal(size=(2, 5)), rng.normal(size=(500, 3))])
        out = W.project_out(block, t)
        self.assertLess(W.linear_r2(out[:400], t[:400], out[400:], t[400:]), 0.05)
        self.assertEqual(out.shape, block.shape)


class Control(unittest.TestCase):
    def test_the_sets(self):
        picks = A.PICKS
        A.PICKS = {16: ("toy16", 7), 20: ("toy20", 9)}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                T122.toy(tmp)
                W.control(tmp / "score.json", tmp / "anchors.csv", None, None,
                          {"toy16": tmp / "toy16.npz", "toy20": tmp / "toy20.npz"},
                          {"toy16": tmp / "toy16_floor.npz", "toy20": tmp / "toy20_floor.npz"}, [tmp / "charts"], None,
                          3, 2, adnimerge=tmp / "adnimerge.csv")
                g = json.loads((tmp / "score.json").read_text())["effects"]["all"]["rbf"]["G"]
                for key in ("anchors-ventricle", "anchors-icv", "20/code-ventricle/T1", "20/code-anchors/FLAIR"):
                    self.assertIn(key, g)
                self.assertGreater(g["20/code/T1"]["removed"], g["20/code-anchors/T1"]["removed"])
        finally:
            A.PICKS = picks


if __name__ == "__main__":
    unittest.main()
