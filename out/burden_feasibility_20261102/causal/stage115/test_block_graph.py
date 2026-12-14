"""Tests for stage 115b's block_graph.py (synthetic data only; causal-learn as installed on the PC).

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage115/test_block_graph.py
"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "stage112"))
sys.path.insert(0, str(HERE.parents[1]))
import block_graph as B  # noqa: E402


class Tests(unittest.TestCase):
    def test_linear_matches_fisher_z_for_single_variables(self):
        rng = np.random.default_rng(0)
        n = 600
        z = rng.normal(size=(n, 2))
        x = z @ [0.5, 0.2] + rng.normal(size=n)
        y = 0.12 * x + z @ [0.1, 0.4] + rng.normal(size=n)
        c = np.corrcoef(np.column_stack([x, y, z]).T)
        fz = B.G.fisher_p if hasattr(B.G, "fisher_p") else None
        inv = np.linalg.inv(c)
        r = -inv[0, 1] / math.sqrt(inv[0, 0] * inv[1, 1])
        fisher = math.erfc(math.sqrt(n - 2 - 3) * abs(math.atanh(r)) / math.sqrt(2))
        mine = B.linear_p(x[:, None], y[:, None], z)
        self.assertLess(abs(math.log10(mine) - math.log10(fisher)), 0.15)
        self.assertIsNone(fz) if fz is None else None

    def test_linear_block_power_and_null(self):
        rng = np.random.default_rng(1)
        n = 500
        x = rng.normal(size=(n, 6))
        self.assertGreater(B.linear_p(x, rng.normal(size=(n, 1)), None), 0.01)
        y = (x[:, :1] * 0.3 + rng.normal(size=(n, 1)))
        self.assertLess(B.linear_p(x, y, None), 1e-4)

    def test_linear_rank_deficient_blocks(self):
        # code audit, 3 Dec: QR gave a zero column a direction, and with it a near-perfect correlation
        x = np.zeros((50, 1))
        y = x.copy()
        y[0] = 1
        self.assertEqual(B.linear_p(x, y, None), 1.0)
        rng = np.random.default_rng(5)
        n = 456
        a, b, z = rng.normal(size=(n, 3)), rng.normal(size=(n, 1)), rng.normal(size=(n, 2))
        self.assertEqual(B.linear_p(np.full((n, 1), 5.0), b, z), 1.0)  # constant: no residual variation
        self.assertEqual(B.linear_p(z[:, :1] * 2 + 1, b, z), 1.0)  # explained by Z entirely
        repeated = np.column_stack([a, a[:, :1], a[:, 1] - a[:, 2]])  # two redundant columns
        self.assertAlmostEqual(B.linear_p(repeated, b, z), B.linear_p(a, b, z), places=10)
        z_repeated = np.column_stack([z, z[:, :1]])  # a redundant conditioning column changes nothing
        self.assertAlmostEqual(B.linear_p(a, b, z_repeated), B.linear_p(a, b, z), places=10)

    def test_linear_full_rank_matches_qr(self):
        # on full-rank blocks the rank-aware test is the test stage 115b ran (QR bases, column counts)
        rng = np.random.default_rng(6)
        n = 456
        x, z = rng.normal(size=(n, 14)), rng.normal(size=(n, 4))
        y = 0.1 * x[:, :1] + 0.3 * z[:, :1] + rng.normal(size=(n, 1))
        zz = np.column_stack([np.ones(n), z])
        rx = x - zz @ np.linalg.lstsq(zz, x, rcond=None)[0]
        ry = y - zz @ np.linalg.lstsq(zz, y, rcond=None)[0]
        rho = np.linalg.svd(np.linalg.qr(rx)[0].T @ np.linalg.qr(ry)[0], compute_uv=False)
        stat = -(n - 1 - 4 - (14 + 1 + 1) / 2) * float(np.sum(np.log1p(-rho**2)))
        self.assertAlmostEqual(math.log10(B.linear_p(x, y, z)), math.log10(B.chi2.sf(stat, 14)), places=10)

    def test_kernel_sees_what_linear_misses(self):
        rng = np.random.default_rng(2)
        n = 400
        x = rng.normal(size=(n, 3))
        y = (x[:, :1] ** 2 - 1) + 0.3 * rng.normal(size=(n, 1))  # symmetric: no linear trace
        self.assertGreater(B.linear_p(x, y, None), 0.01)
        self.assertLess(B.kernel_p(x, y, None), 0.001)

    def test_kernel_has_power_on_a_wide_block(self):
        # causal-learn's default (empirical) width gave the same p for every variable against a 14-dim block
        rng = np.random.default_rng(4)
        n = 456
        block = rng.normal(size=(n, 4)) @ rng.normal(size=(4, 14)) + 0.5 * rng.normal(size=(n, 14))
        y = (0.4 * block[:, :1] + rng.normal(size=(n, 1)))
        self.assertLess(B.kernel_p(block, y, None), 1e-4)
        self.assertGreater(B.kernel_p(block, rng.normal(size=(n, 1)), None), 0.01)

    def test_block_pc_and_knowledge(self):
        rng = np.random.default_rng(3)
        n = 500
        tab = rng.normal(size=(n, 9))
        k = 5
        block = np.column_stack([np.tanh(tab[:, 0]) + 0.3 * rng.normal(size=n) for _ in range(k)])  # age -> image
        block[:, 1] = tab[:, 1] + 0.3 * rng.normal(size=n)  # sex -> image
        tab[:, 8] = block[:, 0] + block[:, 2] + 0.5 * rng.normal(size=n)  # image -> MMSE
        z = B.G.normal_scores(np.column_stack([tab, block]))
        for kind in ("linear", "kernel"):
            g, calls = B.discover(z, 0.01, "knowledge", kind)
            img = B.IMAGE
            adjacent = {B.NODES[i] for i in range(img) if g[i, img] != 0}
            self.assertTrue({"age", "male", "mmse"} <= adjacent, (kind, adjacent))
            for a in ("age", "male", "apoe4"):
                i = B.NODES.index(a)
                for v in range(len(B.NODES)):
                    self.assertFalse(g[i, v] == 1 and g[v, i] == -1, f"{kind}: arrow into {a}")
            self.assertGreater(calls, 0)

    def test_subsample_without_replacement(self):
        idx = B.subsample(570, 3)
        self.assertEqual(len(idx), 456)
        self.assertEqual(len(set(idx.tolist())), 456)


if __name__ == "__main__":
    unittest.main()
