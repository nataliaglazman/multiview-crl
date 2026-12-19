"""Stage 271's tests (made-up data and small bank reads; about a minute).

    cd causal/stage271 && python -m unittest test_271
"""

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core271 as K  # noqa: E402
import score271 as SC  # noqa: E402


class Reader(unittest.TestCase):
    def test_equals_crop_gate(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((300, 4))
        y = np.column_stack([np.tanh(x[:, 0]) + 0.3 * rng.standard_normal(300), rng.standard_normal(300)])
        mine = K.kernel_r2_multi(x, y)
        ref = np.array([K.G.kernel_r2(x, y[:, j]) for j in range(2)])
        self.assertLess(np.abs(mine - ref).max(), 1e-9)


class Truth(unittest.TestCase):
    def test_band(self):
        reads = {"T1": [0.5, 0.12, 0.0, 0.2, 0.05, 0.14, 0.3], "FLAIR": [0.4, 0.2, 0.06, 0.05, 0.02, 0.13, 0.3]}
        self.assertEqual(K.status_from_reads(reads), ["in", "border", "out", "border", "out", "in", "in"])

    def test_pair_truth(self):
        si = ["in", "in", "out", "border", "in", "out", "in"]
        sj = ["in", "out", "in", "in", "border", "out", "in"]
        self.assertEqual(K.pair_truth(si, sj), ((0, 6), (1, 2)))

    def test_codex_table(self):
        st = K.status_from_sets(K.step_a_sets())
        kinds = {}
        for i, j in K.pairs():
            k = K.kind_of(K.pair_truth(st[i], st[j])[0])
            kinds[k] = kinds.get(k, 0) + 1
        self.assertEqual(kinds, {"global+thickness+sulcal": 84, "global+thickness+sulcal+temporal": 21,
                                 "global+temporal": 7, "global": 7, "global+burden": 1})


class Verdict(unittest.TestCase):
    def test_pair_verdict(self):
        reads = [{0: 0.8, 3: 0.05}, {0: 0.75, 3: 0.09}, {0: 0.9, 3: 0.0}, {0: 0.71, 3: 0.02}]
        self.assertEqual(K.pair_verdict((0,), (3,), reads, {0: 1.0}), (True, [], []))
        reads[1][3] = 0.10
        self.assertEqual(K.pair_verdict((0,), (3,), reads, {0: 1.0}), (False, [], [3]))
        reads[1][3] = 0.0
        reads[2][0] = 0.69
        self.assertEqual(K.pair_verdict((0,), (3,), reads, {0: 1.0}), (False, [0], []))

    def test_rule_words(self):
        w = ("yes", "no")
        self.assertEqual(SC.verdict_shares([(0.9, 0.85)] * 4 + [(0.2, 0.2)], w), "yes")
        self.assertEqual(SC.verdict_shares([(0.9, 0.5)] * 4 + [(0.9, 0.9)], w), "no")
        self.assertEqual(SC.verdict_shares([(0.9, 0.7)] * 5, w), "unresolved")
        self.assertEqual(SC.verdict_shares([(0.81, 0.8)], w), "yes")
        self.assertEqual(SC.verdict_delta([(-0.05, -0.1)] * 4 + [(-0.5, 0)], w), "yes")
        self.assertEqual(SC.verdict_delta([(-0.2, 0.0)] * 4 + [(0, 0)], w), "no")
        self.assertEqual(SC.verdict_gate(96, 120), "passes its ceiling")
        self.assertEqual(SC.verdict_gate(95, 120), "fails its ceiling")


class Residuals(unittest.TestCase):
    def test_mean_independent(self):
        rng = np.random.default_rng(0)

        def draw(n):
            a = rng.standard_normal(n)
            b = np.tanh(a) + 0.5 * rng.standard_normal(n)
            c = rng.standard_normal(n)
            return np.column_stack([a, b, c])

        res = K.Residualizer(draw(600), draw(300))
        r_b = res.r(1, (0,))
        self.assertLess(K.kernel_r2_multi(res.s_test[:, [0]], r_b)[0], 0.03)  # any function of a reads ~0
        self.assertGreater(np.corrcoef(r_b, res.s_test[:, 1])[0, 1], 0.5)  # sqrt(.25 / .64) = .63 expected
        self.assertTrue(np.allclose(res.w(2, (2,)), res.s_test[:, 2]))  # nothing else shared: itself


class Methods(unittest.TestCase):
    def test_heads_and_alignment(self):
        import torch

        import heads271 as H

        rng = np.random.default_rng(1)
        n = 256
        s, u, w = rng.standard_normal((3, n))
        mk = lambda a, b: np.stack([np.column_stack([a, b, a * b]) + 0.05 * rng.standard_normal((n, 3))
                                    for _ in range(2)]).astype(np.float32)
        inputs = {"g00": mk(s, u), "g01": mk(s, w)}
        model, losses = H.train(inputs, [("g00", "g01")], [2], 0, "cpu", steps=60)
        self.assertEqual(losses.shape, (1,))
        emb = H.embed(model, inputs, [("g00", "g01")], "cpu")
        self.assertEqual(emb[0][1][0].shape, (n, 2))
        out = torch.zeros(2, 1, n, 3)
        x = torch.randn(n)
        out[0, 0, :, 0], out[1, 0, :, 0] = x, x  # one unit identical across sides, the other masked
        self.assertLess(float(H.alignment(out, torch.tensor([[1.0, 0.0, 0.0]]))), 1e-6)

    def test_cca(self):
        rng = np.random.default_rng(2)
        n = 1000
        s, u, w = rng.standard_normal((3, n))
        qa, qb = (np.linalg.qr(rng.standard_normal((2, 2)))[0] for _ in range(2))  # well-conditioned mixings
        a = np.stack([np.column_stack([s, u]) @ qa + 0.05 * rng.standard_normal((n, 2)) for _ in range(2)])
        b = np.stack([np.column_stack([s, w]) @ qb + 0.05 * rng.standard_normal((n, 2)) for _ in range(2)])
        emb = K.cca_embed({"i": a, "j": b}, {"i": a, "j": b}, [("i", "j")], [1])
        self.assertGreater(abs(np.corrcoef(emb[0][0][0][:, 0], s)[0, 1]), 0.99)
        self.assertGreater(abs(np.corrcoef(emb[0][1][1][:, 0], s)[0, 1]), 0.99)


class Run(unittest.TestCase):
    def test_adni_rows_and_remix(self):
        import run271 as R

        rows = R.adni_rows()
        self.assertEqual((len(rows), len(set(rows)), bool(np.all(np.diff(rows) > 0))), (1121, 1121, True))
        rng = np.random.default_rng(4)
        tr = {c: rng.standard_normal((2, 400, 8)) for c in K.PARCELS}
        te = {c: rng.standard_normal((2, 200, 8)) for c in K.PARCELS}
        a, b = R.remixed(tr, te)
        lin = K.linear_r2(a["g00"][0], tr["g00"][0])
        self.assertLess(lin, 0.9)  # curved
        self.assertGreater(lin, 0.4)


if __name__ == "__main__":
    unittest.main()
