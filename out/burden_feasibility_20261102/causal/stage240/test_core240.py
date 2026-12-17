"""Stage 240's statistic (core240.py) and simulation (noise240.py) on small stand-ins; torch-free, no ADNI data.

    PYTHONPATH=<stage240>:<stage187>:<stage219>:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        python -m unittest test_core240
"""

import unittest

import numpy as np

import adni_anchors as A
import code_to_code as T
import core240 as C
import memorisation as MEM
import recross as RC


def interval(point, lo, hi):
    return {"point": point, "lo": lo, "hi": hi}


class Resamples(unittest.TestCase):
    def test_counts_match_adni_anchors(self):
        rng = np.random.default_rng(0)
        for n in (37, 120):
            y = rng.standard_normal((n, 9)) + 2.0
            p = 0.6 * y + rng.standard_normal((n, 9))
            idx = A.boot_indices(n, seed=C.SEED)
            np.testing.assert_allclose(C.boot_r2(y, p, C.counts_of(idx, n)), A.boot_r2(y, p, idx), atol=1e-9)

    def test_shape_mismatch_refused(self):
        with self.assertRaises(ValueError):
            C.boot_r2(np.zeros((5, 2)), np.zeros((5, 3)), np.ones((4, 5)))


class JointCrossFit(unittest.TestCase):
    def test_tables_together_equal_tables_apart(self):
        rng = np.random.default_rng(1)
        n = 150
        x = rng.standard_normal((n, 6))
        y1 = np.tanh(x[:, :2]) @ rng.standard_normal((2, 5)) + rng.standard_normal((n, 5))
        y2 = x[:, 3:4] + rng.standard_normal((n, 4))
        folds = T.fold_list(n)
        _, p1 = RC.cross_predict(x, y1, folds, standardize_y=False)
        _, p2 = RC.cross_predict(x, y2, folds, standardize_y=False)
        _, p12 = RC.cross_predict(x, np.hstack([y1, y2]), folds, standardize_y=False)
        for ro in p12:
            np.testing.assert_allclose(p12[ro], np.hstack([p1[ro], p2[ro]]), atol=1e-10)


class Representations(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.parts = {s: {"whole": (rng.standard_normal((2, 50, 4)), rng.standard_normal((2, 20, 4))),
                          "shared": (rng.standard_normal((2, 50, 4)), rng.standard_normal((2, 20, 4))),
                          "own": (rng.standard_normal((2, 50, 4)), rng.standard_normal((2, 20, 4)))}
                      for s in (42, 1, 2)}

    def test_joined_keeps_seed_order(self):
        tr, ne = C.joined(self.parts)
        self.assertEqual(tr.shape, (2, 50, 12))
        self.assertEqual(ne.shape, (2, 20, 12))
        np.testing.assert_array_equal(tr[:, :, 4:8], self.parts[1]["whole"][0])

    def test_top_components_fitted_on_training_rows(self):
        tr, ne = C.joined(self.parts)
        a, b = C.top_components(tr, ne, k=5)
        self.assertEqual(a.shape, (2, 50, 5))
        self.assertEqual(b.shape, (2, 20, 5))
        for v in range(2):
            np.testing.assert_allclose(a[v].mean(0), 0, atol=1e-12)
            cov = a[v].T @ a[v]
            np.testing.assert_allclose(cov - np.diag(np.diag(cov)), 0, atol=1e-9)
            self.assertTrue(np.all(np.diff(np.diag(cov)) <= 1e-9))

    def test_derived_labels(self):
        reps = C.derived(self.parts, prefix="CV_")
        self.assertEqual(sorted(reps), sorted([f"CV_{p}_s{s}" for p in "SO" for s in (42, 1, 2)] + ["CV_J", "CV_J20"]))
        self.assertEqual(reps["CV_J20"][1], C.TOP)
        self.assertNotIn("O_s1", C.derived(self.parts, own=False))

    def test_split_is_stage_188s(self):
        rng = np.random.default_rng(3)
        codes = MEM.simulated_codes("both", rng, n_train=60, n_new=25, units=8, content=7, own=2)
        labels = MEM.fold_labels(60)
        parts, _ = C.split(codes, labels)
        ref, _ = MEM.decompose(codes, 1, labels)
        for name in MEM.PARTS:
            for half in range(2):
                np.testing.assert_array_equal(parts[1][name][half], ref[name][half])


class Rules(unittest.TestCase):
    def test_rule_k(self):
        m = 0.01
        self.assertEqual(C.verdict_k(interval(0.005, -0.002, 0.012), m), "keeps")
        self.assertEqual(C.verdict_k(interval(-0.009, -0.029, 0.01), m), "keeps")
        self.assertEqual(C.verdict_k(interval(-0.009, -0.031, 0.01), m), "unresolved")
        self.assertEqual(C.verdict_k(interval(-0.01, -0.02, -0.001), m), "loses")
        self.assertEqual(C.verdict_k(interval(-0.02, -0.04, 0.001), m), "unresolved")

    def test_rule_j(self):
        m = 0.01
        self.assertEqual(C.verdict_j(interval(0.01, 0.001, 0.02), m), "adds")
        self.assertEqual(C.verdict_j(interval(0.012, -0.001, 0.025), m), "unresolved")
        self.assertEqual(C.verdict_j(interval(0.009, -0.01, 0.029), m), "adds nothing")
        self.assertEqual(C.verdict_j(interval(0.009, -0.01, 0.031), m), "unresolved")
        self.assertEqual(C.verdict_j(interval(-0.03, -0.05, -0.01), m), "dilutes")
        self.assertEqual(C.verdict_j(interval(-0.03, -0.05, 0.001), m), "adds nothing")

    def test_gate_sj_and_margin(self):
        m = {"J": {"heldout": {"point": 0.17}}, "J20": {"heldout": {"point": 0.19}}}
        self.assertTrue(C.gate_sj(m))
        m["J"]["heldout"]["point"] = 0.1699
        self.assertFalse(C.gate_sj(m))
        self.assertEqual(C.margin([-0.01, -0.005, 0.0]), C.FLOOR)
        self.assertAlmostEqual(C.margin(np.linspace(0, 0.1, 101)), 0.095)

    def test_readings(self):
        self.assertIn("reproduce", C.reading("keeps", "adds nothing"))
        self.assertEqual(C.reading("keeps", "adds"), "each seed holds anatomy the others lack")
        self.assertTrue(C.reading("loses", "adds").startswith(C.reading("keeps", "adds")))
        self.assertEqual(C.reading("unresolved", "adds"), "described as it comes")


class Anatomy(unittest.TestCase):
    def test_statistics_on_a_stand_in(self):
        rng = np.random.default_rng(4)
        n_tr, n_he, m = 80, 40, 12
        n = n_tr + n_he
        lat, sp = rng.standard_normal((n, 3)), rng.standard_normal((n, 6))
        x = lat @ rng.standard_normal((3, m)) + 1.5 * sp[:, np.arange(m) % 6] + 0.5 * rng.standard_normal((n, m))

        def rep(content, noise):
            z = np.stack([content @ rng.standard_normal((content.shape[1], 8)) + noise * rng.standard_normal((n, 8))
                          for _ in range(2)])
            return ("code", 8, None, z[:, :n_tr], z[:, n_tr:])

        both = np.hstack([lat, sp])
        reps = {"W_s1": rep(both, 0.1), "W_s2": rep(both, 0.1), "S_s1": rep(lat, 0.3), "S_s2": rep(lat, 0.3),
                "image": rep(both, 0.05)}
        out = C.anatomy(reps, np.arange(n_tr), np.arange(n_he), x[:n_tr], x[n_tr:],
                        {"W": ["W_s1", "W_s2"], "S": ["S_s1", "S_s2"]}, {"K": ("S", "W")},
                        names=[f"m{j}" for j in range(m)], log=lambda *_: None)
        for key, _ in C.TABLES:
            blk = out[key]
            for s in C.SETS:
                d = blk["delta"]["K"][s]
                self.assertAlmostEqual(d["point"], blk["M"]["S"][s]["point"] - blk["M"]["W"][s]["point"], places=12)
                self.assertLessEqual(d["lo"], d["hi"])
            self.assertGreater(blk["readable"], 0)
            self.assertLessEqual(len(blk["movers"]["K"]), C.MOVERS)
            self.assertLess(blk["delta"]["K"]["heldout"]["point"], 0)


if __name__ == "__main__":
    unittest.main()
