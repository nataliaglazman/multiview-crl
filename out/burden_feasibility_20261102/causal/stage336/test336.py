"""Stage 336's tests (made-up numbers)."""
import unittest

import numpy as np

import swap336 as W


def gap(point, lo, hi, pairs=None):
    return {"point": point, "interval": [lo, hi], "pairs": pairs or [point] * 9}


class Swap(unittest.TestCase):
    def test_mapping_is_ridge_cv(self):
        from sklearn.linear_model import RidgeCV

        r = np.random.default_rng(0)
        for n, u in ((300, 60), (40, 60), (60, 60)):  # more people than units, fewer, as many
            a, new = r.standard_normal((n, u)) * 3 + 1, r.standard_normal((20, u)) * 3 + 1
            b = a @ r.standard_normal((u, 30)) + 4 * r.standard_normal((n, 30)) + 5
            x, z = W.scaled(a, new)
            want = RidgeCV(alphas=W.MAP_PENALTIES, alpha_per_target=True).fit(x, b).predict(z)
            np.testing.assert_allclose(W.mapped(a, b, new), want, atol=1e-6)

    def test_resamples(self):
        import adni_anchors as A

        r = np.random.default_rng(1)
        y, p, i = r.standard_normal((50, 4)) + 9, r.standard_normal((50, 4)) + 9, r.integers(0, 50, (100, 50))
        np.testing.assert_allclose(W.boot_r2(y, p, i), A.boot_r2(y, p, i), atol=1e-9)

    def test_new_people_do_not_touch_each_other(self):
        r = np.random.default_rng(2)
        fit, new, y = r.standard_normal((2, 80, 10)), r.standard_normal((2, 12, 10)), r.standard_normal((80, 3))
        import core281 as C

        p = C.predict_k("wide")
        a, b = W.one_run(fit, new, y, p, extras=False), W.one_run(fit, new[:, :5], y, p)
        for way in a:
            np.testing.assert_allclose(a[way][:, :5], b[way], atol=1e-9)

    def test_direction_and_sign(self):
        """A model whose two scan types are the same code loses nothing without a mapping; one that is unrelated loses all."""
        r = np.random.default_rng(3)
        z = r.standard_normal((400, 8))
        y = z @ r.standard_normal((8, 5)) + r.standard_normal((400, 5))
        import core281 as C

        idx, p = np.random.default_rng(0).integers(0, 100, (50, 100)), C.predict_k("wide")
        cell = {}
        for name, code in (("same", np.stack([z, z])), ("apart", np.stack([z, r.standard_normal(z.shape)]))):
            s = W.scores(W.one_run(code[:, :300], code[:, 300:], y[:300], p, extras=True), y[300:], idx)
            cell[name] = {w: W.means(*x, np.arange(5)) for w, x in s.items()}
        self.assertAlmostEqual(cell["same"]["same"][0], cell["same"]["nomap"][0], places=6)
        self.assertAlmostEqual(cell["same"]["same"][0], cell["same"]["swap"][0], places=2)
        self.assertLess(cell["apart"]["swap"][0], .1)
        g = W.gaps({s: cell["same"] for s in W.SEEDS}, {s: cell["apart"] for s in W.SEEDS})
        self.assertGreater(g["swapped"]["point"], 0)
        self.assertGreater(g["loss"]["point"], 0)
        g = W.gaps({s: cell["apart"] for s in W.SEEDS}, {s: cell["same"] for s in W.SEEDS})
        self.assertLess(g["loss"]["point"], 0)

    def test_words(self):
        yes, no, wide, minus = gap(.03, .01, .05), gap(.0, -.01, .01), gap(.01, -.01, .03), gap(-.03, -.05, -.01)
        for loss, swapped, start in ((yes, yes, "Contrastive carries"), (yes, no, "Contrastive loses less"), (no, yes, "Contrastive reads better"),
                                     (minus, yes, "The autoencoder"), (no, no, "No difference"), (no, wide, "Unresolved"), (wide, no, "Unresolved"), (yes, minus, "Unresolved")):
            self.assertTrue(W.verdict({"loss": loss, "swapped": swapped}).startswith(start), (loss, swapped))
        self.assertEqual(W.counts(gap(.019, .01, .03)), "neither")
        self.assertEqual(W.counts(gap(.03, -.001, .05)), "neither")
        self.assertEqual(W.counts(gap(.03, .01, .05, [.03] * 8 + [-.001])), "neither")


if __name__ == "__main__":
    unittest.main()
