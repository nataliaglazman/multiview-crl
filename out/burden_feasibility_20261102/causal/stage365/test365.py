"""Tests of five365.py and read365.py on made-up numbers.   python -m unittest test365"""
import unittest

import numpy as np

import five365 as V
import read365 as R
import studies323 as D


class Five(unittest.TestCase):
    def test_the_share_by_hand(self):
        r = np.random.default_rng(1)
        n = 272
        u, v, pu, pv = (r.standard_normal((n, 3)) for _ in range(4))
        w = V.F.weights(n, 7)
        got = V.unread_both(w, u, v, pu, pv)
        self.assertEqual(got.shape, (1001, 3))
        for row in (0, 5):
            i = np.repeat(np.arange(n), w[row].astype(int))  # the resample written out person by person
            for j in range(3):
                a, b = u[i, j], v[i, j]
                want = ((a - pu[i, j]) * (b - pv[i, j])).sum() / ((a * b).sum() - a.sum() * b.sum() / n)
                self.assertAlmostEqual(got[row, j], want, places=10)
        np.testing.assert_allclose(V.unread_both(w, u, u, pu, pu), V.F.unread(w, u, pu))  # with one measure it is the old share

    def test_the_sets_are_stage_323s(self):
        r = np.random.default_rng(2)
        z = D.unit(r.standard_normal((982, 4)) @ r.standard_normal((4, 12)) + r.standard_normal((982, 12)))
        names = [f"m{j}" for j in range(12)]
        five, u, v, a, y = V.sets(z, names, [3, 9])
        for i, j in enumerate((3, 9)):
            own, want_u, want_v = D.several(z, j, names[j])
            np.testing.assert_array_equal(five[i], own)
            np.testing.assert_array_equal(u[:, i], want_u)
            np.testing.assert_array_equal(v[:, i], want_v)
            np.testing.assert_array_equal(a[:, 50 * i : 50 * i + 50], D.studies(z, names, j)["several"][1])
            np.testing.assert_array_equal(y[:, 50 * i : 50 * i + 50], D.studies(z, names, j)["several"][2])
        self.assertEqual(a.shape, (982, 100))


class Read(unittest.TestCase):
    def test_miss_and_guess(self):
        r = np.random.default_rng(3)
        price, share = 0.5 + 0.1 * r.random((1001, 84)), 0.3 + 0.5 * r.random((3, 1001, 84))
        v = R.read(price * share, price, share)
        self.assertLess(max(v["miss"]), 1e-12)
        self.assertGreater(v["better"][1], 0)
        self.assertAlmostEqual(v["correlation"][0], 1)
        v = R.read(price * share + np.array([0.01, 0.02, 0.09])[:, None, None], price, share)
        np.testing.assert_allclose(v["miss"], [0.02] * 3)  # the middle run
        np.testing.assert_allclose(v["signed"], [0.02] * 3)
        v = R.read(np.repeat(price[None] * 0.6, 3, 0), price, share)  # the found share is the same everywhere: the guess is right, the rule is not
        self.assertLess(max(v["guess"]), 1e-12)
        self.assertLess(v["better"][2], 0)

    def test_words(self):
        row = lambda lo, hi, better: {"miss": [(lo + hi) / 2, lo, hi], "better": [0.1, better, 0.2]}
        good, flat, wide, bad = row(0.01, 0.04, 0.001), row(0.01, 0.03, -0.001), row(0.03, 0.041, 0.01), row(0.041, 0.05, 0.01)
        for rows, word in (((good, good, good), "IT HOLDS"), ((good, flat, good), "ONLY ON AVERAGE"), ((good, wide, good), "UNCLEAR"), ((good, wide, flat), "UNCLEAR"), ((good, good, bad), "IT FAILS"),
                           ((wide, bad, flat), "IT FAILS")):
            self.assertEqual(R.verdict(dict(zip("ERA", rows)))[2], word)

    def test_checks(self):
        r = np.random.default_rng(4)
        keys = [("both", c) for c in ("R", "true", "X")] + [(h, "X") for h in ("T1", "FLAIR")]

        def made(both):
            price = 0.5 + 0.1 * r.random((1001, 4))
            u = np.full((1, 2, 1001, 4), 0.7)
            new = {"names": np.array(list("abcd")), "held": 272, "ways": ["as now", "a tenth"], "price": price, "unread u": u, "unread both": np.full((1, 2, 1001, 4), both)}
            return new, {"names": new["names"], "held": 272, "ways": ["as now", "same settings", "a tenth", "a hundredth"], "several price": price.copy(), "several unread": u[:, 0].copy()}

        pairs = {k: made({"true": 0.01, "X": 1.0}.get(k[1], 0.6)) for k in keys}
        run = lambda: R.checks({k: v[0] for k, v in pairs.items()}, {k: v[1] for k, v in pairs.items()})["passed"]
        self.assertTrue(all(run().values()))
        for key, side, name, by, says in ((("both", "R"), 1, "several price", 0.0011, "price"), (("both", "R"), 1, "several unread", 0.0011, "unread share of u"), (("both", "true"), 0, "unread both", 0.05, "left with the true five"),
                                          (("both", "X"), 0, "unread both", 0.06, "left with the people shuffled"), (("both", "X"), 0, "unread both", -0.06, "left with the people shuffled")):
            pairs[key][side][name] += by
            self.assertEqual([k for k, ok in run().items() if not ok], [says])
            pairs[key][side][name] -= by


if __name__ == "__main__":
    unittest.main()
