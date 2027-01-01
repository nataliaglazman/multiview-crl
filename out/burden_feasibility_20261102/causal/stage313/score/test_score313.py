"""Stage 313's tests of the rules' words and of the fair cut. Made-up data only.
    PYTHONPATH=.:../../stage311 python -m unittest -q test_score313"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import score313 as Z
import split311 as X
import split313 as Y
import stop313


def codes(rng, n_tr=260, n_new=140, units=12, planted=(0, 1), swapped=False):
    """R1, P1, Rstop, ae512: common content; .08 of planted detail in R1's codes at ``planted``. swapped: P1 holds it, but only in its
    FLAIR code, and R1 only in its T1 code."""
    n = n_tr + n_new
    c, f = rng.standard_normal((n, 3)), rng.standard_normal((n, 2))
    who = {("R1", v) for v in planted} if not swapped else {("R1", 0), ("P1", 1)}
    out = {}
    for kind in ("R1", "P1", "Rstop", "ae512"):
        out[kind] = {}
        for s in X.SEEDS:
            sides = []
            for v in range(2):
                z = c @ rng.standard_normal((3, units)) + .3 * rng.standard_normal((n, units))
                if (kind, v) in who:
                    t = f @ np.linalg.qr(rng.standard_normal((units, 2)))[0].T
                    z = z + np.sqrt(.08 / .92 * X.ss(z) / X.ss(t)) * t
                sides.append(X.standardized(z[:n_tr], z[n_tr:]))
            out[kind][s] = tuple(np.stack([p[i] for p in sides]) for i in (0, 1))
    return out


class Cut(unittest.TestCase):
    def read(self, c, kind="R1", other="P1", **kw):
        labels, counts = X.fold_labels(260), X.resample_counts(140, 100)
        per = {}
        for s in X.SEEDS:
            got, _, _ = Y.target(c, kind, other, s, 0, labels, counts, **kw)
            for k, v in got.items():
                per.setdefault(k, {})[(s, 0)] = v
        return {k: X.over_seeds(v)[0] for k, v in per.items()}

    def test_planted_in_both(self):
        r = self.read(codes(np.random.default_rng(1)))
        self.assertGreater(r["only"], .04)
        self.assertGreater(r["from_other_scan"] / r["only"], .7)
        self.assertGreater(r["excess"], .02)
        self.assertAlmostEqual(r["coarse"] + r["other"] + r["only"] + r["rest"], 1, places=2)
        self.assertLess(self.read(codes(np.random.default_rng(1)), "P1", "R1", control=False)["only"], .01)

    def test_planted_in_one(self):
        r = self.read(codes(np.random.default_rng(2), planted=(0,)), control=False)
        self.assertGreater(r["only"], .04)
        self.assertLess(r["from_other_scan"] / r["only"], .2)

    def test_swapped_is_not_missing(self):
        """What P1 holds in its FLAIR code is not missing from P1: the fair cut takes it out, stage 311's cut does not."""
        r = self.read(codes(np.random.default_rng(3), swapped=True), control=False, old_cut=True)
        self.assertLess(r["only"], .01)
        self.assertGreater(r["only_old_cut"], .04)

    def test_copy(self):
        """Gate P: a full-strength copy in P1's codes takes R1's own part away; the codes given are not changed."""
        c = codes(np.random.default_rng(1))
        before = c["P1"][1][0].copy()
        r = self.read(c, control=False, copies=(1, .001))
        self.assertLess(r["only_copy_1"] / r["only"], .5)
        self.assertGreater(r["only_copy_0.001"] / r["only"], .5)
        np.testing.assert_array_equal(before, c["P1"][1][0])
        part = tuple(np.random.default_rng(2).standard_normal((n, 12)) for n in (260, 140))
        got = Y.with_copy(c, "P1", [1, 2], 0, part, .5, (42, 0))["P1"]
        np.testing.assert_array_equal(got[42][0], c["P1"][42][0])  # the target's seed is left alone
        np.testing.assert_array_equal(got[1][0][1], c["P1"][1][0][1])  # and so is the other scan type
        self.assertGreater(np.abs(got[1][0][0] - c["P1"][1][0][0]).max(), .1)

    def test_target_seed_is_never_a_partner(self):
        c, seen = codes(np.random.default_rng(4)), []
        kept = Y.both, X.join
        try:
            Y.both = lambda codes, picks: seen.append([p[1] for p in picks]) or kept[0](codes, picks)
            X.join = lambda codes, picks, v: seen.append([p[1] for p in picks]) or kept[1](codes, picks, v)
            Y.target(c, "R1", "P1", 42, 0, X.fold_labels(260), X.resample_counts(140, 10), narrow=("Rstop",))
        finally:
            Y.both, X.join = kept
        self.assertGreater(len(seen), 10)
        self.assertTrue(all(42 not in p for p in seen))


class Average(unittest.TestCase):
    def test_averaged_code(self):
        """Two scan types with separate noise and other scales: each is standardized on the training people, then averaged."""
        rng = np.random.default_rng(5)
        same = rng.standard_normal((90, 4))
        x = np.stack([same + .5 * rng.standard_normal((90, 4)), 7 * (same + .5 * rng.standard_normal((90, 4))) + 3])
        kind, units, parent, tr, new = Z.averaged(("code", 4, None, x[:, :60], x[:, 60:]))
        self.assertEqual((kind, units, parent, tr.shape, new.shape), ("code", 4, None, (2, 60, 4), (2, 30, 4)))
        np.testing.assert_array_equal(tr[0], tr[1])
        by_hand = sum((x[v, 60:] - x[v, :60].mean(0)) / x[v, :60].std(0) for v in (0, 1)) / 2
        np.testing.assert_allclose(new[0], by_hand, atol=1e-9)


class Words(unittest.TestCase):
    def test_rule_1(self):
        w = lambda *a: Y.rule_1(*a, f=.001, line=.02)
        self.assertEqual(w(.03, .025, .01), "yes")
        self.assertEqual(w(.02, .015, .01), "yes")
        self.assertEqual(w(.015, .01, .01), "a trace")
        self.assertEqual(w(.03, .001, .01), "no")
        self.assertEqual(w(.03, .025, 0), "not more than another run would miss")

    def test_rule_2(self):
        self.assertEqual([Y.rule_2(*a) for a in ((.01, .001, .02), (.02, -.001, .04), (.009, .008, .01), (-.01, -.02, -.001), (-.02, -.04, .001))],
                         ["contrastive", "unresolved", "about the same", "rebuilding", "unresolved"])

    def test_rule_3(self):
        self.assertEqual([Y.rule_3(*a) for a in ((.5, .26, .7), (.5, .25, .7), (.25, .1, .49), (.25, .1, .5), (.4, .3, .5))],
                         ["both scans", "partly", "one scan type", "partly", "partly"])

    def test_rule_4(self):
        self.assertEqual([Y.rule_4(*a) for a in ((.75, .51, 1.1), (.75, .5, 1.1), (.25, .1, .49), (.25, .1, .5), (.5, .4, .6))],
                         ["keeps it", "keeps part", "loses it", "keeps part", "keeps part"])

    def test_gate_p(self):
        self.assertEqual(Y.gate_p({1: .1, .5: .3, .25: .5, .125: .8}), (True, .25))
        self.assertEqual(Y.gate_p({1: .6, .5: .3}), (False, None))  # a stronger copy that is missed ends the search
        self.assertEqual(Y.gate_p({1: .1, .5: .7, .25: .2}), (True, 1))
        self.assertEqual([Y.bound(*a)[:5] for a in ((True, .125), (True, .25), (True, .5), (True, 1), (False, None))], ["drops", "drops", "holds", "holds", "may h"])

    def test_stop(self):
        v = {k: 1.0 for k in range(0, 20001, 2000)}
        v.update({0: .1, 8000: .5, 10000: .5})
        self.assertEqual(stop313.stop(v), 8000)  # the earlier on a tie, never step 0
        with self.assertRaises(SystemExit):
            stop313.stop({k: x for k, x in v.items() if k != 6000})

    def test_logged(self):
        log = "step    50 global 5.042 recon 0.734 2.15s/step\nstep   500 global 1.0 recon 0.5 2s/step\nstep 20000 val top-1 0.9 | {'recon': 9}\nstep 20000 global 7.1 recon 0.169 2.0s/step\n"
        self.assertEqual([Z.logged(log, "recon", 50), Z.logged(log, "recon", 20000), Z.logged(log, "global", 50)], [.734, .169, 5.042])


if __name__ == "__main__":
    unittest.main()
