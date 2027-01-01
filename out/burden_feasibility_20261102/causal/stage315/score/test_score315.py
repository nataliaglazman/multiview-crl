"""Stage 315's tests: the rules' words, the averages and the signs. Made-up data only.
    PYTHONPATH=.:../../stage313/score:../../stage311 python -m unittest -q test_score315"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import score313 as Z
import score315 as Q
import split311 as X


class Words(unittest.TestCase):
    def test_rule_2(self):
        w = lambda *a: Q.rule_2(*a, .01)
        self.assertEqual([w(.01, .001, .02), w(.02, -.001, .04), w(.009, .008, .01), w(-.01, -.02, -.001), w(-.02, -.04, .001), w(-.009, -.01, -.008)],
                         ["contrastive ahead", "about even", "about even", "autoencoder ahead", "about even", "about even"])
        self.assertEqual(Q.rule_2(.04, .03, .05, .05), "about even")  # lesion load's margin

    def test_rule_3(self):
        w = lambda *a: Q.rule_3(*a, .01)
        self.assertEqual([w(.01, .001, .02), w(.02, 0, .04), w(-.01, -.02, -.001), w(-.01, -.02, 0)],
                         ["the contrastive lead grows", "no clear change", "it shrinks", "no clear change"])


class Tables(unittest.TestCase):
    def test_one_change_at_a_time(self):
        """Each pair has one width; the arms compare the two losses at that width; stage 313's narrower models keep their names."""
        self.assertEqual({Z.UNITS[k] for k in Q.PAIR[512][:2]}, {512})  # P1 at R1's step is read by stage 313 only
        for w in Q.NARROW:
            c, a, t = Q.PAIR[w]
            self.assertEqual({Z.UNITS[k] for k in (c, a, t)}, {w})
            self.assertEqual([Z.ARMS[k][:3] for k in (c, a, c + "t", t)], [(c, a, True), (a, c, True), (c, t, True), (t, c, True)])
            self.assertEqual(Z.WIDTHS[c], w)
        self.assertEqual(set(Z.COPIES), {k for w in Q.NARROW for k in Q.PAIR[w][:2]})
        self.assertEqual(Z.COARSE, {})
        self.assertEqual(set(Q.READ_313) | set(Q.READ_HERE), {k for kinds in Q.PAIR.values() for k in kinds})
        self.assertTrue(set(Q.READ_313) <= set(Z.READ_KINDS))

    def test_paths(self):
        """The autoencoder is read at its own stop, then at its twin's; stage 313's files are where stage 313 puts them."""
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp)
            for d in ("stage313", "stage315"):
                (a / d / "stops").mkdir(parents=True)
            for s in X.SEEDS:
                for k, text in (("P1", "8000 16000"), ("R256", "4000"), ("R128", "6000"), ("R64", "2000")):
                    (a / f"stage313/stops/{k}_s{s}.txt").write_text(text + "\n")
                for w in Q.NARROW:
                    (a / f"stage315/stops/P{w}_s{s}.txt").write_text(f"{10000 + w} {4000 + w}\n")
            kept, Q._paths_313 = Q._paths_313, lambda adni: {"R1": {}}
            try:
                got = Q.paths(a)
            finally:
                Q._paths_313 = kept
        f, step = got["P128"][1]
        self.assertEqual((str(f).split("/adni_")[1], step, f.parent.parent.name), ("n4_192_codebatch_predict0_c128_20k_j3_aerecon5_scanonly_s1_step10128.npz", 10128, "stage315"))
        self.assertEqual(got["P128t"][1][1], 4128)
        self.assertEqual(set(got), {"R1", *Q.READ_HERE})


class Reads(unittest.TestCase):
    def make(self, tmp, shift):
        rng = np.random.default_rng(1)
        names = np.array(["A", "B", "C", Z.LESION])
        r2 = np.array([[.1, .5, .9, .2], [.3, .4, .9, .6], [.2, .9, .9, .4]]) + shift
        boot = r2[:, None] + .001 * rng.standard_normal((3, 50, 4))
        f = Path(tmp) / f"r{shift}.npz"
        np.savez(f, names=names, r2=r2, boot=boot)
        return f

    def test_middle_run_then_average(self):
        """Each measure's R2 is the middle of the three runs, then the readable measures are averaged (stage 314's average)."""
        with tempfile.TemporaryDirectory() as tmp:
            got = Q.reading(self.make(tmp, 0.0), {"A": True, "B": True, "C": False, Z.LESION: True})
        self.assertAlmostEqual(got["mean"][0], (.2 + .5 + .4) / 3)
        self.assertAlmostEqual(got["lesion"][0], .4)
        self.assertEqual(got["mean"][1].shape, (50,))
        np.testing.assert_allclose(got["mean"][2], [.8 / 3, 1.3 / 3, 1.5 / 3])
        self.assertAlmostEqual(float(got["mean"][1].mean()), got["mean"][0], places=2)

    def test_signs(self):
        """A contrastive lead of .02 at 512 units and .05 at 64: ahead, and growing by .03; each loss is read its own way."""
        with tempfile.TemporaryDirectory() as tmp:
            read = {x: Q.reading(self.make(tmp, x), dict.fromkeys(["A", "B", "C", Z.LESION], True)) for x in (0.0, .02, .05, -.5)}
        got = {(k, h): read[-.5] for kinds in Q.PAIR.values() for k in kinds for h in Z.HOW}  # a wrong way of reading would show
        for w, kinds in Q.PAIR.items():
            got[kinds[0], "average"] = read[.05 if w == 64 else .02]
            got[kinds[1], "both"] = got[kinds[2], "both"] = read[0.0]
        out = Q.leads(got)
        for m in Q.MARGIN:
            for tag in ("own", "twin"):
                self.assertAlmostEqual(out[f"lead_512_{m}_{tag}"]["point"], .02)
                self.assertAlmostEqual(out[f"lead_64_{m}_{tag}"]["point"], .05)
                self.assertAlmostEqual(out[f"grows_{m}_{tag}"]["point"], .03)
                self.assertGreater(out[f"grows_{m}_{tag}"]["interval"][0], .02)
        self.assertAlmostEqual(out["same_way_64_mean_average"]["point"], .55)


if __name__ == "__main__":
    unittest.main()
