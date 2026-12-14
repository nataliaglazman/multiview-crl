"""Tests for stage 167's score.py: the verdicts of L167/P167, D167 and W167 at their thresholds (HANDOFF section 6,
written 9 Dec about 10:40), the relaxed pass without g09|burden, and summarize() on a made-up report."""

import unittest

import numpy as np

import score as S


class Verdicts(unittest.TestCase):
    def test_runs(self):
        self.assertTrue(S.verdict_runs(5, 5).startswith("yes"))
        self.assertTrue(S.verdict_runs(4, 5).startswith("yes"))
        self.assertEqual(S.verdict_runs(3, 5), "unresolved")
        self.assertEqual(S.verdict_runs(2, 5), "no")
        self.assertEqual(S.verdict_runs(0, 5), "no")
        self.assertTrue(S.verdict_runs(4, 4).startswith("not read"))

    def test_d167(self):
        self.assertEqual(S.verdict_d167([6, 7, 5, 9, -1]), "parcel batches add")
        self.assertEqual(S.verdict_d167([5, 5, 5, 5, -10]), "parcel batches add")  # at both thresholds
        self.assertEqual(S.verdict_d167([6, 7, 8, -1, -2]), "unresolved")  # median 6, but only 3 seeds above
        self.assertEqual(S.verdict_d167([3, 4, 4, 5, 6]), "unresolved")  # every seed above, median 4
        self.assertEqual(S.verdict_d167([-6, -7, -5, -9, 1]), "parcel batches cost")
        self.assertEqual(S.verdict_d167([2, -2, 0, 1, 5]), "no difference")
        self.assertEqual(S.verdict_d167([3, 4, 3, -1, 0]), "unresolved")
        self.assertTrue(S.verdict_d167([6, 7, 5, 9]).startswith("not read"))

    def test_w167(self):
        self.assertEqual(S.verdict_w167(3.5, 4.5), "parcel batches widen the blocks")
        self.assertEqual(S.verdict_w167(3.5, 3.9), "they do not widen the blocks")
        self.assertEqual(S.verdict_w167(3.5, 3.1), "they do not widen the blocks")
        self.assertEqual(S.verdict_w167(3.5, 4.2), "unresolved")
        self.assertEqual(S.verdict_w167(3.5, 2.9), "unresolved")


def made_up(held_a, held_b, width_a=3.5, width_b=4.6):
    """A report with 57 entries: each arm's runs hold the given numbers of entries (the musts held unless too few)."""
    ents = [f"g{i // 4:02d}|{f}" for i, f in zip(range(57), ["brain", "lr", "sulcal", "thickness"] * 15)]
    ents[0], ents[1], ents[2] = "g09|ventricle", "g09|burden", "g10|burden"
    reads = {k: {"T1": 0.5, "FLAIR": 0.5} for k in ents}
    comp = {"unmoved": reads, "moved": {k: {"T1": 0.2, "FLAIR": 0.2} for k in ents}, "matched": reads}
    arms = {}
    for arm, helds, w in (("a", held_a, width_a), ("b", held_b, width_b)):
        runs = {}
        for s, n in zip((166, 167, 168, 169, 170), helds):
            held = {k: i < n for i, k in enumerate(ents)}
            runs[str(s)] = {
                "reads": {"trained": reads}, "held": held, "held_n": n, "passes": S.S6.run_passes(held),
                "relaxed_passes": S.relaxed_passes(held), "held_20000_n": n, "passes_20000": False,
                "floor_held_n": 0, "drop": 0.1,
                "width": {v: {f"g{i:02d}": w for i in range(16)} for v in ("T1", "FLAIR")},
                "width_20000": {v: {f"g{i:02d}": w for i in range(16)} for v in ("T1", "FLAIR")},
            }
        arms[arm] = runs
    return {"entries": ents, "arms": arms, "components": comp}


class Summary(unittest.TestCase):
    def test_summary(self):
        sm = S.summarize(made_up([20, 21, 25, 30, 18], [53, 54, 40, 55, 52]))
        self.assertEqual(sm["a"]["verdict"], "no")
        self.assertTrue(sm["b"]["verdict"].startswith("yes"))
        self.assertEqual(sm["b"]["passed"], 4)
        self.assertEqual(sm["d167"]["diffs"], [33, 33, 15, 25, 34])
        self.assertEqual(sm["d167"]["verdict"], "parcel batches add")
        self.assertEqual(sm["w167"]["verdict"], "parcel batches widen the blocks")
        self.assertAlmostEqual(sm["component_drop"], 0.3)

    def test_relaxed(self):
        ents = made_up([0] * 5, [0] * 5)["entries"]
        held = {k: True for k in ents}
        held["g09|burden"] = False
        self.assertFalse(S.S6.run_passes(held))
        self.assertTrue(S.relaxed_passes(held))
        held["g09|ventricle"] = False
        self.assertFalse(S.relaxed_passes(held))


if __name__ == "__main__":
    unittest.main()
