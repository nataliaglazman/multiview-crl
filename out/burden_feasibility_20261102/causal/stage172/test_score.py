"""Tests for stage 172's score.py: the verdicts of R172, L172, G172 and D172 at their thresholds (HANDOFF section 6,
written 10 Dec 05:51), the share of u, the training record's reads, and summarize() on a made-up report."""

import json
import tempfile
import unittest
from pathlib import Path

import score as S

COUNTS = {"lr": 15, "sulcal": 15, "brain": 13, "temporal": 7, "thickness": 4, "burden": 2, "ventricle": 1}


def made_entries():
    """57 keys with stage 166's counts per factor; g09|ventricle, g09|burden and g10|burden among them."""
    ents = ["g09|ventricle", "g09|burden", "g10|burden"]
    i = 0
    for f, n in COUNTS.items():
        for _ in range(n - sum(k.endswith("|" + f) for k in ents)):
            ents.append(f"p{i:02d}|{f}")
            i += 1
    return ents


def made_up(b_held, d_held, b_sulcal, b_lr):
    """Each run holds every entry except: in B80, sulcal and lr entries beyond the given counts, then other non-must
    entries until held_n is reached; D80 the same with full sulcal and lr. g09|burden is held in D80 only."""
    ents = made_entries()
    reads = {k: {"T1": 0.5, "FLAIR": 0.5} for k in ents}
    comp = {"unmoved": reads, "moved": {k: {"T1": 0.2, "FLAIR": 0.2} for k in ents}, "matched": reads}
    arms = {}
    for arm, helds in (("b80", b_held), ("d80", d_held)):
        runs = {}
        for j, (s, n) in enumerate(zip((166, 167, 168, 169, 170), helds)):
            held = {k: True for k in ents}
            held["g09|burden"] = arm == "d80"
            if arm == "b80":
                for f, keep in (("sulcal", b_sulcal[j]), ("lr", b_lr[j])):
                    for k in [k for k in ents if k.endswith("|" + f)][keep:]:
                        held[k] = False
            for k in [k for k in ents if k.split("|")[1] not in ("burden", "ventricle", "sulcal", "lr")]:
                if sum(held.values()) > n:
                    held[k] = False
            runs[str(s)] = {
                "reads": {"trained": reads}, "held": held, "held_n": int(sum(held.values())),
                "passes": S.S6.run_passes(held), "relaxed_passes": S.S7.relaxed_passes(held),
                "held_40000": held, "held_40000_n": int(sum(held.values())), "passes_40000": False,
                "floor_held_n": 0, "drop": 0.1,
                "width": {v: {f"g{i:02d}": 4.0 for i in range(16)} for v in ("T1", "FLAIR")},
                "width_40000": {v: {f"g{i:02d}": 4.0 for i in range(16)} for v in ("T1", "FLAIR")},
            }
        arms[arm] = runs
    return {"entries": ents, "arms": arms, "components": comp}


class Verdicts(unittest.TestCase):
    def test_r172(self):
        race = "the trade was a race: B holds both"
        self.assertEqual(S.verdict_r172([(15, 15), (12, 13), (13, 14), (12, 15), (0, 15)]), race)
        self.assertEqual(S.verdict_r172([(12, 13)] * 4 + [(15, 12)]), race)  # at both thresholds
        self.assertEqual(S.verdict_r172([(12, 12)] * 5), "unresolved")  # lr one short everywhere
        self.assertEqual(S.verdict_r172([(11, 15)] * 5), "unresolved")  # sulcal one short everywhere
        self.assertEqual(S.verdict_r172([(15, 15)] * 3 + [(0, 15)] * 2), "unresolved")
        self.assertEqual(S.verdict_r172([(5, 15)] * 4 + [(15, 15)]), "sulcal stalls in B")
        self.assertEqual(S.verdict_r172([(6, 15)] * 4 + [(0, 15)]), "unresolved")
        self.assertTrue(S.verdict_r172([(15, 15)] * 4).startswith("not read"))

    def test_l172(self):
        self.assertTrue(S.verdict_runs(4, 5).startswith("yes"))
        self.assertEqual(S.verdict_runs(3, 5), "unresolved")
        self.assertEqual(S.verdict_runs(2, 5), "no")

    def test_g172(self):
        self.assertEqual(S.verdict_g172(5, 5), "the dense readout gives g09 its burden")
        self.assertEqual(S.verdict_g172(4, 5), "the dense readout gives g09 its burden")
        self.assertEqual(S.verdict_g172(3, 5), "unresolved")
        self.assertEqual(S.verdict_g172(2, 5), "unresolved")
        self.assertEqual(S.verdict_g172(1, 5), "it does not")
        self.assertEqual(S.verdict_g172(0, 5), "it does not")
        self.assertTrue(S.verdict_g172(4, 4).startswith("not read"))

    def test_d172(self):
        self.assertEqual(S.verdict_d172([6, 7, 5, 9, -1]), "the dense readout adds")
        self.assertEqual(S.verdict_d172([5, 5, 5, 5, -10]), "the dense readout adds")
        self.assertEqual(S.verdict_d172([6, 7, 8, -1, -2]), "unresolved")
        self.assertEqual(S.verdict_d172([-6, -7, -5, -9, 1]), "the dense readout costs")
        self.assertEqual(S.verdict_d172([2, -2, 0, 1, 5]), "no difference")
        self.assertEqual(S.verdict_d172([3, 4, 3, -1, 0]), "unresolved")
        self.assertTrue(S.verdict_d172([6, 7, 5, 9]).startswith("not read"))


class Shares(unittest.TestCase):
    def test_share_is_the_lower_view_ratio(self):
        step_a = {"regions": {"g01": {"T1": {"unique": {"lr": 0.8}}, "FLAIR": {"unique": {"lr": 0.5}}}}}
        reads = {"g01|lr": {"T1": 0.6, "FLAIR": 0.45}}
        self.assertAlmostEqual(S.share(reads, step_a, "g01|lr"), 0.75)  # T1 .6/.8 = .75 below FLAIR .45/.5 = .9

    def test_record_reads(self):
        ents = ["g00|lr", "g01|lr", "g02|lr", "g00|sulcal"]
        hist = []
        for step, base in ((20000, 0.2), (40000, 0.4)):
            t1 = {c: {f: base + 0.1 * i for f in S.FACTORS} for i, c in enumerate(("g00", "g01", "g02"))}
            flair = {c: {f: v - 0.05 for f, v in t1[c].items()} for c in t1}
            hist.append({"step": step, "loss": {}, "test": {"t1": t1, "flair": flair, "cross_view_r": {}}})
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "report.json").write_text(json.dumps({"history": hist}))
            rec = S.record_reads(tmp, ents)
        self.assertAlmostEqual(rec["lr"]["20000"], 0.25)  # median of .15, .25, .35 (FLAIR, the lower view)
        self.assertAlmostEqual(rec["lr"]["40000"], 0.45)
        self.assertAlmostEqual(rec["sulcal"]["40000"], 0.35)  # g00 only
        self.assertEqual(rec["brain"], {})  # no brain entry, no parcel to read
        self.assertNotIn("60000", rec["lr"])


class Summary(unittest.TestCase):
    def test_summary(self):
        self.assertEqual(len(made_entries()), 57)
        rep = made_up([45, 45, 45, 45, 45], [52, 52, 52, 52, 40], [12, 13, 15, 12, 3], [15, 15, 13, 14, 15])
        sm = S.summarize(rep)
        self.assertEqual(sm["r172"]["counts"], [(12, 15), (13, 15), (15, 13), (12, 14), (3, 15)])
        self.assertEqual(sm["r172"]["verdict"], "the trade was a race: B holds both")
        self.assertEqual(sm["g172"]["held"], [True] * 5)
        self.assertEqual(sm["g172"]["verdict"], "the dense readout gives g09 its burden")
        self.assertEqual(sm["b80"]["passed"], 0)  # g09|burden is never held in B80
        self.assertEqual(sm["d80"]["passed"], 4)
        self.assertTrue(sm["d80"]["verdict"].startswith("yes"))
        b = [r["held_n"] for r in rep["arms"]["b80"].values()]
        d = [r["held_n"] for r in rep["arms"]["d80"].values()]
        self.assertEqual(sm["d172"]["diffs"], [y - x for x, y in zip(b, d)])
        self.assertEqual(sm["b80"]["factors"]["sulcal"], [12, 13, 15, 12, 3])
        self.assertAlmostEqual(sm["component_drop"], 0.3)


if __name__ == "__main__":
    unittest.main()
