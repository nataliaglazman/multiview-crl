"""Stage 171's scorer (score.py): rules U171 and D171 at their thresholds, the per-parcel counts, the training record's
series, the losses at a step and summarize() on a made-up report."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402


class Verdicts(unittest.TestCase):
    def test_u171(self):
        self.assertEqual(S.verdict_u171(5, 5), "untied backbones give each parcel's content as a block")
        self.assertEqual(S.verdict_u171(4, 5), "untied backbones give each parcel's content as a block")
        self.assertEqual(S.verdict_u171(3, 5), "unresolved")
        self.assertEqual(S.verdict_u171(2, 5), "they do not")
        self.assertEqual(S.verdict_u171(0, 5), "they do not")
        self.assertTrue(S.verdict_u171(4, 4).startswith("not read"))

    def test_d171(self):
        self.assertEqual(S.verdict_d171([5, 6, 7, 8, -1]), "untying adds")
        self.assertEqual(S.verdict_d171([5, 5, 5, 5, 5]), "untying adds")
        self.assertEqual(S.verdict_d171([4, 6, 7, 8, 9]), "untying adds")
        self.assertEqual(S.verdict_d171([4, 4, 4, 4, 3]), "unresolved")  # all above, median under +5
        self.assertEqual(S.verdict_d171([-5, -6, -7, -8, 1]), "untying costs")
        self.assertEqual(S.verdict_d171([2, -2, 0, 1, -1]), "no difference")
        self.assertEqual(S.verdict_d171([3, 3, 4, 3, -9]), "unresolved")
        self.assertTrue(S.verdict_d171([1, 2]).startswith("not read"))


class Helpers(unittest.TestCase):
    def test_per_parcel(self):
        held = {"g00|lr": True, "g00|sulcal": False, "g09|burden": False, "g09|ventricle": True}
        self.assertEqual(S.per_parcel(held), {"g00": [1, 2], "g09": [1, 2]})

    def test_record_series_and_losses(self):
        ents = ["g00|lr", "g01|lr", "g00|sulcal", "g09|burden"]

        def rec(step, x):
            parcels = ("g00", "g01", "g09")
            test = {v: {c: {"lr": x, "sulcal": x / 2, "burden": x / 4} for c in parcels} for v in ("t1", "flair")}
            test["flair"]["g01"]["lr"] = x - 0.1  # the lower view counts
            test["cross_view_r"] = {c: 0.5 for c in parcels}
            return {"step": step, "loss": {"g00": 3.0, "g09": 4.0, "mean": 3.5}, "test": test}

        with tempfile.TemporaryDirectory() as d:
            hist = [rec(0, 0.0), rec(2000, 0.4), rec(40000, 0.8), rec(42000, 0.9)]
            (Path(d) / "report.json").write_text(json.dumps({"history": hist}))
            out = S.record_series(d, ents)
            self.assertEqual(sorted(out["lr"]), ["0", "2000", "40000"])  # nothing after 40,000
            self.assertAlmostEqual(out["lr"]["40000"], (0.8 + 0.7) / 2)  # median of g00 .8 and g01 .7 (lower view)
            self.assertAlmostEqual(out["sulcal"]["2000"], 0.2)
            self.assertAlmostEqual(out["g09_burden"]["40000"], 0.2)
            la = S.losses_at(d, 40000)
            self.assertEqual(la["loss"]["g09"], 4.0)
            self.assertIsNone(S.losses_at(d, 1234))


class Summarize(unittest.TestCase):
    def test_made_up_report(self):
        step_a = json.loads(S.S6.STEP_A.read_text())
        keys = [S.S6.key(c, f) for c, f in S.S6.entries(step_a)]
        musts = [k for k in keys if k.split("|")[1] in S.S6.MUST]

        def run(n_held, keep_musts=True, drop=0.01):
            held = {k: False for k in keys}
            order = musts + [k for k in keys if k not in musts] if keep_musts else [k for k in keys if k not in musts]
            for k in order[:n_held]:
                held[k] = True
            reads = {k: {v: 0.5 for v in S.S6.VIEWS} for k in keys}
            return {"held": held, "held_n": sum(held.values()), "passes": S.S6.run_passes(held),
                    "relaxed_passes": False, "held_20000": held, "held_20000_n": sum(held.values()),
                    "floor_held_n": 1, "drop": drop, "width": {v: {c: 4.0 for c in ("g00",)} for v in S.S6.VIEWS},
                    "width_20000": {v: {c: 4.0 for c in ("g00",)} for v in S.S6.VIEWS},
                    "reads": {"trained": reads}}

        seeds = ["166", "167", "168", "169", "170"]
        u = {s: run(n) for s, n in zip(seeds, (53, 54, 52, 40, 55))}
        ref = {s: run(n) for s, n in zip(seeds, (40, 41, 45, 46, 44))}
        comp = {cond: {k: {v: 0.4 for v in S.S6.VIEWS} for k in keys} for cond in ("unmoved", "moved", "matched")}
        report = {"entries": keys, "arms": {"untied": u, "ref": ref}, "components": comp}
        sm = S.summarize(report)
        self.assertEqual(sm["u171"]["passed"], 4)
        self.assertEqual(sm["u171"]["verdict"], "untied backbones give each parcel's content as a block")
        self.assertEqual(sm["d171"]["diffs"], [13, 13, 7, -6, 11])
        self.assertEqual(sm["d171"]["verdict"], "untying adds")
        self.assertEqual(sm["factors"]["untied"]["burden"], [2, 2, 2, 2, 2])


if __name__ == "__main__":
    unittest.main()
