"""Tests for stage 202's remedies.py (stage 201's with arms C, T, Y, rule F and this stage's reading), on stand-in codes (no ADNI data) and stages 184, 187 and 188's recorded aggregates.
Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage202:\
out/burden_feasibility_20261102/causal/stage187:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage202/test_remedies.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import remedies as R  # noqa: E402

CAUSAL = HERE.parent
SIM188, SIM184 = CAUSAL / "stage188" / "sim.json", CAUSAL / "stage184" / "sim.json"
SCORE188, SCORE187 = CAUSAL / "stage188" / "score.json", CAUSAL / "stage187" / "score.json"


def s(p, lo, hi):
    return {"point": p, "lo": lo, "hi": hi}


class Verdicts(unittest.TestCase):
    def test_b(self):
        self.assertEqual(R.verdict_b([0.49, 0.44, 0.46], [0.30, 0.35, 0.33])[0], "less memorisation")
        self.assertEqual(R.verdict_b([0.49, 0.44, 0.46], [0.40, 0.42, 0.45])[0], "no difference")
        self.assertEqual(R.verdict_b([0.30, 0.31, 0.32], [0.45, 0.40, 0.42])[0], "more memorisation")
        self.assertAlmostEqual(R.verdict_b([0.49, 0.44, 0.46], [0.30, 0.35, 0.33])[1], 0.46 - 0.33)

    def test_s(self):
        self.assertEqual(R.verdict_s(s(0.05, 0.02, 0.08), 0.03), "agree more")
        self.assertEqual(R.verdict_s(s(-0.05, -0.08, -0.02), 0.03), "agree less")
        self.assertEqual(R.verdict_s(s(0.01, -0.01, 0.03), 0.03), "no difference beyond seed noise")
        self.assertEqual(R.verdict_s(s(0.04, -0.01, 0.09), 0.03), "unresolved")

    def test_a(self):
        self.assertEqual(R.verdict_a(s(-0.04, -0.06, -0.02)), "costs anatomy")
        self.assertEqual(R.verdict_a(s(0.04, 0.02, 0.06)), "gains anatomy")
        self.assertEqual(R.verdict_a(s(0.005, -0.01, 0.02)), "level")
        self.assertEqual(R.verdict_a(s(-0.02, -0.035, -0.005)), "unresolved")

    def test_reading(self):
        self.assertEqual(R.reading("agree more", "level", "level"), "agreement without the detail loss")
        self.assertEqual(R.reading("agree more", "gains anatomy", "level"), "agreement without the detail loss")
        self.assertEqual(R.reading("agree more", "level", "costs anatomy"), "agreement at a cost to anatomy")
        self.assertEqual(R.reading("agree more", "costs anatomy", "costs anatomy"), "agreement at a cost to anatomy")
        self.assertEqual(R.reading("no difference beyond seed noise", "level", "costs anatomy"),
                         "costs anatomy, no gain in agreement")
        self.assertEqual(R.reading("unresolved", "costs anatomy", "level"), "costs anatomy, no gain in agreement")
        self.assertEqual(R.reading("agree less", "level", "gains anatomy"), "no gain in agreement")
        self.assertEqual(R.reading("no difference beyond seed noise", "level", "level"), "no gain in agreement")
        self.assertTrue(R.reading("agree more", "level", "unresolved").startswith("described"))
        self.assertTrue(R.reading("unresolved", "level", "level").startswith("described"))


class Plan(unittest.TestCase):
    def test_pairs_stay_within_arms(self):
        labels = [f"{x}_s{s}" for x in (*R.ARMS, "AE") for s in R.SEEDS]
        plan = R.plan_of(labels)
        self.assertEqual(plan["Y_s42"], ["Y_s1", "Y_s2"])
        self.assertEqual(plan["T_s1"], ["T_s42", "T_s2"])
        self.assertEqual(plan["C_s1"], ["C_s42", "C_s2"])
        self.assertEqual(len(plan["AE_s2"]), 9)
        self.assertEqual(sum(len(t) for k, t in plan.items() if not k.startswith("AE")), 18)

    def test_paths(self):
        p = R.paths("/x/adni")
        self.assertEqual(str(p["T_s1"]), "/x/adni/stage196/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_tau03_s1.npz")
        self.assertEqual(str(p["Y_s42"]),
                         "/x/adni/stage202/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_taucycle_s42.npz")
        self.assertEqual(str(p["C_s2"]), "/x/adni/stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s2.npz")


def stand_in_codes(rng, n_tr=60, n_new=30, units=4):
    """A shared content z plus, per seed, a mixing and a small memorised part on training subjects only."""
    z = rng.normal(size=(n_tr + n_new, units))
    codes = {}
    for x, mem in (("C", 1.0), ("T", 0.4), ("Y", 0.7)):
        for seed in R.SEEDS:
            mix = np.linalg.qr(rng.normal(size=(units, units)))[0]
            tag = np.zeros((n_tr + n_new, units))
            tag[:n_tr, 0] = mem * rng.normal(size=n_tr)
            views = np.stack([(z + tag) @ mix + 0.2 * rng.normal(size=z.shape) for _ in range(2)])
            codes[f"{x}_s{seed}"] = (views[:, :n_tr], views[:, n_tr:])
    return codes


class Scoring(unittest.TestCase):
    def test_memorised_and_agreement_run_per_arm(self):
        rng = np.random.default_rng(196)
        codes = stand_in_codes(rng)
        mem = R.memorised(codes, 60)
        self.assertEqual(set(mem), set(R.ARMS))
        self.assertEqual(set(mem["Y"]), {"42", "1", "2"})
        cells, described, pairs = R.agreement(codes)
        self.assertEqual(set(cells), {"T", "Y"})
        self.assertTrue({"point", "lo", "hi"} <= set(cells["Y"]["D"]))
        self.assertEqual(cells["Y"]["pairs"], {"C": 6, "A": 6})
        self.assertIsNone(described["AE_to_C"])  # no autoencoders among the stand-ins

    def test_arm_stats_differences_are_paired(self):
        import width as W

        rng = np.random.default_rng(4)
        m, boot = 10, 40
        r2, bs, r2h, bh = {}, {}, {}, {}
        for x in ["image"] + [f"{a}_s{s}" for a in R.ARMS for s in R.SEEDS]:
            shift = {"Y": 0.02, "T": -0.04}.get(x[0], 0.0) if x != "image" else 0.0
            for v in ("T1", "FLAIR"):
                p = rng.uniform(0.1, 0.4, m) + shift
                r2.setdefault(x, {})[v] = {"kernel": p}
                r2h.setdefault(x, {})[v] = {"kernel": p - 0.01}
                bs[(x, v)] = p + rng.normal(0, 0.005, (boot, m))
                bh[(x, v)] = p - 0.01 + rng.normal(0, 0.005, (boot, m))
        readable = np.ones(m, bool)
        st = R.arm_stats(r2, bs, r2h, bh, readable)
        p, _ = W.per_measure(r2, bs, [f"C_s{s}" for s in R.SEEDS])
        self.assertAlmostEqual(st["M"]["C"]["all"]["point"], p.mean(), places=12)
        dm = st["M"]["Y"]["all"]["point"] - st["M"]["C"]["all"]["point"]
        self.assertAlmostEqual(st["delta"]["Y"]["all"]["point"], dm, places=12)
        self.assertEqual(set(st["delta"]), {"T", "Y"})
        self.assertNotIn("C", st["delta"])


def fake_score(ref188, s187, drops_y=(0.30, 0.32, 0.35), drops_t=(0.40, 0.44, 0.42), own_y=(0.005, -0.008, 0.015)):
    def rows(drops):
        return {str(s): {"own": {"drop": d, "train": d + 0.12, "new": 0.12}, "shared": {"train": 0.8, "new": 0.7},
                         "whole": {"train": 0.9, "new": 0.75}, "memorised_share": 0.7, "cross_seed": [0.7, 0.7]}
                for s, d in zip(R.SEEDS, drops)}

    c_drops = [ref188[str(s)]["own"]["drop"] for s in R.SEEDS]
    arm_sum = {"kernel": {"a": {"median": 0.72, "min": 0.70, "max": 0.75}}}
    cell = lambda d: {"pairs": {"C": 6, "A": 6}, "C": arm_sum, "A": arm_sum, "D": d}  # noqa: E731
    summ = {"median": 0.74, "min": 0.7, "max": 0.78, "n": 9}
    m = lambda x: {"seeds": 3, "all": s(x, x - 0.02, x + 0.02), "heldout": s(x, x - 0.03, x + 0.03)}  # noqa: E731
    an = {}
    for key in ("whole", "own"):
        c = s187[key]["M"]["c20"]["point"]
        dy = s(0.005, -0.005, 0.015) if key == "whole" else s(*own_y)
        an[key] = {"readable": 192 if key == "whole" else 37, "M": {"C": m(c), "Y": m(c + 0.005), "T": m(c - 0.05)},
                   "delta": {"Y": {"all": dy, "heldout": s(0.01, -0.01, 0.03)},
                             "T": {"all": s(-0.05, -0.07, -0.03), "heldout": s(-0.05, -0.08, -0.02)}}}
    return {"subjects": {"train": 1121, "new": 431}, "missing": [], "loaded": [],
            "memorisation": {"C": rows(c_drops), "Y": rows(drops_y), "T": rows(drops_t)},
            "agreement": {"cells": {"Y": cell(s(0.06, 0.03, 0.09)), "T": cell(s(0.07, 0.064, 0.079))},
                          "described": {f"AE_to_{x}{suffix}": summ for x in R.ARMS for suffix in ("", "_linear")}},
            "anatomy": an}


class Rules(unittest.TestCase):
    def setUp(self):
        self.ref188 = json.loads(SCORE188.read_text())["groups"]["contrastive_2mm"]["seeds"]
        self.s187 = json.loads(SCORE187.read_text())

    def run_rules(self, sc):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "score.json"
            p.write_text(json.dumps(sc))
            v = R.rules(p, SIM188, SIM184, SCORE188, SCORE187, None, Path(d) / "rules.txt")
            return v, (Path(d) / "rules.txt").read_text()

    def test_end_to_end(self):
        v, text = self.run_rules(fake_score(self.ref188, self.s187))
        self.assertTrue(v["gate_G"] and v["gate_A"])
        self.assertEqual(v["Y"]["reading"], "agreement without the detail loss")
        self.assertIn("ARM Y", text)
        self.assertIn("RULE F: level", text)
        self.assertIn("T (stage 196's softer InfoNCE (0.3)), described", text)
        self.assertNotIn("ARM T", text)

    def test_rule_f_decides(self):
        v, text = self.run_rules(fake_score(self.ref188, self.s187, own_y=(-0.045, -0.055, -0.035)))
        self.assertEqual(v["Y"]["F"], "costs anatomy")
        self.assertEqual(v["Y"]["A"], "level")
        self.assertEqual(v["Y"]["reading"], "agreement at a cost to anatomy")

    def test_finals(self):
        finals = ("adni_n4_96_codebatch_predict1_c20_20k_j3_s42: step 20000 global 0.017 predict 0.348 1.55s/step\n"
                  "adni_n4_96_codebatch_predict1_c20_20k_j3_s42: step 20000 val top-1 0.645 (train 0.876) top-1@32 0.892 "
                  "| GAP top-1 0.953 | held-out loss 1.104 | rank T1 5.9\n"
                  "adni_n4_96_codebatch_predict1_c20_20k_j3_taucycle_s42: step 20000 global 2.345 predict 0.4 tau 1.000 "
                  "2.01s/step\n"
                  "adni_n4_96_codebatch_predict1_c20_20k_j3_taucycle_s42: step 20000 val top-1 0.700 (train 0.800) "
                  "top-1@32 0.9 | GAP top-1 0.95 | held-out loss 0.900 | rank T1 6.0\n")
        with tempfile.TemporaryDirectory() as d:
            p, f = Path(d) / "score.json", Path(d) / "finals.txt"
            p.write_text(json.dumps(fake_score(self.ref188, self.s187)))
            f.write_text(finals)
            R.rules(p, SIM188, SIM184, SCORE188, SCORE187, f, Path(d) / "rules.txt")
            text = (Path(d) / "rules.txt").read_text()
        self.assertIn("adni_n4_96_codebatch_predict1_c20_20k_j3_s42: 0.645 / 0.876, 1.104, 0.017\n", text)
        self.assertIn("adni_n4_96_codebatch_predict1_c20_20k_j3_taucycle_s42: 0.700 / 0.800, 0.900, 2.345\n", text)

    def test_gates_fail(self):
        sc = fake_score(self.ref188, self.s187)
        sc["memorisation"]["C"]["1"]["own"]["drop"] += 0.01
        v, text = self.run_rules(sc)
        self.assertFalse(v["gate_G"])
        self.assertEqual(v["Y"]["reading"], "not read (a gate fails)")
        sc = fake_score(self.ref188, self.s187)
        sc["anatomy"]["own"]["M"]["C"]["all"]["point"] += 0.003
        self.assertFalse(self.run_rules(sc)[0]["gate_A"])
        sc = fake_score(self.ref188, self.s187)
        del sc["memorisation"]["Y"]["1"], sc["memorisation"]["Y"]["2"]
        v, _ = self.run_rules(sc)
        self.assertEqual(v["gate_T"], {"Y": False})
        self.assertEqual(v["Y"]["reading"], "not read (a gate fails)")


if __name__ == "__main__":
    unittest.main()
