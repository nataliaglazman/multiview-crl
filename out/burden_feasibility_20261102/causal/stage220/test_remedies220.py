"""Tests for stage 220's remedies220.py (stage 205's remedies.py with arms C, CV, W, R, X, comparisons against CV and
rule V), on stand-in codes (no ADNI data) and stages 184, 187 and 188's recorded aggregates. Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage220:\
out/burden_feasibility_20261102/causal/stage187:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage220/test_remedies220.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import remedies220 as R  # noqa: E402

CAUSAL = HERE.parent
SIM188, SIM184 = CAUSAL / "stage188" / "sim.json", CAUSAL / "stage184" / "sim.json"
SCORE188, SCORE187 = CAUSAL / "stage188" / "score.json", CAUSAL / "stage187" / "score.json"


def s(p, lo, hi):
    return {"point": p, "lo": lo, "hi": hi}


class Verdicts(unittest.TestCase):
    def test_v(self):
        self.assertEqual(R.verdict_v(-0.10), "matches less")
        self.assertEqual(R.verdict_v(0.01), "level")
        self.assertEqual(R.verdict_v(0.04), "matches more")
        self.assertEqual(R.verdict_v(-0.03), "matches less")

    def test_reading_x(self):
        r = R.reading
        self.assertEqual(r("agree more", "level", "level", "level", "X"), "the clean version")
        self.assertEqual(r("agree more", "level", "gains anatomy", "matches more", "X"), "the clean version")
        self.assertEqual(r("agree more", "level", "level", "matches less", "X"), "scan-specific, like R")
        self.assertEqual(r("agree more", "unresolved", "level", "matches less", "X"), "scan-specific, like R")
        self.assertEqual(r("no difference beyond seed noise", "level", "level", "level", "X"),
                         "the anchor alone does not steady the code")
        self.assertEqual(r("agree less", "level", "level", "matches more", "X"),
                         "the anchor alone does not steady the code")
        self.assertEqual(r("agree more", "costs anatomy", "level", "level", "X"), "costs anatomy")
        self.assertEqual(r("agree more", "level", "costs anatomy", "matches less", "X"), "costs anatomy")
        self.assertTrue(r("unresolved", "level", "level", "level", "X").startswith("described"))
        self.assertTrue(r("no difference beyond seed noise", "level", "level", "matches less", "X")
                        .startswith("described"))

    def test_reading_r(self):
        r = R.reading
        self.assertEqual(r("agree more", "level", "level", "matches less", "R"), "R's reading holds on the same GPUs")
        self.assertEqual(r("no difference beyond seed noise", "level", "level", "matches less", "R"),
                         "R's gain was the GPU")
        self.assertTrue(r("agree more", "costs anatomy", "level", "level", "R").startswith("described"))


class Plan(unittest.TestCase):
    def test_pairs_stay_within_arms(self):
        labels = [f"{x}_s{s}" for x in (*R.ARMS, "AE") for s in R.SEEDS]
        plan = R.plan_of(labels)
        self.assertEqual(plan["X_s42"], ["X_s1", "X_s2"])
        self.assertEqual(plan["CV_s1"], ["CV_s42", "CV_s2"])
        self.assertEqual(len(plan["AE_s2"]), 15)  # five arms of three
        self.assertEqual(sum(len(t) for k, t in plan.items() if not k.startswith("AE")), 30)

    def test_paths(self):
        p = R.paths("/x/adni")
        self.assertEqual(str(p["X_s1"]), "/x/adni/stage220/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_xrecon_s1.npz")
        self.assertEqual(str(p["CV_s2"]), "/x/adni/stage220/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s2.npz")
        self.assertEqual(str(p["R_s42"]), "/x/adni/stage206/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_recon_s42.npz")
        self.assertEqual(str(p["W_s42"]), "/x/adni/stage205/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_wd01_s42.npz")
        self.assertEqual(str(p["C_s2"]), "/x/adni/stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s2.npz")
        self.assertEqual(str(p["AE_s1"]), "/x/adni/stage175/ae96_u64_s1/trained.npz")


def stand_in_codes(rng, arms=("C", "CV", "R", "X"), n_tr=60, n_new=30, units=4):
    """A shared content z plus, per seed, a mixing and a small memorised part on training subjects only."""
    z = rng.normal(size=(n_tr + n_new, units))
    codes = {}
    for x in arms:
        mem = {"C": 1.0, "CV": 1.0, "R": 0.4, "X": 0.5}[x]
        for seed in R.SEEDS:
            mix = np.linalg.qr(rng.normal(size=(units, units)))[0]
            tag = np.zeros((n_tr + n_new, units))
            tag[:n_tr, 0] = mem * rng.normal(size=n_tr)
            views = np.stack([(z + tag) @ mix + 0.2 * rng.normal(size=z.shape) for _ in range(2)])
            codes[f"{x}_s{seed}"] = (views[:, :n_tr], views[:, n_tr:])
    return codes


class Scoring(unittest.TestCase):
    def test_memorised_and_agreement_run_per_comparison(self):
        rng = np.random.default_rng(220)
        codes = stand_in_codes(rng)
        mem = R.memorised(codes, 60)
        self.assertEqual(set(mem), {"C", "CV", "R", "X"})  # W absent here
        cells, described, _ = R.agreement(codes)
        self.assertEqual(set(cells), {"X-CV", "R-CV", "CV-C"})  # W-CV needs W
        self.assertTrue({"point", "lo", "hi"} <= set(cells["X-CV"]["D"]))
        self.assertEqual(cells["X-CV"]["pairs"], {"C": 6, "A": 6})
        self.assertIsNone(described["AE_to_C"])  # no autoencoders among the stand-ins

    def test_arm_stats_differences_are_paired(self):
        import width as W

        rng = np.random.default_rng(4)
        m, boot = 10, 40
        r2, bs, r2h, bh = {}, {}, {}, {}
        for x in ["image"] + [f"{a}_s{s}" for a in R.ARMS for s in R.SEEDS]:
            shift = {"X": 0.02, "R": -0.04, "CV": 0.01}.get(x.split("_s")[0], 0.0) if x != "image" else 0.0
            for v in ("T1", "FLAIR"):
                p = rng.uniform(0.1, 0.4, m) + shift
                r2.setdefault(x, {})[v] = {"kernel": p}
                r2h.setdefault(x, {})[v] = {"kernel": p - 0.01}
                bs[(x, v)] = p + rng.normal(0, 0.005, (boot, m))
                bh[(x, v)] = p - 0.01 + rng.normal(0, 0.005, (boot, m))
        st = R.arm_stats(r2, bs, r2h, bh, np.ones(m, bool))
        p, _ = W.per_measure(r2, bs, [f"CV_s{s}" for s in R.SEEDS])
        self.assertAlmostEqual(st["M"]["CV"]["all"]["point"], p.mean(), places=12)
        dm = st["M"]["X"]["all"]["point"] - st["M"]["CV"]["all"]["point"]
        self.assertAlmostEqual(st["delta"]["X-CV"]["all"]["point"], dm, places=12)
        self.assertEqual(set(st["delta"]), {"X-CV", "R-CV", "CV-C", "W-CV"})


def fake_score(ref188, s187, x_match=0.80, x_d=s(0.05, 0.03, 0.07), r_d=s(0.05, 0.045, 0.056), x_own=s(0.0, -0.01, 0.01)):
    def rows(drops, match):
        return {str(sd): {"own": {"drop": d, "train": d + 0.12, "new": 0.12}, "shared": {"train": 0.8, "new": 0.7},
                          "whole": {"train": 0.95, "new": match}, "memorised_share": 0.7, "cross_seed": [0.7, 0.7]}
                for sd, d in zip(R.SEEDS, drops)}

    c_drops = [ref188[str(sd)]["own"]["drop"] for sd in R.SEEDS]
    arm_sum = {"kernel": {"a": {"median": 0.72, "min": 0.70, "max": 0.75}}}
    cell = lambda d: {"pairs": {"C": 6, "A": 6}, "C": arm_sum, "A": arm_sum, "D": d}  # noqa: E731
    summ = {"median": 0.74, "min": 0.7, "max": 0.78, "n": 9}
    m = lambda x: {"seeds": 3, "all": s(x, x - 0.02, x + 0.02), "heldout": s(x, x - 0.03, x + 0.03)}  # noqa: E731
    level = s(0.002, -0.006, 0.009)
    an = {}
    for part in ("whole", "own"):
        c = s187[part]["M"]["c20"]["point"]
        an[part] = {"readable": 192 if part == "whole" else 37,
                    "M": {x: m(c) for x in R.ARMS},
                    "delta": {k: {"all": (x_own if (part == "own" and k == "X-CV") else level), "heldout": level}
                              for k in ("X-CV", "R-CV", "CV-C", "W-CV")}}
    return {"subjects": {"train": 1121, "new": 431}, "missing": [], "loaded": [],
            "memorisation": {"C": rows(c_drops, 0.815), "CV": rows(c_drops, 0.812), "W": rows(c_drops, 0.81),
                             "R": rows((0.19, 0.17, 0.16), 0.715), "X": rows((0.25, 0.26, 0.24), x_match)},
            "agreement": {"cells": {"X-CV": cell(x_d), "R-CV": cell(r_d), "CV-C": cell(s(0.005, -0.004, 0.013)),
                                    "W-CV": cell(s(0.02, 0.015, 0.025))},
                          "described": {f"AE_to_{x}{suffix}": summ for x in R.ARMS for suffix in ("", "_linear")}},
            "anatomy": an}


class Rules(unittest.TestCase):
    def setUp(self):
        self.ref188 = json.loads(SCORE188.read_text())["groups"]["contrastive_2mm"]["seeds"]
        self.s187 = json.loads(SCORE187.read_text())

    def run_rules(self, sc, finals=None):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "score.json"
            p.write_text(json.dumps(sc))
            f = None
            if finals:
                f = Path(d) / "finals.txt"
                f.write_text(finals)
            v = R.rules(p, SIM188, SIM184, SCORE188, SCORE187, f, Path(d) / "rules.txt")
            return v, (Path(d) / "rules.txt").read_text()

    def test_clean_version(self):
        v, text = self.run_rules(fake_score(self.ref188, self.s187))
        self.assertTrue(v["gate_G"] and v["gate_A"])
        self.assertEqual(v["X"]["reading"], "the clean version")
        self.assertEqual(v["X"]["V"], "level")
        self.assertEqual(v["R"]["reading"], "R's reading holds on the same GPUs")
        self.assertEqual(v["R"]["V"], "matches less")
        self.assertIn("X AGAINST CV", text)
        self.assertIn("CV against C", text)
        self.assertIn("W against CV", text)

    def test_scan_specific_and_cost(self):
        v, _ = self.run_rules(fake_score(self.ref188, self.s187, x_match=0.70))
        self.assertEqual(v["X"]["reading"], "scan-specific, like R")
        v, _ = self.run_rules(fake_score(self.ref188, self.s187, x_own=s(-0.04, -0.05, -0.03)))
        self.assertEqual(v["X"]["F"], "costs anatomy")
        self.assertEqual(v["X"]["reading"], "costs anatomy")
        v, _ = self.run_rules(fake_score(self.ref188, self.s187, x_d=s(0.01, -0.01, 0.02)))
        self.assertEqual(v["X"]["reading"], "the anchor alone does not steady the code")

    def test_finals_with_recon(self):
        finals = ("adni_n4_96_codebatch_predict1_c20_20k_j3_xrecon_s42: step 20000 global 0.064 recon 0.411 predict 0.467 "
                  "2.06s/step\n"
                  "adni_n4_96_codebatch_predict1_c20_20k_j3_xrecon_s42: step 20000 val top-1 0.815 (train 0.976) "
                  "top-1@32 0.957 | GAP top-1 0.809 | held-out loss 0.665 | rank T1 11.6\n")
        _, text = self.run_rules(fake_score(self.ref188, self.s187), finals)
        self.assertIn("adni_n4_96_codebatch_predict1_c20_20k_j3_xrecon_s42: 0.815 / 0.976, 0.665, 0.064; recon 0.411\n",
                      text)

    def test_gates_fail(self):
        sc = fake_score(self.ref188, self.s187)
        sc["memorisation"]["C"]["1"]["own"]["drop"] += 0.01
        v, _ = self.run_rules(sc)
        self.assertFalse(v["gate_G"])
        self.assertEqual(v["X"]["reading"], "not read (a gate fails)")
        sc = fake_score(self.ref188, self.s187)
        del sc["memorisation"]["X"]["1"], sc["memorisation"]["X"]["2"]
        v, _ = self.run_rules(sc)
        self.assertFalse(v["gate_T"]["X"])
        self.assertEqual(v["X"]["reading"], "not read (a gate fails)")
        self.assertEqual(v["R"]["reading"], "R's reading holds on the same GPUs")


if __name__ == "__main__":
    unittest.main()
