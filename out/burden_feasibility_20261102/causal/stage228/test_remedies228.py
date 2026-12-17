"""Tests for stage 228's remedies228.py (rules in causal/stage228/NOTES.md), on stand-in codes (no ADNI data) and stage
184's recorded null simulation. Stage 222's test_remedies222.py, adapted. Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage228:\
out/burden_feasibility_20261102/causal/stage187:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    ~/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage228/test_remedies228.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import remedies228 as R  # noqa: E402

SIM184 = HERE.parent / "stage184" / "sim.json"
RUN = {x: f"adni_n4_96_codebatch_predict0_c20_20k_{t}_s{{}}" for x, t in R.TAGS.items()}
PIPE_ALL, PIPE_PART, NOT_PIPE = "the pipeline, all of it", "the pipeline, part of it", "not the pipeline"
LOWERS, NOT_PIECE, RAISES = "the piece lowers agreement", "not the piece", "the piece raises agreement"


def s(p, lo, hi):
    return {"point": p, "lo": lo, "hi": hi}


class Verdicts(unittest.TestCase):
    def test_rule_p(self):
        v = R.verdict_p  # (D_P against CV, Δ_P against ae20)
        self.assertEqual(v(s(0.01, -0.01, 0.03), s(-0.15, -0.17, -0.13), 0.03), PIPE_ALL)
        self.assertEqual(v(s(0.08, 0.06, 0.10), s(-0.08, -0.10, -0.06), 0.03), PIPE_PART)
        self.assertEqual(v(s(0.08, -0.01, 0.10), s(-0.08, -0.10, -0.06), 0.03), "described")  # D's interval
        self.assertEqual(v(s(0.15, 0.13, 0.17), s(-0.01, -0.03, 0.01), 0.03), NOT_PIPE)
        self.assertEqual(v(s(0.01, -0.01, 0.03), s(-0.05, -0.07, 0.01), 0.03), "described")  # Δ's interval
        self.assertEqual(v(s(-0.05, -0.07, -0.03), s(-0.2, -0.22, -0.18), 0.03), "described")  # below CV
        self.assertEqual(v(s(0.2, 0.18, 0.22), s(0.04, 0.02, 0.06), 0.03), "described")  # above ae20

    def test_rules_j_and_q(self):
        v = R.verdict_piece
        self.assertEqual(v(s(0.06, 0.04, 0.08), 0.03), LOWERS)
        self.assertEqual(v(s(0.06, -0.01, 0.08), 0.03), "described")
        self.assertEqual(v(s(0.01, -0.01, 0.03), 0.03), NOT_PIECE)
        self.assertEqual(v(s(-0.06, -0.08, -0.04), 0.03), RAISES)
        self.assertEqual(v(s(-0.06, -0.08, 0.01), 0.03), "described")

    def test_reading(self):
        r = R.reading
        self.assertTrue(r(NOT_PIPE, LOWERS, LOWERS).startswith("not the pipeline"))
        self.assertIn("the shifts and rotations carry it", r(PIPE_ALL, LOWERS, NOT_PIECE))
        self.assertIn("the shifts and rotations carry it", r(PIPE_PART, LOWERS, RAISES))
        self.assertIn("the residual channel carries it", r(PIPE_ALL, NOT_PIECE, LOWERS))
        self.assertIn("both the shifts and rotations and the residual channel", r(PIPE_ALL, LOWERS, LOWERS))
        self.assertIn("neither the moves nor the residual channel", r(PIPE_PART, NOT_PIECE, NOT_PIECE))
        self.assertTrue(r(PIPE_ALL, RAISES, NOT_PIECE).startswith("described"))
        self.assertTrue(r(PIPE_ALL, "described", NOT_PIECE).startswith("described"))
        self.assertTrue(r("described", LOWERS, LOWERS).startswith("described"))


class Plan(unittest.TestCase):
    def test_pairs(self):
        labels = [f"{x}_s{seed}" for x in R.SIDES for seed in R.SEEDS]
        plan = R.plan_of(labels)
        self.assertEqual(plan["P_s42"], ["P_s1", "P_s2", "AE_s42", "AE_s1", "AE_s2", "A_s42", "A_s1", "A_s2"])
        self.assertEqual(plan["AE_s1"], ["AE_s42", "AE_s2", "P_s42", "P_s1", "P_s2"])
        self.assertEqual(plan["A_s2"], ["A_s42", "A_s1", "P_s42", "P_s1", "P_s2"])
        self.assertEqual(plan["PJ_s1"], ["PJ_s42", "PJ_s2"])
        self.assertEqual(plan["PQb_s2"], ["PQb_s42", "PQb_s1"])
        within = sum(1 for i, t in plan.items() for j in t if i.split("_s")[0] == j.split("_s")[0])
        self.assertEqual(within, 6 * len(R.SIDES))

    def test_paths(self):
        p = R.paths("/x/adni")
        self.assertEqual(str(p["C_s2"]), "/x/adni/stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s2.npz")
        self.assertEqual(str(p["CV_s1"]), "/x/adni/stage220/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s1.npz")
        self.assertEqual(str(p["P_s42"]), f"/x/adni/stage228/exports/{RUN['P'].format(42)}.npz")
        self.assertEqual(str(p["PJ_s1"]), "/x/adni/stage228/exports/adni_n4_96_codebatch_predict0_c20_20k_j0_aerecon_s1.npz")
        self.assertEqual(str(p["PQ10_s2"]), f"/x/adni/stage228/exports_10k/{RUN['PQ'].format(2)}_step10k.npz")
        self.assertEqual(str(p["PJb_s1"]), f"/x/adni/stage228/exports_best/{RUN['PJ'].format(1)}_best.npz")
        self.assertEqual(str(p["AE_s1"]), "/x/adni/stage157/ae96_u20_s1/trained.npz")
        self.assertEqual(str(p["A_s42"]), "/x/adni/stage222/exports/"
                         "adni_n4_96_codebatch_predict0_c20_20k_j3_recononly_s42.npz")

    def test_side_labels(self):
        import seed_stability as S

        for side in R.SIDES:
            self.assertEqual(S.side_of(f"{side}_s42"), side)


def stand_in_codes(rng, sides, n_tr=60, n_new=30, units=4):
    """A shared content z plus, per seed, a mixing and a seed-specific part of a given size."""
    z = rng.normal(size=(n_tr + n_new, units))
    codes = {}
    for x, own in sides.items():
        for seed in R.SEEDS:
            mix = np.linalg.qr(rng.normal(size=(units, units)))[0]
            tag = np.zeros((n_tr + n_new, units))
            tag[:, 0] = own * rng.normal(size=n_tr + n_new)
            views = np.stack([(z + tag) @ mix + 0.2 * rng.normal(size=z.shape) for _ in range(2)])
            codes[f"{x}_s{seed}"] = (views[:, :n_tr], views[:, n_tr:])
    return codes


class Scoring(unittest.TestCase):
    def test_memorised_and_agreement(self):
        sides = {"C": 1.0, "CV": 1.0, "AE": 0.2, "P": 0.8, "PJ": 0.3, "PQ": 0.8}
        codes = stand_in_codes(np.random.default_rng(228), sides)
        mem = R.memorised(codes, 60)
        self.assertEqual(set(mem), set(sides))
        cells, described, pairs = R.agreement(codes)
        self.assertEqual(set(cells), {"P-CV", "P-AE", "PJ-P", "PQ-P", "P-C", "AE-CV", "CV-C", "PJ-CV", "PQ-CV",
                                      "PJ-AE", "PQ-AE"})
        self.assertEqual(cells["PJ-P"]["pairs"], {"C": 6, "A": 6})
        # the seed-specific part's size orders agreement; the first side is 'C', the second 'A'
        a = {x: R.side_median(cells, x) for x in sides}
        self.assertEqual(a["P"], cells["P-CV"]["C"]["kernel"]["a"]["median"])
        self.assertEqual(a["CV"], cells["P-CV"]["A"]["kernel"]["a"]["median"])
        self.assertGreater(a["PJ"], a["P"])
        self.assertGreater(a["P"], a["CV"])
        self.assertGreater(a["AE"], a["P"])
        self.assertGreater(cells["PJ-P"]["D"]["point"], 0)
        self.assertEqual(described["P_to_AE"]["n"], 9)
        self.assertEqual(described["AE_to_P"]["n"], 9)
        self.assertIsNone(described["P_to_A"])


def arm_of(median):
    return {"kernel": {"a": {"median": median, "min": median - 0.02, "max": median + 0.02}}}


def fake_score(c=0.723885, ae=0.887425, cv=0.733, d_p=s(0.01, -0.01, 0.03), delta_p=s(-0.15, -0.17, -0.13),
               d_j=s(0.06, 0.04, 0.08), d_q=s(0.0, -0.01, 0.01)):
    p = cv + d_p["point"]

    def cell(first, second, d):
        return {"pairs": {"C": 6, "A": 6}, "C": arm_of(first), "A": arm_of(second), "D": d}

    cells = {"P-CV": cell(p, cv, d_p), "P-AE": cell(p, ae, delta_p), "PJ-P": cell(p + d_j["point"], p, d_j),
             "PQ-P": cell(p + d_q["point"], p, d_q), "P-C": cell(p, c, s(p - c, p - c - 0.01, p - c + 0.01)),
             "AE-CV": cell(ae, cv, s(ae - cv, ae - cv - 0.01, ae - cv + 0.01)),
             "CV-C": cell(cv, c, s(cv - c, cv - c - 0.005, cv - c + 0.005)),
             "P10-P": cell(p - 0.1, p, s(-0.1, -0.12, -0.08)), "Pb-P": cell(p - 0.05, p, s(-0.05, -0.07, -0.03))}
    sides = ["C", "CV", "AE", "P", "PJ", "PQ", "P10", "Pb"]
    loaded = [f"{x}_s{seed}" for x in sides for seed in R.SEEDS]
    summ = {"median": 0.74, "min": 0.7, "max": 0.78, "n": 9}
    rows = {str(seed): {"own": {"drop": 0.4, "train": 0.6, "new": 0.2}, "whole": {"train": 0.95, "new": 0.8}}
            for seed in R.SEEDS}
    return {"subjects": {"train": 1121, "new": 431}, "missing": [], "loaded": loaded,
            "memorisation": {x: rows for x in ("C", "CV", "AE", "P", "PJ", "PQ")},
            "agreement": {"cells": cells, "described": {"P_to_AE": summ, "AE_to_P": summ, "P_to_A": None,
                                                        "A_to_P": None}}, "anatomy": {}}


def finals_text(first=0.744, last=0.31, pj_last=None, recon_first=0.745, recon_last=0.40, skip=()):
    lines = []
    for x in R.NEW:
        if x in skip:
            continue
        for seed in R.SEEDS:
            run = RUN[x].format(seed)
            end = pj_last if (x == "PJ" and pj_last is not None) else last
            lines += [f"{run}: step     0 held-out reconstruction loss {recon_first:.5f}",
                      f"{run}: step     0 val top-1 0.010 (train 0.012) top-1@32 0.1 | GAP top-1 0.2 | held-out loss 9.000 "
                      "| x",
                      f"{run}: step    50 global 11.180 recon {first:.3f} 2.59s/step",
                      f"{run}: step 20000 global 3.210 recon {end:.3f} 1.20s/step",
                      f"{run}: step 20000 held-out reconstruction loss {recon_last:.5f}",
                      f"{run}: best held-out reconstruction at step 14000"]
    for seed in R.SEEDS:
        lines.append(f"ae96_u20_s{seed}: validation t1 0.26000 flair 0.31500")
    return "\n".join(lines) + "\n"


class Rules(unittest.TestCase):
    def run_rules(self, sc, finals=None):
        with tempfile.TemporaryDirectory() as d:
            p, f = Path(d) / "score.json", Path(d) / "finals.txt"
            p.write_text(json.dumps(sc))
            f.write_text(finals_text() if finals is None else finals)
            v = R.rules(p, SIM184, f, Path(d) / "rules.txt")
            return v, (Path(d) / "rules.txt").read_text()

    def test_end_to_end(self):
        v, text = self.run_rules(fake_score())
        self.assertTrue(v["gates"]["R"])
        self.assertEqual(v["P"]["verdict"], PIPE_ALL)
        self.assertEqual((v["J"]["verdict"], v["Q"]["verdict"]), (LOWERS, NOT_PIECE))
        self.assertTrue(v["J"]["read"])
        self.assertIn("the shifts and rotations carry it", v["reading"])
        self.assertIn("RULE P (P: the autoencoder's encoder and loss on C's pipeline): THE PIPELINE, ALL OF IT", text)
        self.assertIn("a K′: P 0.743 (0.723–0.763); CV 0.733 (0.713–0.753); ae20 0.887", text)
        self.assertIn("RULE J (PJ: P without the shifts and rotations): THE PIECE LOWERS AGREEMENT", text)
        self.assertIn("P at step 10,000: a 0.643", text)
        self.assertIn("P at the best held-out checkpoint (steps [14000, 14000, 14000])", text)
        self.assertIn("CV against C: D", text)
        self.assertIn("best held-out reconstruction at step 14000", text)
        self.assertIn("ae96_u20_s1: best validation loss T1 0.26000 FLAIR 0.31500", text)

    def test_not_the_pipeline(self):
        v, text = self.run_rules(fake_score(d_p=s(0.15, 0.13, 0.17), delta_p=s(-0.005, -0.02, 0.01)))
        self.assertEqual(v["P"]["verdict"], NOT_PIPE)
        self.assertFalse(v["J"]["read"])
        self.assertTrue(v["reading"].startswith("not the pipeline"))
        self.assertIn("(described: rule P does not read the pipeline)", text)

    def test_gate_r(self):
        v, text = self.run_rules(fake_score(c=0.73))
        self.assertFalse(v["gates"]["R"])
        self.assertEqual(v["reading"], "not read (a gate fails)")
        self.assertIn("NOT READ", text)
        v, _ = self.run_rules(fake_score(ae=0.885))
        self.assertFalse(v["gates"]["R"])
        self.assertAlmostEqual(v["gates"]["R_values"]["AE"], 0.885)
        v, _ = self.run_rules(fake_score(ae=0.8884))
        self.assertTrue(v["gates"]["R"])

    def test_gate_l(self):
        v, text = self.run_rules(fake_score(), finals_text(pj_last=0.40))
        self.assertEqual(v["gates"]["L"], {"P": True, "PJ": False, "PQ": True})
        self.assertEqual(v["reading"], "not read (a gate fails)")
        self.assertIn("s42 training reconstruction 0.744 → 0.400; held-out 0.74500 → 0.40000, described", text)
        v, _ = self.run_rules(fake_score(), finals_text(last=0.372))
        self.assertTrue(all(v["gates"]["L"].values()))  # at most half: 0.372 = 0.744 / 2
        v, _ = self.run_rules(fake_score(), finals_text(recon_last=0.70))
        self.assertTrue(all(v["gates"]["L"].values()))  # the held-out loss is described, not gated
        v, _ = self.run_rules(fake_score(), finals_text(skip=("PQ",)))
        self.assertFalse(v["gates"]["L"]["PQ"])  # no logs: not read
        v, _ = self.run_rules(fake_score(), "")
        self.assertEqual(v["gates"]["L"], {"P": False, "PJ": False, "PQ": False})

    def test_gate_t(self):
        sc = fake_score()
        sc["loaded"] = [k for k in sc["loaded"] if k not in ("PQ_s1", "PQ_s2")]
        v, _ = self.run_rules(sc)
        self.assertFalse(v["gates"]["T"]["PQ"])
        self.assertEqual(v["reading"], "not read (a gate fails)")


class Logs(unittest.TestCase):
    def test_finals_of_reads_the_trainer_lines(self):
        finals = R.finals_of(finals_text())
        rec = finals[RUN["PQ"].format(42)]
        self.assertEqual(rec[0]["recon"], 0.745)
        self.assertEqual(rec[0]["top1_new"], 0.01)
        self.assertEqual(rec[20000]["train"], {"global": 3.21, "recon": 0.31})
        self.assertEqual(rec[50]["train"], {"global": 11.18, "recon": 0.744})
        self.assertEqual(rec["best_step"], 14000)
        self.assertEqual(finals["ae96_u20_s2"]["ae_validation"], {"t1": 0.26, "flair": 0.315})
        for x in R.NEW:
            self.assertEqual(R.run_side(RUN[x].format(1)), x)
            self.assertIsNone(R.run_side(RUN[x].format(1) + "_step10k"))
        self.assertIsNone(R.run_side("adni_n4_96_codebatch_predict0_c20_20k_j3_recononly_s1"))

    def test_trainer_formats(self):
        """The three line formats as warm.py prints them (its f-strings, copied)."""
        step, keep, per = 20000, {"global": 3.2104, "recon": 0.0041}, 1.2
        line = f"step {step:5d} " + " ".join(f"{k} {v:.3f}" for k, v in keep.items()) + " " f"{per:.2f}s/step"
        self.assertEqual(R.TRAIN_LOSS.match(line)[1], "20000")
        line = f"step {0:5d} held-out reconstruction loss {0.0123456:.5f}"
        self.assertEqual(R.RECON.match(line)[2], "0.01235")
        line = (f"step {0:5d} val top-1 {0.125:.3f} (train {0.094:.3f}) top-1@32 {0.125:.3f} | GAP top-1 {0.172:.3f} | "
                f"held-out loss {10.775:.3f} | rank T1 3.1")
        self.assertEqual(R.TOP1.match(line).groups(), ("0", "0.125", "0.094", "10.775"))


if __name__ == "__main__":
    unittest.main()
