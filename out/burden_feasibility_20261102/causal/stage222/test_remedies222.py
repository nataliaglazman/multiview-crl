"""Tests for stage 222's remedies222.py (rules in causal/stage222/NOTES.md), on stand-in codes (no ADNI data) and stage
184's recorded null simulation. Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage222:\
out/burden_feasibility_20261102/causal/stage187:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    ~/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage222/test_remedies222.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import remedies222 as R  # noqa: E402

SIM184 = HERE.parent / "stage184" / "sim.json"
A_RUN = "adni_n4_96_codebatch_predict0_c20_20k_j3_recononly_s{}"
E_RUN = "adni_n4_96_codebatch_predict0_c20_20k_j3_aeenc_s{}"


def s(p, lo, hi):
    return {"point": p, "lo": lo, "hi": hi}


class Verdicts(unittest.TestCase):
    def test_rules_o_and_n(self):
        v = R.verdict
        self.assertEqual(v(s(0.15, 0.12, 0.18), s(-0.01, -0.03, 0.01), 0.03, "A"), "all of it")
        self.assertEqual(v(s(0.10, 0.08, 0.12), s(-0.06, -0.08, -0.04), 0.03, "A"), "part of it")
        self.assertEqual(v(s(0.10, 0.08, 0.12), s(-0.06, -0.08, 0.01), 0.03, "A"), "described")  # Δ's interval
        self.assertEqual(v(s(0.01, -0.01, 0.03), s(-0.16, -0.18, -0.14), 0.03, "A"), "not")
        self.assertEqual(v(s(0.05, -0.01, 0.09), s(-0.1, -0.12, -0.08), 0.03, "A"), "described")  # D's interval
        self.assertEqual(v(s(-0.05, -0.07, -0.03), s(-0.2, -0.22, -0.18), 0.03, "E"), "agrees less")
        self.assertEqual(v(s(-0.05, -0.07, -0.03), s(-0.2, -0.22, -0.18), 0.03, "A"), "described")

    def test_reading(self):
        r = R.reading
        self.assertTrue(r("all of it", "not").startswith("the gap is the objective's"))
        self.assertTrue(r("part of it", "agrees less").startswith("the gap is the objective's"))
        self.assertTrue(r("not", "part of it").startswith("the gap is the network's"))
        self.assertTrue(r("not", "not").startswith("neither swap"))
        self.assertTrue(r("part of it", "part of it").startswith("both carry part"))
        self.assertTrue(r("all of it", "all of it").startswith("described"))
        self.assertTrue(r("not", "agrees less").startswith("described"))


class Plan(unittest.TestCase):
    def test_pairs(self):
        labels = [f"{x}_s{seed}" for x in R.SIDES for seed in R.SEEDS]
        plan = R.plan_of(labels)
        self.assertEqual(plan["C_s42"][:2], ["C_s1", "C_s2"])
        self.assertEqual(plan["C_s42"][2:], ["E_s42", "E_s1", "E_s2"])
        self.assertEqual(plan["A_s1"], ["A_s42", "A_s2", "AE_s42", "AE_s1", "AE_s2"])
        self.assertEqual(plan["AE_s2"], ["AE_s42", "AE_s1", "A_s42", "A_s1", "A_s2"])
        self.assertEqual(plan["E_s2"][2:], ["C_s42", "C_s1", "C_s2", "CV_s42", "CV_s1", "CV_s2"])
        self.assertEqual(plan["A10_s1"], ["A10_s42", "A10_s2"])
        within = sum(1 for i, t in plan.items() for j in t if i.split("_s")[0] == j.split("_s")[0])
        self.assertEqual(within, 6 * len(R.SIDES))

    def test_paths(self):
        p = R.paths("/x/adni")
        self.assertEqual(str(p["C_s2"]), "/x/adni/stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s2.npz")
        self.assertEqual(str(p["CV_s1"]), "/x/adni/stage220/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s1.npz")
        self.assertEqual(str(p["A_s42"]), f"/x/adni/stage222/exports/{A_RUN.format(42)}.npz")
        self.assertEqual(str(p["E10_s1"]), f"/x/adni/stage222/exports_10k/{E_RUN.format(1)}_step10k.npz")
        self.assertEqual(str(p["AE_s1"]), "/x/adni/stage157/ae96_u20_s1/trained.npz")


def stand_in_codes(rng, n_tr=60, n_new=30, units=4):
    """A shared content z plus, per seed, a mixing and a seed-specific part of a given size."""
    z = rng.normal(size=(n_tr + n_new, units))
    codes = {}
    for x, own in (("C", 1.0), ("A", 0.3), ("E", 0.8), ("AE", 0.2)):
        for seed in R.SEEDS:
            mix = np.linalg.qr(rng.normal(size=(units, units)))[0]
            tag = np.zeros((n_tr + n_new, units))
            tag[:, 0] = own * rng.normal(size=n_tr + n_new)
            views = np.stack([(z + tag) @ mix + 0.2 * rng.normal(size=z.shape) for _ in range(2)])
            codes[f"{x}_s{seed}"] = (views[:, :n_tr], views[:, n_tr:])
    return codes


class Scoring(unittest.TestCase):
    def test_memorised_and_agreement(self):
        codes = stand_in_codes(np.random.default_rng(222))
        mem = R.memorised(codes, 60)
        self.assertEqual(set(mem), {"C", "A", "E", "AE"})  # CV absent here
        cells, described, pairs = R.agreement(codes)
        self.assertEqual(set(cells), {"A-C", "E-C", "A-AE", "E-AE", "AE-C"})
        self.assertEqual(cells["A-AE"]["pairs"], {"C": 6, "A": 6})
        self.assertTrue({"point", "lo", "hi"} <= set(cells["E-C"]["D"]))
        # the seed-specific part's size orders the arms' agreement
        a = {x: cells[f"{x}-C"]["C"]["kernel"]["a"]["median"] for x in ("A", "E")}
        a["C"] = cells["A-C"]["A"]["kernel"]["a"]["median"]
        self.assertGreater(a["A"], a["E"])
        self.assertGreater(a["E"], a["C"])
        self.assertEqual(described["A_to_AE"]["n"], 9)
        self.assertEqual(described["E_to_C"]["n"], 9)
        self.assertIsNone(described["E_to_CV"])


ARM = {"kernel": {"a": {"median": 0.72, "min": 0.70, "max": 0.75}}}


def arm_of(median):
    return {"kernel": {"a": {"median": median, "min": median - 0.02, "max": median + 0.02}}}


def fake_score(cv=True, c=0.723885, ae=0.887425, d_a=s(0.10, 0.08, 0.12), delta_a=s(-0.06, -0.08, -0.04),
               d_e=s(-0.01, -0.03, 0.01), delta_e=s(-0.17, -0.19, -0.15)):
    ref = "CV" if cv else "C"
    a_med, e_med = c + d_a["point"], c + d_e["point"]

    def cell(first, second, d):
        return {"pairs": {"C": 6, "A": 6}, "C": arm_of(first), "A": arm_of(second), "D": d}

    cells = {f"A-{ref}": cell(a_med, c, d_a), f"E-{ref}": cell(e_med, c, d_e), "A-AE": cell(a_med, ae, delta_a),
             "E-AE": cell(e_med, ae, delta_e), f"AE-{ref}": cell(ae, c, s(ae - c, ae - c - 0.01, ae - c + 0.01))}
    if cv:
        cells.update({"A-C": cell(a_med, c, d_a), "E-C": cell(e_med, c, d_e), "CV-C": cell(c, c, s(0, -0.01, 0.01))})
    sides = ["C", "A", "E", "AE"] + (["CV"] if cv else [])
    loaded = [f"{x}_s{seed}" for x in sides for seed in R.SEEDS]
    summ = {"median": 0.74, "min": 0.7, "max": 0.78, "n": 9}
    rows = {str(seed): {"own": {"drop": 0.4, "train": 0.6, "new": 0.2}, "whole": {"train": 0.95, "new": 0.8}}
            for seed in R.SEEDS}
    return {"subjects": {"train": 1121, "new": 431}, "missing": [], "loaded": loaded,
            "memorisation": {x: rows for x in sides},
            "agreement": {"cells": cells, "described": {"A_to_AE": summ, "E_to_C": summ}}, "anatomy": {}}


def finals_text(recon_first=0.02, recon_last=0.005, top1=0.6, e_first=3.4, e_last=0.05, a_first=0.744, a_last=0.3):
    lines = []
    for seed in R.SEEDS:
        a, e = A_RUN.format(seed), E_RUN.format(seed)
        lines += [f"{a}: step     0 held-out reconstruction loss {recon_first:.5f}",
                  f"{a}: step     0 val top-1 0.010 (train 0.012) top-1@32 0.1 | GAP top-1 0.2 | held-out loss 9.000 | x",
                  f"{a}: step    50 global 11.180 recon {a_first:.3f} 2.59s/step",
                  f"{a}: step 20000 global 3.210 recon {a_last:.3f} 1.20s/step",
                  f"{a}: step 20000 held-out reconstruction loss {recon_last:.5f}",
                  f"{a}: step 20000 val top-1 0.300 (train 0.400) top-1@32 0.5 | GAP top-1 0.6 | held-out loss 3.000 | x",
                  f"{e}: step    50 global {e_first:.3f} 0.81s/step",
                  f"{e}: step 20000 global {e_last:.3f} 0.80s/step",
                  f"{e}: step 20000 val top-1 {top1:.3f} (train 0.990) top-1@32 0.9 | GAP top-1 0.9 | held-out loss "
                  "1.000 | x",
                  f"ae96_u20_s{seed}: validation t1 0.00400 flair 0.00500"]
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
        self.assertEqual(v["reference"], "CV")
        self.assertTrue(v["gates"]["R"])
        self.assertEqual(v["O"]["verdict"], "part of it")
        self.assertEqual(v["N"]["verdict"], "not")
        self.assertTrue(v["reading"].startswith("the gap is the objective's"))
        self.assertIn("RULE O (A: the autoencoder's loss on the contrastive network): PART OF IT", text)
        self.assertIn("the GPU, CV − C", text)
        self.assertIn("A against C:", text)
        self.assertIn("step 20000: top-1 0.300 / 0.400, held-out 3.000; held-out reconstruction 0.00500; global 3.210 "
                      "recon 0.300", text)
        self.assertIn("ae96_u20_s1: best validation loss T1 0.00400 FLAIR 0.00500", text)

    def test_reference_falls_back_to_c(self):
        v, text = self.run_rules(fake_score(cv=False))
        self.assertEqual(v["reference"], "C")
        self.assertIn("CV not exported", text)
        self.assertEqual(v["O"]["verdict"], "part of it")

    def test_network_reading(self):
        v, _ = self.run_rules(fake_score(d_a=s(0.01, -0.01, 0.03), delta_a=s(-0.15, -0.17, -0.13),
                                         d_e=s(0.16, 0.14, 0.18), delta_e=s(0.0, -0.02, 0.02)))
        self.assertEqual((v["O"]["verdict"], v["N"]["verdict"]), ("not", "all of it"))
        self.assertTrue(v["reading"].startswith("the gap is the network's"))

    def test_gate_r(self):
        v, text = self.run_rules(fake_score(c=0.73))
        self.assertFalse(v["gates"]["R"])
        self.assertEqual(v["reading"], "not read (a gate fails)")
        self.assertIn("NOT READ", text)
        v, _ = self.run_rules(fake_score(ae=0.885))
        self.assertFalse(v["gates"]["R"])
        v, _ = self.run_rules(fake_score(ae=0.8884))
        self.assertTrue(v["gates"]["R"])

    def test_gate_l(self):
        v, text = self.run_rules(fake_score(), finals_text(a_first=0.744, a_last=0.400))
        self.assertFalse(v["gates"]["L"]["A"])
        self.assertTrue(v["gates"]["L"]["E"])
        self.assertEqual(v["reading"], "not read (a gate fails)")
        self.assertIn("s42 training reconstruction 0.744 → 0.400; held-out 0.02000 → 0.00500, described", text)
        v, text = self.run_rules(fake_score(), finals_text(a_first=0.744, a_last=0.372))
        self.assertTrue(v["gates"]["L"]["A"])  # at most half: 0.372 = 0.744 / 2
        v, text = self.run_rules(fake_score(), finals_text(recon_first=0.02, recon_last=0.011))
        self.assertTrue(v["gates"]["L"]["A"])  # the held-out loss is described, not gated (amendment L2)
        self.assertIn("s42 training reconstruction 0.744 → 0.300; held-out 0.02000 → 0.01100, described", text)
        v, text = self.run_rules(fake_score(), finals_text(top1=0.05))
        self.assertTrue(v["gates"]["L"]["E"])  # top-1 is described, not gated (amendment of 15 Dec)
        v, text = self.run_rules(fake_score(), finals_text(e_first=3.4, e_last=1.8))
        self.assertFalse(v["gates"]["L"]["E"])
        self.assertIn("s1 training InfoNCE 3.400 → 1.800", text)
        v, _ = self.run_rules(fake_score(), "")
        self.assertEqual(v["gates"]["L"], {"A": False, "E": False})  # no logs: not read

    def test_gate_t(self):
        sc = fake_score()
        sc["loaded"] = [k for k in sc["loaded"] if k not in ("E_s1", "E_s2")]
        v, _ = self.run_rules(sc)
        self.assertFalse(v["gates"]["T"]["E"])
        self.assertEqual(v["reading"], "not read (a gate fails)")


class Logs(unittest.TestCase):
    def test_finals_of_reads_the_trainer_lines(self):
        rec = R.finals_of(finals_text())[A_RUN.format(42)]
        self.assertEqual(rec[0]["recon"], 0.02)
        self.assertEqual(rec[0]["top1_new"], 0.01)
        self.assertEqual(rec[20000]["train"], {"global": 3.21, "recon": 0.3})
        self.assertEqual(rec[50]["train"], {"global": 11.18, "recon": 0.744})
        self.assertEqual(R.finals_of(finals_text())[E_RUN.format(1)][50]["train"], {"global": 3.4})
        self.assertIsNone(R.run_side(E_RUN.format(1) + "_step10k"))
        self.assertEqual(R.run_side(E_RUN.format(42)), "E")
        self.assertEqual(rec[20000]["heldout"], 3.0)
        self.assertEqual(R.finals_of(finals_text())["ae96_u20_s2"]["ae_validation"], {"t1": 0.004, "flair": 0.005})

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
