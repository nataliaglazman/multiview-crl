"""Tests for score240.py (stage 240) on stand-ins and on the simulation's files; no ADNI data. Run from causal/stage240
with PYTHONPATH=.:../stage187:../stage219:../..:../../../regional_pilot_20261028/shim:<repo>. Last line on success:
TEST SCORE240 PASSES."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import core240 as C
import memorisation as MEM
import score240 as S

HERE = Path(__file__).resolve().parent


def summ(point, half=0.004):
    return {"point": point, "lo": point - half, "hi": point + half}


class Simulation(unittest.TestCase):
    def test_margins_are_the_simulations(self):
        m = json.loads((HERE / "sim" / "margins.json").read_text())["margins"]
        self.assertEqual(S.margins_from(m), S.MARGINS)

    def test_j20_rates_are_the_simulations(self):
        for name, rates, call in (("n1_q6.json", S.J20_POWER, "adds"), ("n0.json", S.J20_NULL, "adds nothing")):
            draws = json.loads((HERE / "sim" / name).read_text())["draws"]
            self.assertEqual(len(draws), 200)
            for t, rate in rates.items():
                calls = [C.verdict_j(r["anatomy"][t]["delta"]["J20"]["heldout"], S.MARGINS[t]["m_J20"]) for r in draws]
                self.assertAlmostEqual(calls.count(call) / len(calls), rate, places=3)


class Plumbing(unittest.TestCase):
    def test_paths(self):
        p = S.paths("/x")
        self.assertEqual(len(p), 9)
        self.assertEqual(str(p["C_s42"]), "/x/stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s42.npz")
        self.assertEqual(str(p["CV_s1"]), "/x/stage220/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_v100_s1.npz")
        self.assertEqual(str(p["c64_s2"]), "/x/stage150/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s2.npz")

    def test_plan(self):
        groups, contrasts = S.plan({"C", "CV", "c64"})
        self.assertEqual(groups["C_S"], ["C_S_s42", "C_S_s1", "C_S_s2"])
        self.assertEqual(groups["C_J20"], ["C_J20"])
        self.assertEqual(contrasts["K"], ("C_S", "C"))
        self.assertEqual(contrasts["J"], ("C_J", "C"))
        self.assertEqual(contrasts["J20"], ("C_J20", "C"))
        self.assertEqual(contrasts["CV_J"], ("CV_J", "CV"))
        self.assertEqual(contrasts["O_vs_noise"], ("C_O", "noise"))
        self.assertEqual(contrasts["J_vs_c64"], ("C_J", "c64"))
        groups, contrasts = S.plan({"C", "c64"})
        self.assertNotIn("CV", groups)
        self.assertNotIn("CV_K", contrasts)

    def test_split_stats_is_measure(self):
        rng = np.random.default_rng(3)
        codes = MEM.simulated_codes("both", rng, n_train=80, n_new=40, units=8, content=7, own=2)
        labels = MEM.fold_labels(80)
        mine = S.split_stats(*C.split(codes, labels))
        ref = MEM.measure(codes, labels)
        for s in ref:
            for name in MEM.PARTS:
                for key in ("train", "new", "drop"):
                    self.assertAlmostEqual(mine[s][name][key], ref[s][name][key], places=12)
            np.testing.assert_allclose(mine[s]["cross_seed"], ref[s]["cross_seed"], atol=1e-12)

    def test_gate_g1(self):
        an = {t: {"M": {g: {k: {"point": v + 0.0019} for k, v in S.REF_G1[g][t].items()} for g in S.REF_G1}}
              for t in ("whole", "own")}
        ok, gaps = S.gate_g1(an)
        self.assertTrue(ok)
        self.assertEqual(len(gaps), 8)
        an["own"]["M"]["c64"]["heldout"]["point"] += 0.0002
        self.assertFalse(S.gate_g1(an)[0])
        del an["whole"]["M"]["c64"]
        self.assertFalse(S.gate_g1(an)[0])  # G1 needs both codes

    def test_gate_g2(self):
        split = {str(s): {"own": {"drop": v - 0.0049}} for s, v in S.REF_G2.items()}
        self.assertTrue(S.gate_g2(split)[0])
        split["1"]["own"]["drop"] = S.REF_G2[1] + 0.0051
        self.assertFalse(S.gate_g2(split)[0])
        del split["1"]
        self.assertFalse(S.gate_g2(split)[0])


def stand_in_score(sj_own=True, gates=True):
    """A score.json's shape with chosen deltas: whole keeps and adds nothing; own keeps and adds (or, with S_J failing,
    J20 adds nothing)."""
    def table(dk, dj, dj20, mj, mj20, readable):
        sets = ("heldout", "all", "train")
        M = {g: {k: summ(v) for k in sets} for g, v in (("C", 0.18), ("C_S", 0.185), ("C_O", 0.05), ("C_J", mj),
                                                        ("C_J20", mj20), ("c64", 0.2), ("noise", 0.0),
                                                        ("image", 0.4), ("CV", 0.18), ("CV_S", 0.185), ("CV_O", 0.05),
                                                        ("CV_J", mj), ("CV_J20", mj20))}
        delta = {c: {k: summ(v) for k in sets} for c, v in (("K", dk), ("J", dj), ("J20", dj20), ("J_vs_J20", mj - mj20),
                                                             ("O_vs_noise", 0.05), ("J_vs_c64", -0.01), ("CV_K", dk),
                                                             ("CV_J", dj), ("CV_J20", dj20))}
        return {"readable": readable, "M": M, "delta": delta, "movers": {"K": [["m1", 0.01]], "J": [["m2", 0.02]]}}
    an = {"whole": table(0.005, 0.004, 0.004, 0.19, 0.19, 192),
          "own": table(0.005, 0.025, 0.004, 0.12 if sj_own else 0.10, 0.10 if sj_own else 0.13, 37)}
    return {"gates": {"G1": {"pass": gates, "gaps": {"C whole all": 0.0001}}, "G2": {"pass": True, "gaps": {"42": 0.0}}},
            "anatomy": an, "split": {"C": {"42": {"own": {"train": 0.72, "new": 0.23, "drop": 0.49},
                                                  "cross_seed": [0.86, 0.87]}}},
            "heldout_only": {"subjects": 272, "whole": {"M": {"C": summ(0.17), "C_S": summ(0.175), "C_J": summ(0.18)},
                                                        "delta": {"K": summ(0.005), "J": summ(0.01)}}}}


class Rules(unittest.TestCase):
    def run_rules(self, sc):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "score.json"
            p.write_text(json.dumps(sc))
            res = S.rules(p, Path(d) / "rules.txt")
            return res, (Path(d) / "rules.txt").read_text()

    def test_readings(self):
        res, text = self.run_rules(stand_in_score())
        self.assertEqual(res["tables"]["whole"]["reading"], "the anatomy sits in what the seeds reproduce")
        self.assertEqual((res["tables"]["own"]["K"], res["tables"]["own"]["J"]), ("keeps", "adds"))
        self.assertEqual(res["tables"]["own"]["reading"], "each seed holds anatomy the others lack")
        self.assertEqual(res["replica"]["own"]["J"], "adds")
        self.assertIn("READING: K keeps, J adds nothing", text)

    def test_sj_fallback_carries_the_caveat(self):
        res, text = self.run_rules(stand_in_score(sj_own=False))
        own = res["tables"]["own"]
        self.assertFalse(own["S_J"])
        self.assertEqual(own["J read with"], "J20")
        self.assertEqual(own["J"], "adds nothing")
        self.assertIn("63%", own["caveat"])
        self.assertIn("rule J reads J20", text)

    def test_failed_gate_reads_nothing(self):
        res, text = self.run_rules(stand_in_score(gates=False))
        self.assertEqual(res["tables"], {})
        self.assertIn("nothing is read", text)


class EndToEnd(unittest.TestCase):
    def test_analyse_on_stand_ins(self):
        """The whole path after loading, on small simulated codes and measures: it runs, writes only aggregates and the
        rules read its output."""
        rng = np.random.default_rng(240)
        n_train, n_new, units = 160, 90, 8
        n = n_train + n_new
        z = rng.standard_normal((n, 10))
        codes, reps = {}, {}
        for g, d in (("C", units), ("CV", units), ("c64", 12)):
            for s in S.SEEDS:
                mix = rng.standard_normal((10, d)) / np.sqrt(10)
                views = np.stack([np.tanh(z @ mix) + 0.1 * rng.standard_normal((n, d)) for _ in range(2)])
                codes[f"{g}_s{s}"] = (views[:, :n_train], views[:, n_train:])
                reps[f"{g}_s{s}"] = ("code", d, None, *codes[f"{g}_s{s}"])
        img = np.stack([z @ rng.standard_normal((10, 16)) + 0.5 * rng.standard_normal((n, 16)) for _ in range(2)])
        reps["image"] = ("image", 16, None, img[:, :n_train], img[:, n_train:])
        x = z @ rng.standard_normal((10, 30)) + rng.standard_normal((n, 30)) * rng.uniform(0.5, 3, 30)
        rows_tr = np.sort(rng.choice(n_train, 110, replace=False))
        rows_he = np.sort(rng.choice(n_new, 60, replace=False))
        names = [f"m{j}" for j in range(30)]
        saved = []
        res = S.analyse(codes, n_train, reps, rows_tr, rows_he, x[:n_train][rows_tr], x[n_train:][rows_he], names,
                        save=lambda r: saved.append(json.dumps(r, default=float)), log=lambda *_: None)
        self.assertEqual(len(saved), 2)
        self.assertEqual(set(res["split"]), {"C", "CV"})
        self.assertEqual(set(res["gates"]), {"G1", "G2"})
        self.assertFalse(res["gates"]["G1"]["pass"])  # stand-in values are not stage 205's
        for t in ("whole", "own"):
            a = res["anatomy"][t]
            self.assertGreater(a["readable"], 0)
            for g in ("C", "C_S", "C_O", "C_J", "C_J20", "CV_J", "c64", "noise", "image"):
                self.assertEqual(set(a["M"][g]), {"heldout", "all", "train"})
            d = a["delta"]["K"]["heldout"]["point"]
            self.assertAlmostEqual(d, a["M"]["C_S"]["heldout"]["point"] - a["M"]["C"]["heldout"]["point"], places=12)
            self.assertEqual(len(a["movers"]["J"]), min(C.MOVERS, a["readable"]))
            h = res["heldout_only"][t]
            self.assertEqual(h["readable"], a["readable"])
            self.assertEqual(set(h["M"]), {"C", "C_S", "C_J"})
        text = json.dumps(res, default=float)

        def lengths(o):
            if isinstance(o, dict):
                for v in o.values():
                    yield from lengths(v)
            elif isinstance(o, list):
                yield len(o)
                for v in o:
                    yield from lengths(v)
        per_subject = {n_train, n_new, len(rows_tr), len(rows_he), len(rows_tr) + len(rows_he)}
        self.assertFalse(per_subject & set(lengths(json.loads(text))), "a list as long as a set of subjects")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "score.json"
            p.write_text(text)
            out = S.rules(p)
        self.assertEqual(out["tables"], {})  # G1 fails on stand-ins: nothing is read


if __name__ == "__main__":
    import sys

    result = unittest.main(exit=False, verbosity=1).result
    ok = result.wasSuccessful()
    print("TEST SCORE240 PASSES" if ok else "TEST SCORE240 FAILS")
    sys.exit(0 if ok else 1)
