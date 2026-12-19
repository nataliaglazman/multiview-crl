"""Tests for stage 265's score265.py (rules in causal/stage265/NOTES.md), on stand-in numbers (no ADNI data). Run from
the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage265:\
out/burden_feasibility_20261102/causal/stage260:out/burden_feasibility_20261102/causal/stage251:\
out/burden_feasibility_20261102/causal/stage222:out/burden_feasibility_20261102/causal/stage187:\
out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    ~/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage265/test_score265.py
"""

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for stage in ("stage187", "stage222", "stage251", "stage260"):
    sys.path.insert(0, str(HERE.parent / stage))
sys.path.insert(0, str(HERE))
import score265 as R  # noqa: E402


def s(p, lo, hi):
    return {"point": p, "lo": lo, "hi": hi}


E512 = {"whole": 0.227639, "own": 0.187444}


def table(held, readable, half=0.01, spread=0.003):
    """One table: M per side (held out given, all subjects .015 higher), each seed's M (point ± spread), the
    comparisons and the described differences (point ± half)."""
    m = {x: {"seeds": 3, "heldout": s(v, v - 0.03, v + 0.03), "all": s(v + 0.015, v - 0.015, v + 0.045)}
         for x, v in held.items()}
    seeds = {f"{x}_s{sd}": {"heldout": v + off, "all": v + 0.015 + off}
             for x, v in held.items() for sd, off in zip(R.SEEDS, (-spread, 0.0, spread))}
    diffs = {}
    for name, (x, y) in R.COMPARISONS.items():
        p = held[x] - held[y]
        diffs[name] = {"heldout": s(p, p - half, p + half), "all": s(p, p - half, p + half)}
    return {"readable": readable, "M": m, "seeds": seeds, "diffs": diffs}


def mem_rows(drop, share=0.6):
    return {str(sd): {"own": {"train": 0.6, "new": 0.6 - drop, "drop": drop}, "memorised_share": share,
                      "whole": {"train": 0.9, "new": 0.85}, "shared": {"train": 0.95, "new": 0.94},
                      "cross_seed": [0.5, 0.5]}
            for sd in R.SEEDS}


def cell(a_c, a_a, half=0.01):
    side = lambda a: {"kernel": {"a": {"median": a}, "P": {"median": 0.9}, "last": {"median": 0.5}}}  # noqa: E731
    return {"C": side(a_c), "A": side(a_a), "D": s(a_c - a_a, a_c - a_a - half, a_c - a_a + half)}


def fake_score(arms=None, a=None, drops=None, seeds_missing=(), half=0.01, gate_r=None, gate_rs=None):
    """arms: {table: {side: held-out M}} (E512 at stage 251's by default); a: {side: a}; drops: {side: own drop}."""
    arms = arms or {"whole": {"T": 0.228, "Tr": 0.229, "P": 0.231, "TP": 0.230},
                    "own": {"T": 0.188, "Tr": 0.189, "P": 0.190, "TP": 0.189}}
    a = {"E512": R.GATE_RS if gate_rs is None else gate_rs, "T": 0.92, "Tr": 0.92, "P": 0.915, "TP": 0.918, **(a or {})}
    drops = {"E512": None, "T": 0.45, "Tr": 0.45, "P": 0.45, "TP": 0.45, **(drops or {})}
    loaded = [f"{x}_s{sd}" for x in R.CODES for sd in R.SEEDS if f"{x}_s{sd}" not in seeds_missing]
    an = {"subjects": {"train": 710, "heldout": 272}, "measures": 253, "old": {}, "wide": {}, "settings": {}}
    for reader in R.READERS:
        an["settings"][reader] = {}
        for t in R.TABLES:
            held = {"E512": (gate_r or E512)[t], **arms[t]}
            an[reader][t] = table(held, {"whole": 192, "own": 37}[t], half)
            for lab in seeds_missing:
                an[reader][t]["seeds"].pop(lab, None)
            an["settings"][reader][t] = {"per": {}, "all": {"fits": 10, "gamma_low": 0.1, "gamma_high": 0.2,
                                                            "alpha_low": 0.3, "alpha_high": 0.1, "first_low": 0.0,
                                                            "first_high": 0.0, "linear_low": 0.0, "linear_high": 0.0}}
    mem = {}
    for x in R.CODES:
        rows = mem_rows(0.45 if drops[x] is None else drops[x])
        if x == "E512":
            for sd, d in R.GATE_RM.items():
                rows[str(sd)]["own"]["drop"] = d
        mem[x] = rows
    cells = {name: cell(a[x], a[y], half) for name, (x, y) in R.COMPARISONS.items()}
    cells.update({f"{name} a20": cell(a[x] - 0.1, a[y] - 0.1) for name, (x, y) in R.COMPARISONS.items()})
    return {"loaded": loaded, "missing": list(seeds_missing), "subjects": {"train": 1121, "new": 431},
            "units": {k: 512 for k in loaded}, "twonn": {k: 9.0 for k in loaded}, "memorisation": mem,
            "agreement": {"cells": cells, "sides": {x: {"a": {"median": a[x], "min": a[x], "max": a[x]}} for x in R.CODES},
                          "participation": {k: [20.0, 21.0] for k in loaded}},
            "anatomy": an}


def finals_text(skip=(), first=1.8, last=0.005, predict_ok=True, change=True, extra_change=()):
    lines = []
    for x in R.ARMS:
        for sd in R.SEEDS:
            run = R.RUN_NAME[x].format(sd)
            if (x, sd) in skip:
                continue
            lines.append(f"{run}: gpu Tesla V100-SXM2-32GB, 32768 MiB")
            pred = " predict 0.412" if x in ("P", "TP") else ""
            lines.append(f"{run}: step     0 val top-1 0.916 (train 0.931) top-1@32 0.971 | GAP top-1 0.916 | held-out loss "
                         f"1.774 | rank T1 149.4 FLAIR 148.4")
            lines.append(f"{run}: step    50 global {first:.3f}{pred} 2.32s/step")
            lines.append(f"{run}: step 10000 global 0.007{pred} 1.51s/step")
            lines.append(f"{run}: step 20000 global {last:.3f}{pred} 1.52s/step")
            lines.append(f"{run}: step 20000 val top-1 0.996 (train 0.996) top-1@32 1.000 | GAP top-1 0.996 | held-out "
                         f"loss 0.178 | rank T1 54.2 FLAIR 53.2")
            if change:
                lines.append(f"{run}: stage 265: E's network split at its map (64 channels on 6 cubed cells); the linear "
                             "maps in the pool")
                if x in ("T", "Tr", "TP"):
                    lines.append(f"{run}: stage 265: TailCode branch beside the linear map: interior cells 23 tail "
                                 f"thresholds (2.0, 3.0, 4.0) gauge {'running' if x == 'Tr' else 'batch'} features 448 "
                                 "starting at zero")
                    lines.append(f"{run}: stage 265: TailCode features scaled to E's untrained map, mean |activation| "
                                 "over the first 32 training subjects: T1 0.0052 FLAIR 0.0049")
                if x in ("P", "TP"):
                    lines.append(f"{run}: cross-view prediction weight 1.0 maps linear target gap momentum 0.996 "
                                 "whitening ridge 0.1 batches same initial target spread 1.0")
            for ln in extra_change:
                lines.append(f"{run}: {ln}")
            if x in ("P", "TP"):
                lines.append(f"{run}: predict lines 400 finite {400 if predict_ok else 399}")
    return "\n".join(lines) + "\n"


class Paths(unittest.TestCase):
    def test_names_match_the_training_job(self):
        job = (HERE / "job_train265.sh").read_text()
        for x in R.ARMS + ("E512",):
            arm = "E" if x == "E512" else x
            m = re.search(rf"^    {arm}\) EXTRA=\([^)]*\); RUN=(\S+)_s\$SEED ;;$", job, re.M)
            self.assertIsNotNone(m, x)
            self.assertEqual(f"{m[1]}_s{{}}", R.RUN_NAME[x])
        p = R.paths("/adni")
        self.assertEqual(str(p["E512_s42"]), f"/adni/stage251/exports/{R.RUN_NAME['E512'].format(42)}.npz")
        self.assertEqual(str(p["TP_10k_s1"]), f"/adni/stage265/exports_10k/{R.RUN_NAME['TP'].format(1)}_step10k.npz")
        self.assertEqual(len(p), len(R.SIDES) * 3)

    def test_labels(self):
        for lab, side in (("Tr_s42", "Tr"), ("E512_10k_s2", "E512_10k"), ("TPpc20_s1", "TPpc20")):
            self.assertEqual(R.side_of(lab), side)
            import seed_stability as S

            self.assertEqual(S.side_of(lab), side)


class Words(unittest.TestCase):
    def test_m(self):
        self.assertEqual(R.word_m(s(0.04, 0.01, 0.07), [0.30, 0.31], [0.25, 0.26]), "adds")
        self.assertEqual(R.word_m(s(0.04, 0.01, 0.07), [0.30, 0.25], [0.26, 0.27]), "part")  # seeds overlap
        self.assertEqual(R.word_m(s(0.04, -0.01, 0.07), [0.30], [0.25]), "part")
        self.assertEqual(R.word_m(s(0.005, -0.02, 0.025), [], []), "none")
        self.assertEqual(R.word_m(s(0.005, -0.04, 0.025), [], []), "part")
        self.assertEqual(R.word_m(s(-0.04, -0.07, -0.01), [0.25], [0.30]), "costs")
        self.assertEqual(R.word_m(s(0.02, 0.001, 0.04), [0.3], [0.2]), "part")
        self.assertEqual(R.verdict_m({"whole": "adds", "own": "adds"}), "adds")
        self.assertEqual(R.verdict_m({"whole": "adds", "own": "part"}), "mixed")
        self.assertEqual(R.verdict_m({"whole": "none", "own": "none"}), "none")

    def test_a(self):
        self.assertEqual(R.word_a(s(0.05, 0.01, 0.09)), "agrees more")
        self.assertEqual(R.word_a(s(0.01, -0.03, 0.05)), "no different")
        self.assertEqual(R.word_a(s(-0.05, -0.09, -0.01)), "agrees less")
        self.assertEqual(R.word_a(s(-0.05, -0.09, 0.01)), "described")

    def test_readings(self):
        self.assertEqual(R.reading_piece("adds", "no different"), "put back")
        self.assertEqual(R.reading_piece("adds", "agrees less"), "leave out")
        self.assertEqual(R.reading_piece("none", "agrees more"), "leave out")
        self.assertEqual(R.reading_piece("costs", "no different"), "leave out")
        self.assertEqual(R.reading_piece("mixed", "no different"), "described")
        self.assertEqual(R.reading_both("adds", "no different", {"T": "none", "P": "mixed"}),
                         ("put back", "the two act only together"))
        self.assertEqual(R.reading_both("adds", "no different", {"T": "adds", "P": "none"}), ("put back", ""))
        self.assertEqual(R.reading_both("none", "no different", {"T": "adds", "P": "none"}),
                         ("leave out", "the prediction term cancels TailCode"))
        self.assertEqual(R.reading_both("costs", "no different", {"T": "none", "P": "adds"}),
                         ("leave out", "TailCode cancels the prediction term"))
        # a piece whose M adds but whose a agrees less is left out, yet TP adding is not "only together"
        self.assertEqual(R.reading_both("adds", "no different", {"T": "adds", "P": "none"})[1], "")
        self.assertTrue(R.reading_gauge("none", "no different").startswith("the running gauge is preferred"))
        self.assertTrue(R.reading_gauge("adds", "agrees more").startswith("the running gauge is preferred"))
        self.assertEqual(R.reading_gauge("costs", "no different"), "the BatchNorm gauge is kept")
        self.assertEqual(R.reading_gauge("none", "agrees less"), "the BatchNorm gauge is kept")
        self.assertEqual(R.reading_gauge("part", "no different"), "described")
        self.assertTrue(R.memorises_less("partly") and R.memorises_less("not memorised"))
        self.assertFalse(R.memorises_less("memorised"))


class Finals(unittest.TestCase):
    def test_parse(self):
        f = R.finals_of(finals_text())
        run = R.RUN_NAME["TP"].format(42)
        self.assertEqual(f[run][50]["train"], {"global": 1.8, "predict": 0.412})
        self.assertEqual(f[run]["predict"], (400, 400))
        self.assertEqual(f[run][20000]["heldout"], 0.178)
        self.assertTrue(any("TailCode branch" in ln for ln in f[run]["change"]))
        self.assertTrue(any("cross-view prediction weight 1.0" in ln for ln in f[run]["change"]))
        self.assertEqual(f[run]["gpu"], "Tesla V100-SXM2-32GB, 32768 MiB")
        nan = R.finals_of(f"{run}: step   100 global 1.2 predict nan 2.0s/step\n")
        self.assertTrue(np.isnan(nan[run][100]["train"]["predict"]))

    def loaded(self):
        return [f"{x}_s{sd}" for x in R.ARMS for sd in R.SEEDS]

    def test_gate_l(self):
        g = R.gate_l(R.finals_of(finals_text()), self.loaded())
        self.assertTrue(all(r["passes"] for x in R.ARMS for r in g[x].values()))
        g = R.gate_l(R.finals_of(finals_text(last=1.0)), self.loaded())
        self.assertFalse(any(r["passes"] for x in R.ARMS for r in g[x].values()))
        g = R.gate_l(R.finals_of(finals_text(skip={("T", 42)})), self.loaded())
        self.assertFalse(g["T"][R.RUN_NAME["T"].format(42)]["passes"])

    def test_gate_k(self):
        g = R.gate_k(R.finals_of(finals_text()), self.loaded())
        self.assertTrue(all(all(v.values()) for v in g.values()), g)
        g = R.gate_k(R.finals_of(finals_text(predict_ok=False)), self.loaded())
        self.assertFalse(any(g["P"].values()) or any(g["TP"].values()))
        self.assertTrue(all(g["T"].values()) and all(g["Tr"].values()))
        g = R.gate_k(R.finals_of(finals_text(change=False)), self.loaded())
        self.assertFalse(any(any(v.values()) for v in g.values()))
        # a T run that also states the prediction term fails
        g = R.gate_k(R.finals_of(finals_text(extra_change=("cross-view prediction weight 1.0 maps linear target gap "
                                                           "momentum 0.996 whitening ridge 0.1",))), self.loaded())
        self.assertFalse(any(g["T"].values()))
        self.assertTrue(all(g["TP"].values()))
        # a tail run must state its feature scale
        text = "\n".join(ln for ln in finals_text().splitlines() if "features scaled" not in ln) + "\n"
        g = R.gate_k(R.finals_of(text), self.loaded())
        self.assertFalse(any(g["T"].values()) or any(g["Tr"].values()) or any(g["TP"].values()))
        self.assertTrue(all(g["P"].values()))
        # the Tr arm must state the running gauge, T the batch one
        text = finals_text().replace("gauge running", "gauge batch")
        g = R.gate_k(R.finals_of(text), self.loaded())
        self.assertFalse(any(g["Tr"].values()))


class Stats(unittest.TestCase):
    def test_arm_stats(self):
        rng = np.random.default_rng(0)
        r2, boot = {}, {}
        for side in R.SIDES:
            for sd in R.SEEDS:
                lab = f"{side}_s{sd}"
                r2[lab] = {v: {"kernel": rng.uniform(0, 0.4, 30)} for v in R.VIEWS}
                for v in R.VIEWS:
                    boot[(lab, v)] = rng.uniform(0, 0.4, (50, 30))
        readable = rng.uniform(size=30) > 0.3
        out = R.arm_stats(r2, boot, r2, boot, readable)
        import width as W

        per = {x: W.per_measure(r2, boot, [f"{x}_s{sd}" for sd in R.SEEDS]) for x in R.SIDES}
        for name, (x, y) in R.COMPARISONS.items():
            self.assertAlmostEqual(out["diffs"][name]["heldout"]["point"], (per[x][0] - per[y][0])[readable].mean())
        (a, b), (c, e) = R.INTERACTION
        want = ((per[a][0] - per[b][0]) - (per[c][0] - per[e][0]))[readable].mean()
        self.assertAlmostEqual(out["diffs"]["interaction"]["all"]["point"], want)
        self.assertIn("T_10k-T", out["diffs"])
        self.assertIn("T|P", out["diffs"])
        self.assertEqual(out["readable"], int(readable.sum()))
        self.assertAlmostEqual(out["seeds"]["Tr_s1"]["heldout"], R.seed_m(r2, "Tr_s1", readable))

    def test_plan_and_split(self):
        labels = [f"{x}_s{sd}" for x in R.CODES for sd in R.SEEDS if (x, sd) != ("P", 2)]
        plan = R.agreement_plan(labels)
        self.assertEqual(plan["T_s42"], ["Tpc20_s1", "Tpc20_s2"])
        self.assertEqual(plan["Tpc20_s42"], ["Tpc20_s1", "Tpc20_s2"])
        self.assertEqual(plan["P_s42"], ["Ppc20_s1"])
        self.assertNotIn("P_s2", plan)
        pairs = {(i, j): {"rec": (i, j)} for i, t in plan.items() for j in t}
        boots = {k: np.zeros(3) for k in pairs}
        split = R.split_pairs(pairs, boots)
        self.assertIn(("T_s42", "T_s1"), split["a"][0])
        self.assertIn(("Ttop_s42", "Ttop_s1"), split["a20"][0])
        self.assertEqual(len(split["a"][0]) + len(split["a20"][0]), len(pairs))
        self.assertEqual(split["a"][0][("E512_s1", "E512_s2")], {"rec": ("E512_s1", "E512pc20_s2")})

    def test_twonn(self):
        rng = np.random.default_rng(1)
        x = rng.uniform(size=(1500, 5)) @ rng.standard_normal((5, 40))
        self.assertAlmostEqual(R.twonn(x), 5, delta=0.6)
        train = rng.standard_normal((2, 100, 6))
        new = rng.standard_normal((2, 431, 6))
        train[:, :, 5] = 1.0  # constant unit dropped
        out = R.heldout_twonn({"T_s42": (train, new)}, 100)
        self.assertTrue(np.isfinite(out["T_s42"]))


class Rules(unittest.TestCase):
    def run_rules(self, sc, text=None):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "score.json"
            p.write_text(json.dumps(sc))
            f = Path(d) / "finals.txt"
            f.write_text(text if text is not None else finals_text())
            summ = Path(d) / "rules.txt"
            v = R.rules(p, f, None, summ)
            return v, summ.read_text()

    def test_expected_world(self):
        v, text = self.run_rules(fake_score())
        self.assertTrue(v["gates"]["pass"], v["gates"])
        self.assertEqual(v["pieces"], {"T": "leave out", "P": "leave out"})
        self.assertEqual(v["both"][0], "leave out")
        self.assertTrue(v["gauge"].startswith("the running gauge is preferred"))
        self.assertIn("TailCode: LEAVE OUT (M none, a no different)", text)
        self.assertIn("memorised", v["memorisation"]["T"])

    def test_tailcode_adds(self):
        arms = {"whole": {"T": 0.270, "Tr": 0.270, "P": 0.229, "TP": 0.272},
                "own": {"T": 0.230, "Tr": 0.231, "P": 0.188, "TP": 0.232}}
        v, text = self.run_rules(fake_score(arms=arms))
        self.assertEqual(v["pieces"]["T"], "put back")
        self.assertEqual(v["pieces"]["P"], "leave out")
        self.assertEqual(v["both"], ["put back", ""])
        self.assertEqual(v["words"]["T"]["tables"], {"whole": "adds", "own": "adds"})

    def test_agrees_less_leaves_out(self):
        arms = {"whole": {"T": 0.270, "Tr": 0.270, "P": 0.229, "TP": 0.272},
                "own": {"T": 0.230, "Tr": 0.231, "P": 0.188, "TP": 0.232}}
        v, _ = self.run_rules(fake_score(arms=arms, a={"T": 0.85}))
        self.assertEqual(v["words"]["T"]["a"], "agrees less")
        self.assertEqual(v["pieces"]["T"], "leave out")
        self.assertEqual(v["words"]["G"]["a"], "agrees more")

    def test_memorises_less_named(self):
        _, text = self.run_rules(fake_score(drops={"P": 0.01}))
        self.assertIn("memorisation, P: NOT MEMORISED (memorises less than E512)", text)
        self.assertIn("memorises less than E512 (a gain of its own): P", text)

    def test_gates_fail(self):
        for kw, word in ((dict(gate_r={"whole": 0.23, "own": 0.187444}), "gate R ("),
                         (dict(gate_rs=0.91), "gate R_S"),
                         (dict(seeds_missing=("T_s42", "T_s1")), "gate T")):
            v, text = self.run_rules(fake_score(**kw))
            self.assertFalse(v["gates"]["pass"], kw)
            self.assertIn("NOT READ", text)
            self.assertIn("FAILS", [ln for ln in text.splitlines() if ln.startswith(word)][0])
        v, text = self.run_rules(fake_score(), finals_text(last=1.0))
        self.assertFalse(v["gates"]["pass"])
        v, text = self.run_rules(fake_score(), finals_text(predict_ok=False))
        self.assertFalse(v["gates"]["pass"])
        self.assertFalse(v["gates"]["K"]["P"])

    def test_two_seeds_read(self):
        sc = fake_score(seeds_missing=("Tr_s2",))
        v, text = self.run_rules(sc, finals_text(skip={("Tr", 2)}))
        self.assertTrue(v["gates"]["pass"], v["gates"])
        self.assertIn("with two seeds in Tr", text)


if __name__ == "__main__":
    unittest.main()
