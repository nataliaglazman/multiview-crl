"""Tests for stage 273's scorer (score273.py). Torch-free; stand-in exports only (no ADNI data).

    cd out/burden_feasibility_20261102/causal/stage273 && \
        PYTHONPATH=.:../stage260:../stage222:../stage251 ~/miniconda3/envs/monai_env/bin/python -m unittest test_score273

Stage 267's test_score267.py, adapted: the cluster's score() runs end to end on stand-in exports (the anatomy readout
needs FreeSurfer, so it is replaced by a stand-in block in its format).
"""

import contextlib
import importlib.util
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import score251
import score273 as P
import seeds260

N_TRAIN, N_VAL, N_TEST = 120, 40, 20
N_NEW = N_VAL + N_TEST
UNITS = 48
HERE = Path(__file__).resolve().parent
WEAK, STRONG = 0.05, 1.2
MEMORISE = {"E512": STRONG, "R": STRONG, "R_10k": WEAK, "H": WEAK, "H_10k": WEAK}


def score267():
    spec = importlib.util.spec_from_file_location("score267", HERE.parent / "stage267" / "score267.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stand_in(root, rng, memorise, shared=8, noise=0.3):
    """Exports in the real format under root (the cluster's adni/ layout): one shared latent for every side, each seed a
    random mix of it plus noise, and, for the sides in ``memorise``, an own part that both views share for training
    people only (scaled by its value). IDs are made-up strings shaped like ADNI's (checked never to reach the score)."""
    z = rng.normal(size=(N_TRAIN + N_NEW, shared))
    ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(N_TRAIN + N_NEW)])
    for side, pattern in P.CODES.items():
        for s in P.SEEDS:
            mix = rng.normal(size=(shared, UNITS))
            views = [z @ mix + noise * rng.normal(size=(len(z), UNITS)) for _ in range(2)]
            if side in memorise:
                own = rng.normal(size=(len(z), 4)) @ rng.normal(size=(4, UNITS)) * memorise[side]
                fresh = rng.normal(size=(N_NEW, 4)) @ rng.normal(size=(4, UNITS)) * memorise[side]
                views[0] = views[0] + own
                views[1] = views[1] + np.concatenate([own[:N_TRAIN], fresh])
            code = np.stack(views).astype(np.float32)
            path = Path(root) / pattern.format(s)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, code_train=code[:, :N_TRAIN], code_val=code[:, N_TRAIN:N_TRAIN + N_VAL],
                     code_test=code[:, N_TRAIN + N_VAL:], ids_train=ids[:N_TRAIN],
                     ids_val=ids[N_TRAIN:N_TRAIN + N_VAL], ids_test=ids[N_TRAIN + N_VAL:])
    return ids


def fake_anatomy(points):
    """An anatomy block in score273's format, with each difference's held-out point and a +-.01 interval."""
    out = {"subjects": {"train": N_TRAIN, "heldout": N_NEW}, "measures": 12}
    for tb in P.TABLES:
        m = {x: {"seeds": 3, "all": {"point": 0.2, "lo": 0.19, "hi": 0.21},
                 "heldout": {"point": P.GATE_RA[tb] if x == "R" else 0.2, "lo": 0.19, "hi": 0.21}}
             for x in P.ANATOMY}
        diffs = {}
        for x, y in P.DIFFS:
            d = points.get((f"{x}-{y}", tb), 0.0)
            diffs[f"{x}-{y}"] = {"all": {"point": 0.0, "lo": -0.01, "hi": 0.01},
                                 "heldout": {"point": d, "lo": d - 0.01, "hi": d + 0.01}}
        out[tb] = {"readable": 10, "M": m, "seeds": {f"{x}_s{s}": {"all": 0.2, "heldout": 0.2} for x in P.ANATOMY
                                                       for s in P.SEEDS}, "diffs": diffs}
    return out


def finals_text(first=1.9, last=0.4):
    """finals.txt as job_s273_score.sh greps it: each H run's GPU, its step-50 and step-20,000 training lines and its
    evaluations; R's and E512's step lines (described)."""
    lines = []
    for s in P.SEEDS:
        run = P.H_RUN.format(s)
        lines += [f"{run}: gpu Tesla V100-SXM2-32GB, 32768 MiB",
                  f"{run}: step    50 global {first:.3f} 2.32s/step",
                  f"{run}: step 20000 global {last:.3f} 1.52s/step"]
        for t in (0, 10000, 20000):
            lines.append(f"{run}: step {t:5d} val top-1 0.950 (train 0.990) top-1@32 1.000 | GAP top-1 0.95 "
                         f"| held-out loss 0.300 | rank T1 54.2")
        lines.append(f"{P.R_RUN.format(s)}: step 20000 global 0.004 0.81s/step")
    return "\n".join(lines) + "\n"


def quiet(f, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*args, **kwargs)


class Words(unittest.TestCase):
    def test_rule_b(self):
        self.assertEqual(P.word_b(0.08), "less memorisation")
        self.assertEqual(P.word_b(0.0799), "no difference")
        self.assertEqual(P.word_b(-0.0799), "no difference")
        self.assertEqual(P.word_b(-0.08), "more memorisation")

    def test_rule_a(self):
        self.assertEqual(P.word_a({"point": -0.03, "lo": -0.05, "hi": -0.001}), "costs anatomy")
        self.assertEqual(P.word_a({"point": -0.03, "lo": -0.05, "hi": 0.001}), "unresolved")
        self.assertEqual(P.word_a({"point": 0.03, "lo": 0.001, "hi": 0.05}), "gains anatomy")
        self.assertEqual(P.word_a({"point": 0.03, "lo": -0.001, "hi": 0.05}), "unresolved")
        self.assertEqual(P.word_a({"point": 0.01, "lo": -0.02, "hi": 0.03}), "level")
        self.assertEqual(P.word_a({"point": 0.01, "lo": -0.02, "hi": 0.031}), "unresolved")

    def test_rule_s(self):
        self.assertEqual(P.word_s({"point": -0.03, "lo": -0.04, "hi": -0.02}), "agrees less")
        self.assertEqual(P.word_s({"point": -0.03, "lo": -0.04, "hi": 0.001}), "unresolved")
        self.assertEqual(P.word_s({"point": -0.0299, "lo": -0.04, "hi": 0.0}), "no different")
        self.assertEqual(P.word_s({"point": 0.03, "lo": 0.01, "hi": 0.05}), "agrees more")

    def test_reading(self):
        g, c, lv, u = "gains anatomy", "costs anatomy", "level", "unresolved"
        same, nd = "no difference", "no different"
        self.assertEqual(P.reading({"whole": g, "own": lv}, same, nd), ("better", []))
        self.assertEqual(P.reading({"whole": u, "own": g}, "less memorisation", "agrees more"), ("better", []))
        self.assertEqual(P.reading({"whole": g, "own": g}, "more memorisation", nd),
                         ("more anatomy, at a cost", ["memorisation (more)"]))
        self.assertEqual(P.reading({"whole": g, "own": lv}, "more memorisation", "agrees less"),
                         ("more anatomy, at a cost", ["memorisation (more)", "seed agreement (less)"]))
        self.assertEqual(P.reading({"whole": c, "own": lv}, same, nd), ("worse", []))
        self.assertEqual(P.reading({"whole": c, "own": u}, "less memorisation", "agrees more"), ("worse", []))
        self.assertEqual(P.reading({"whole": lv, "own": lv}, "more memorisation", "agrees less"), ("no better", []))
        self.assertEqual(P.reading({"whole": g, "own": c}, same, nd), ("unresolved", []))
        self.assertEqual(P.reading({"whole": lv, "own": u}, same, nd), ("unresolved", []))
        self.assertEqual(P.reading({"whole": u, "own": u}, same, nd), ("unresolved", []))

    def test_answers_are_the_notes(self):
        notes = " ".join((HERE / "NOTES.md").read_text().split())
        for r, answer in P.ANSWERS.items():
            self.assertIn(f"**{r}:**" if r != "unresolved" else "**unresolved:**", notes)
            self.assertIn(answer, notes)


class Plumbing(unittest.TestCase):
    def test_paths_are_the_earlier_stages_and_the_job(self):
        s267 = score267()
        self.assertEqual(P.CODES["R"], s267.CODES["R"])
        self.assertEqual(P.CODES["R_10k"], s267.CODES["R_10k"])
        self.assertEqual(P.CODES["E512"], s267.CODES["E512"])
        self.assertEqual(P.CODES["E512"], seeds260.WIDE["E512"])
        self.assertEqual(P.CODES["ae512"], seeds260.WIDE["ae512"])
        self.assertEqual(P.GATE_RM, {42: 0.273788, 1: 0.309993, 2: 0.304695})
        job = (HERE / "job_train.sh").read_text()
        self.assertIn("RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_cmapenc_scanonly_s$SEED", job)
        self.assertEqual(P.H_RUN.format(1), "adni_n4_96_codebatch_predict0_c512_20k_j3_cmapenc_scanonly_s1")
        self.assertIn("O=$A/stage273", job)
        for text in ('"$O/exports/$RUN.npz"', '"$O/exports_10k" "$f"', '"$O/exports_10k/${RUN}_step10k.npz"',
                     '"$O/curves/${ARM}_s$SEED.json"', "EXTRA=(--hybrid)"):
            self.assertIn(text, job)
        self.assertEqual(P.CODES["H"].format(2),
                         "stage273/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_cmapenc_scanonly_s2.npz")
        self.assertEqual(P.CODES["H_10k"].format(2),
                         "stage273/exports_10k/adni_n4_96_codebatch_predict0_c512_20k_j3_cmapenc_scanonly_s2_step10k.npz")

    def test_stage_267_values(self):
        """Gate R_R's values are stage 267's score.json (R's drops, its a in the R-E512 cell, its held-out M)."""
        sc = json.loads((HERE.parent / "stage267" / "score.json").read_text())
        for s, v in P.GATE_RM.items():
            self.assertAlmostEqual(sc["memorisation"]["R"][str(s)]["own"]["drop"], v, places=6)
        self.assertAlmostEqual(sc["agreement"]["cells"]["R-E512"]["C"]["kernel"]["a"]["median"], P.GATE_RS, places=6)
        for tb, v in P.GATE_RA.items():
            self.assertAlmostEqual(sc["anatomy"][tb]["M"]["R"]["heldout"]["point"], v, places=6)

    def test_side_names(self):
        """seed_stability splits a label at its first '_s': no side may hold one."""
        sides = set(P.CODES) | set(P.MEMORISED) | set(P.AGREEING) | set(P.ANATOMY)
        self.assertFalse([s for s in sides if "_s" in s])
        self.assertTrue(set(P.MEMORISED) <= set(P.CODES) and set(P.ANATOMY) <= set(P.CODES))

    def test_plan(self):
        labels = [f"{side}_s{s}" for side in P.AGREEING for s in P.SEEDS]
        plan = P.agreement_plan(labels)
        self.assertEqual(sorted(plan["H_s1"]), ["Hpc20_s2", "Hpc20_s42", "Rpc20_s1", "Rpc20_s2", "Rpc20_s42"])
        self.assertEqual(sorted(plan["R_s2"]), ["Hpc20_s1", "Hpc20_s2", "Hpc20_s42", "Rpc20_s1", "Rpc20_s42"])
        self.assertEqual(sorted(plan["E512_s42"]), ["E512pc20_s1", "E512pc20_s2"])
        fake = {(i, j): {"x": 1} for i, ts in plan.items() for j in ts}
        wp, _ = seeds260.within(fake, {})
        self.assertEqual(len(wp), 6 * len(P.AGREEING))
        self.assertTrue(all(P.side_of(i) == P.side_of(j) for i, j in wp))

    def test_gate_l(self):
        loaded = [f"{x}_s{s}" for x in ("H", "R") for s in P.SEEDS]
        gl = P.gate_l(score251.finals_of(finals_text()), loaded)
        self.assertEqual(sorted(gl), sorted(f"H_s{s}" for s in P.SEEDS))
        self.assertTrue(all(r["passes"] for r in gl.values()))
        self.assertEqual(gl["H_s1"]["gpu"], "Tesla V100-SXM2-32GB, 32768 MiB")
        self.assertEqual((gl["H_s2"]["first"], gl["H_s2"]["last"]), (1.9, 0.4))
        gl = P.gate_l(score251.finals_of(finals_text(1.9, 0.96)), loaded)
        self.assertFalse(any(r["passes"] for r in gl.values()))
        self.assertEqual(sorted(P.gate_l(score251.finals_of(finals_text()), ["H_s42"])), ["H_s42"])


class EndToEnd(unittest.TestCase):
    """The cluster's score (memorisation, agreement; a stand-in anatomy block) and the PC's rules on stand-in exports:
    E512 and R memorise, H barely; H gains anatomy on the whole table."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.root = root
        cls.ids = stand_in(root, np.random.default_rng(273), MEMORISE)
        cls.anatomy_codes = {}

        def anatomy(codes, a):
            cls.anatomy_codes = dict(codes)
            return fake_anatomy({("H-R", "whole"): 0.05})

        cls.score = root / "score.json"
        with mock.patch.object(P, "anatomy", anatomy):
            quiet(P.score, cls.score, SimpleNamespace(adni=str(root)))
        cls.sc = json.loads(cls.score.read_text())
        cls.finals = root / "finals.txt"
        cls.finals.write_text(finals_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def own_gates(self):
        mem, cells = self.sc["memorisation"], self.sc["agreement"]["cells"]
        own_rm = {s: mem["R"][str(s)]["own"]["drop"] for s in P.SEEDS}
        own_rs = cells["H-R"]["A"]["kernel"]["a"]["median"]
        return mock.patch.object(P, "GATE_RM", own_rm), mock.patch.object(P, "GATE_RS", own_rs)

    def rules(self, score=None, finals=None, **kw):
        rm, rs = self.own_gates()
        with rm, rs:
            return quiet(P.rules, score or self.score, finals or self.finals, **kw)

    def test_no_subject_id_in_the_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.rules(summary_path=Path(tmp) / "rules.txt", json_path=Path(tmp) / "rules.json")
            for text in (self.score.read_text(), (Path(tmp) / "rules.txt").read_text(),
                         (Path(tmp) / "rules.json").read_text()):
                self.assertFalse(re.search(r"\d{3}_S_\d{4}", text))

    def test_the_score_as_built(self):
        sc = self.sc
        self.assertEqual(sc["subjects"], {"train": N_TRAIN, "new": N_NEW})
        self.assertEqual(sc["missing"], [])
        self.assertEqual(set(sc["loaded"]), {f"{x}_s{s}" for x in P.CODES for s in P.SEEDS})
        self.assertEqual({P.side_of(k) for k in self.anatomy_codes}, set(P.ANATOMY))
        self.assertEqual(set(sc["memorisation"]), set(P.MEMORISED))
        self.assertEqual(set(sc["agreement"]["cells"]), {f"{x}-{y}" for x, y in P.CELLS})
        self.assertEqual(set(sc["agreement"]["cross"]), {f"{x}_to_{y}" for x, y in P.CROSS})
        mem = sc["memorisation"]
        self.assertGreater(P.median_drop(mem["R"]), P.median_drop(mem["H"]) + 0.08)
        self.assertLess(P.median_drop(mem["ae512"]), 0.1)

    def test_real_gates_stop_the_stand_in(self):
        v = quiet(P.rules, self.score, self.finals)
        self.assertEqual(v["answer"], "not read (a gate fails)")
        self.assertFalse(v["gates"]["R_M"])

    def test_rules_at_the_stand_in_own_gates(self):
        v = self.rules()
        g = v["gates"]
        self.assertTrue(g["R_M"] and g["R_S"] and g["R_A"] and g["A"])
        self.assertTrue(all(g["T"].values()))
        self.assertEqual(g["kept"], {"H": list(P.SEEDS), "R": list(P.SEEDS)})
        arm = v["arm"]
        self.assertEqual(arm["rule_b"], "less memorisation")
        self.assertEqual(arm["rule_a"], {"whole": "gains anatomy", "own": "level"})
        self.assertEqual(arm["reading"], "better" if arm["rule_s"] != "agrees less" else "more anatomy, at a cost")
        self.assertEqual(v["answer"], P.ANSWERS[arm["reading"]])

    def test_gate_r_s_falls_back_to_r_against_e512(self):
        sc = json.loads(self.score.read_text())
        del sc["agreement"]["cells"]["H-R"]
        g = P.gates(sc, score251.finals_of(finals_text()))
        self.assertEqual(g["R_S_value"], sc["agreement"]["cells"]["R-E512"]["C"]["kernel"]["a"]["median"])

    def test_gate_t_with_one_h_seed(self):
        sc = json.loads(self.score.read_text())
        sc["loaded"] = [k for k in sc["loaded"] if not (k.startswith("H_s") and not k.endswith("_s42"))]
        path = self.root / "score_one.json"
        path.write_text(json.dumps(sc))
        v = self.rules(score=path)
        self.assertFalse(v["gates"]["T"]["H"])
        self.assertEqual(v["answer"], "not read (a gate fails)")

    def test_gate_l_drops_a_seed(self):
        text = finals_text().replace(f"{P.H_RUN.format(2)}: step 20000 global 0.400",
                                     f"{P.H_RUN.format(2)}: step 20000 global 1.500")
        path = self.root / "finals_l.txt"
        path.write_text(text)
        v = self.rules(finals=path)
        self.assertEqual(v["gates"]["kept"]["H"], [42, 1])
        self.assertTrue(v["gates"]["T"]["H"])
        self.assertEqual(v["arm"]["seeds"], [42, 1])


if __name__ == "__main__":
    unittest.main()
