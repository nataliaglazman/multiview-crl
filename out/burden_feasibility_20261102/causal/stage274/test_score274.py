"""Tests for stage 274's scorer (score274.py). Torch-free; stand-in exports only (no ADNI data).

    cd out/burden_feasibility_20261102/causal/stage274 && \
        PYTHONPATH=.:../stage260:../stage222:../stage251 ~/miniconda3/envs/monai_env/bin/python -m unittest test_score274

Stage 267's test_score267.py, adapted: the cluster's score() runs end to end on stand-in exports (the anatomy readout
needs FreeSurfer, so it is replaced by a stand-in block in its format).
"""

import contextlib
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
import score274 as P
import seeds260

N_TRAIN, N_VAL, N_TEST = 120, 40, 20
N_NEW = N_VAL + N_TEST
UNITS = 48
HERE = Path(__file__).resolve().parent
WEAK, STRONG = 0.05, 1.2
MEMORISE = {"E512": STRONG, "R": STRONG, "R_10k": STRONG, "G": WEAK, "G_10k": WEAK, "S": STRONG, "S_10k": STRONG}


def stand_in(root, rng, memorise, shared=8, noise=0.3):
    """Exports in the real format under root (the cluster's adni/ layout): one shared latent for every side, each seed a
    random mix of it plus noise, and, for the sides in ``memorise``, an own part that both views share for training
    people only. IDs are made-up strings shaped like ADNI's (checked never to reach the score)."""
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
    """An anatomy block in score274's format: E512's and R's held-out M at their gate values, each difference's held-out
    point from ``points`` with a +-.01 interval."""
    out = {"subjects": {"train": N_TRAIN, "heldout": N_NEW}, "measures": 12}
    for tb in P.TABLES:
        held = {"E512": P.GATE_RA[tb], "R": P.GATE_RR_M[tb]}
        m = {x: {"seeds": 3, "all": {"point": 0.2, "lo": 0.19, "hi": 0.21},
                 "heldout": {"point": held.get(x, 0.25), "lo": 0.19, "hi": 0.21}} for x in P.ANATOMY}
        diffs = {}
        for x, y in P.DIFFS:
            d = points.get((x, tb), 0.0)
            diffs[f"{x}-{y}"] = {"all": {"point": 0.0, "lo": -0.01, "hi": 0.01},
                                 "heldout": {"point": d, "lo": d - 0.01, "hi": d + 0.01}}
        out[tb] = {"readable": 10, "M": m, "seeds": {f"{x}_s{s}": {"all": 0.2, "heldout": 0.2} for x in P.ANATOMY
                                                       for s in P.SEEDS}, "diffs": diffs}
    return out


def finals_text(first=1.9, last=0.4):
    """finals.txt as job_s274_score.sh greps it: each arm run's GPU and its step-50 and step-20,000 training lines."""
    lines = []
    for x in P.ARMS + ("R",):
        for s in P.SEEDS:
            run = P.RUN_NAME[x].format(s)
            lines += [f"{run}: gpu Tesla V100-SXM2-32GB, 32768 MiB",
                      f"{run}: step    50 global {first:.3f} 2.32s/step",
                      f"{run}: step 20000 global {last:.3f} 1.52s/step"]
            for t in (0, 10000, 20000):
                lines.append(f"{run}: step {t:5d} val top-1 0.950 (train 0.990) top-1@32 1.000 | GAP top-1 0.95 "
                             f"| held-out loss 0.300 | rank T1 54.2")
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
        self.assertEqual(P.word_a({"point": 0.01, "lo": -0.02, "hi": 0.03}), "level")
        self.assertEqual(P.word_a({"point": 0.01, "lo": -0.02, "hi": 0.031}), "unresolved")

    def test_rule_s(self):
        self.assertEqual(P.word_s({"point": -0.03, "lo": -0.04, "hi": -0.02}), "agrees less")
        self.assertEqual(P.word_s({"point": -0.03, "lo": -0.04, "hi": 0.001}), "unresolved")
        self.assertEqual(P.word_s({"point": -0.0299, "lo": -0.04, "hi": 0.0}), "no different")
        self.assertEqual(P.word_s({"point": 0.03, "lo": 0.01, "hi": 0.05}), "agrees more")

    def test_reading(self):
        level = {"whole": "level", "own": "level"}
        zero = {"whole": 0.0, "own": 0.0}
        self.assertEqual(P.reading("not memorised", "less memorisation", level, zero, "no different", 0.0),
                         ("sufficient", []))
        r = P.reading("not memorised", "less memorisation", {"whole": "costs anatomy", "own": "level"},
                      {"whole": -0.05, "own": 0.0}, "agrees less", -0.05)
        self.assertEqual(r, ("prevents memorisation, at a cost", ["anatomy (whole)", "seed agreement"]))
        r = P.reading("not memorised", "less memorisation", {"whole": "unresolved", "own": "level"},
                      {"whole": -0.04, "own": 0.0}, "no different", 0.0)
        self.assertEqual(r, ("prevents memorisation, cost unresolved", ["anatomy (whole)"]))
        self.assertEqual(P.reading("partly", "less memorisation", level, zero, "no different", 0.0)[0],
                         "reduces it, not enough")
        self.assertEqual(P.reading("memorised", "no difference", level, zero, "no different", 0.0)[0], "no help")
        self.assertEqual(P.reading("memorised", "more memorisation", level, zero, "no different", 0.0)[0], "no help")

    def test_answers_are_the_notes(self):
        self.assertEqual(P.lever_answer("G", "sufficient"), "averaging to a coarser grid is sufficient")
        self.assertEqual(P.lever_answer("G", "prevents memorisation, at a cost"),
                         "averaging to a coarser grid prevents it, at a cost")
        self.assertEqual(P.lever_answer("S", "reduces it, not enough"),
                         "sharing the readout across positions reduces it, not enough")
        self.assertEqual(P.lever_answer("S", "no help"), "sharing the readout across positions is no help")
        notes = " ".join((HERE / "NOTES.md").read_text().split())
        for words in ("averaging to a coarser grid is sufficient / prevents it, at a cost / prevents it, cost "
                      "unresolved / reduces it, not enough / is no help", "sharing the readout across positions …"):
            self.assertIn(words, notes)


class Plumbing(unittest.TestCase):
    def test_paths_are_the_earlier_stages_and_the_job(self):
        self.assertEqual(P.CODES["E512"], seeds260.WIDE["E512"])
        self.assertEqual(P.CODES["E512"], score251.RUNS["E512"])
        self.assertEqual(P.CODES["ae512"], seeds260.WIDE["ae512"])
        s267 = (HERE.parent / "stage267" / "score267.py").read_text()
        self.assertIn('"stage267/exports/{RUN_NAME[x]}.npz" for x in ("V", "W", "R")', s267)
        self.assertEqual(P.CODES["R"].format(1), "stage267/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s1.npz")
        self.assertEqual(P.CODES["R_10k"].format(1),
                         "stage267/exports_10k/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s1_step10k.npz")
        job = (HERE / "job_train.sh").read_text()
        arms = {m[0]: (m[1], m[2]) for m in re.findall(r"^\s+([GS])\) EXTRA=\((.*?)\); TAG=(\w+);", job, flags=re.M)}
        self.assertEqual({x: t for x, (_, t) in arms.items()}, {x: P.TAGS[x] for x in P.ARMS})
        self.assertEqual({x: e for x, (e, _) in arms.items()},
                         {"G": "--cut-residual --readout grid3", "S": "--cut-residual --readout shared"})
        self.assertIn("RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_${TAG}_s$SEED", job)
        self.assertIn("O=$A/stage274", job)
        for x in P.ARMS:
            self.assertTrue(P.CODES[x].startswith("stage274/exports/"))
            self.assertTrue(P.CODES[f"{x}_10k"].startswith("stage274/exports_10k/"))
        for text in ('"$O/exports/$RUN.npz"', '"$O/exports_10k/${RUN}_step10k.npz"'):
            self.assertIn(text, job)

    def test_side_names(self):
        """seed_stability splits a label at its first '_s': no side may hold one."""
        sides = set(P.CODES) | set(P.MEMORISED) | set(P.AGREEING) | set(P.ANATOMY)
        self.assertFalse([s for s in sides if "_s" in s])

    def test_plan(self):
        labels = [f"{side}_s{s}" for side in P.AGREEING for s in P.SEEDS]
        plan = P.agreement_plan(labels)
        self.assertEqual(sorted(plan["G_s1"]), ["Gpc20_s2", "Gpc20_s42", "Rpc20_s1", "Rpc20_s2", "Rpc20_s42"])
        self.assertEqual(len(plan["R_s42"]), 2 + 2 * 3)  # its own side, then G and S
        self.assertEqual(sorted(plan["E512_s2"]), ["E512pc20_s1", "E512pc20_s42"])
        fake = {(i, j): {"x": 1} for i, ts in plan.items() for j in ts}
        wp, _ = seeds260.within(fake, {})
        self.assertEqual(len(wp), 6 * len(P.AGREEING))
        self.assertTrue(all(P.side_of(i) == P.side_of(j) for i, j in wp))

    def test_gate_l(self):
        loaded = [f"{x}_s{s}" for x in ("G", "S", "R") for s in P.SEEDS]
        gl = P.gate_l(score251.finals_of(finals_text()), loaded)
        self.assertEqual(sorted(gl), sorted(f"{x}_s{s}" for x in P.ARMS for s in P.SEEDS))
        self.assertTrue(all(r["passes"] for r in gl.values()))
        self.assertEqual(gl["S_s1"]["gpu"], "Tesla V100-SXM2-32GB, 32768 MiB")
        gl = P.gate_l(score251.finals_of(finals_text(1.9, 0.96)), loaded)
        self.assertFalse(any(r["passes"] for r in gl.values()))
        gl = P.gate_l(score251.finals_of(finals_text()), [k for k in loaded if not k.startswith("G_")])
        self.assertFalse([k for k in gl if k.startswith("G_")])


class EndToEnd(unittest.TestCase):
    """The cluster's score (memorisation, agreement; a stand-in anatomy block) and the PC's rules on stand-in exports:
    E512, R and S memorise, G barely; S with an anatomy cost on the whole table."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.root = root
        cls.ids = stand_in(root, np.random.default_rng(274), MEMORISE)
        cls.anatomy_codes = {}

        def anatomy(codes, a):
            cls.anatomy_codes = dict(codes)
            return fake_anatomy({("S", "whole"): -0.06})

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
        """The real gate values are ADNI's; the stand-in's own values let the rules be read."""
        mem, cells = self.sc["memorisation"], self.sc["agreement"]["cells"]
        return (mock.patch.object(P, "GATE_RM", {s: mem["E512"][str(s)]["own"]["drop"] for s in P.SEEDS}),
                mock.patch.object(P, "GATE_RS", cells["R-E512"]["A"]["kernel"]["a"]["median"]),
                mock.patch.object(P, "GATE_RR_DROPS", {s: mem["R"][str(s)]["own"]["drop"] for s in P.SEEDS}),
                mock.patch.object(P, "GATE_RR_A", cells["R-E512"]["C"]["kernel"]["a"]["median"]))

    def rules(self, score=None, finals=None, **kw):
        a, b, c, d = self.own_gates()
        with a, b, c, d:
            return quiet(P.rules, score or self.score, finals or self.finals, **kw)

    def test_no_subject_id_in_the_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.rules(summary_path=Path(tmp) / "rules.txt", json_path=Path(tmp) / "rules.json")
            for text in (self.score.read_text(), (Path(tmp) / "rules.txt").read_text(),
                         (Path(tmp) / "rules.json").read_text()):
                self.assertFalse(re.search(r"\d{3}_S_\d{4}", text))

    def test_the_score_loads_every_side(self):
        sc = self.sc
        self.assertEqual(sc["subjects"], {"train": N_TRAIN, "new": N_NEW, "val": N_VAL})
        self.assertEqual(sc["missing"], [])
        self.assertEqual(sorted(sc["loaded"]), sorted(f"{x}_s{s}" for x in P.CODES for s in P.SEEDS))
        self.assertEqual({P.side_of(k) for k in self.anatomy_codes}, set(P.ANATOMY))
        self.assertTrue(self.anatomy_codes["R_s1"].endswith("stage267/exports/"
                                                            "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s1.npz"))
        self.assertEqual(set(sc["agreement"]["cells"]), {"G-R", "S-R", "R-E512"})

    def test_memorisation_as_built(self):
        mem = self.sc["memorisation"]
        self.assertEqual(set(mem), set(P.MEMORISED))
        self.assertEqual(set(self.sc["memorisation_test"]), set(P.TEST_ONLY))
        self.assertGreater(P.median_drop(mem["R"]), P.median_drop(mem["G"]) + 0.08)
        self.assertLess(P.median_drop(mem["ae512"]), 0.1)

    def test_real_gates_stop_the_stand_in(self):
        v = quiet(P.rules, self.score, self.finals)
        self.assertEqual(v["answers"], {x: "not read (a gate fails)" for x in P.ARMS})
        self.assertFalse(v["gates"]["R_M"] or v["gates"]["R_R"])

    def test_gate_rr_alone_stops_the_reading(self):
        a, b, c, d = self.own_gates()
        with a, b, c, mock.patch.object(P, "GATE_RR_A", 0.5):
            v = quiet(P.rules, self.score, self.finals)
        self.assertTrue(v["gates"]["R_M"] and v["gates"]["R_S"] and v["gates"]["R_A"])
        self.assertFalse(v["gates"]["R_R"])
        self.assertEqual(v["answers"], {x: "not read (a gate fails)" for x in P.ARMS})

    def test_rules_at_the_stand_in_own_gates(self):
        v = self.rules()
        g = v["gates"]
        self.assertTrue(g["R_M"] and g["R_S"] and g["R_A"] and g["R_R"] and g["A"])
        self.assertTrue(all(g["T"].values()))
        arms = v["arms"]
        self.assertEqual({x: arms[x]["reference"] for x in P.ARMS}, {"G": "R", "S": "R"})
        self.assertEqual(arms["G"]["rule_b"], "less memorisation")
        self.assertEqual(arms["G"]["rule_a"], {"whole": "level", "own": "level"})
        self.assertTrue(v["answers"]["G"].startswith("averaging to a coarser grid "))
        self.assertNotEqual(v["answers"]["G"], "averaging to a coarser grid is no help")
        self.assertEqual(arms["S"]["rule_b"], "no difference")
        self.assertEqual(arms["S"]["rule_a"]["whole"], "costs anatomy")
        self.assertEqual(arms["S"]["named"], ["anatomy (whole)"])
        self.assertEqual(v["answers"]["S"], "sharing the readout across positions is no help")

    def test_gate_l_failure_drops_a_seed(self):
        finals = self.root / "finals_l.txt"
        text = finals_text().replace(f"{P.RUN_NAME['G'].format(42)}: step 20000 global 0.400",
                                     f"{P.RUN_NAME['G'].format(42)}: step 20000 global 1.800")
        finals.write_text(text)
        v = self.rules(finals=finals)
        self.assertFalse(v["gates"]["L"]["G_s42"]["passes"])
        self.assertEqual(v["arms"]["G"]["seeds"], [1, 2])

    def test_gate_t_with_one_seed(self):
        sc = json.loads(self.score.read_text())
        sc["loaded"] = [k for k in sc["loaded"] if not (k.startswith("S_s") and not k.endswith("_s42"))]
        path = self.root / "score_one.json"
        path.write_text(json.dumps(sc))
        v = self.rules(path)
        self.assertFalse(v["gates"]["T"]["S"])
        self.assertNotIn("S", v["arms"])
        self.assertEqual(v["answers"]["S"], "not read (gate T)")
        self.assertIn("G", v["arms"])


if __name__ == "__main__":
    unittest.main()
