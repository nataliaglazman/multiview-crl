"""Tests for stage 266's scorer (score266.py). Torch-free; stand-in exports only (no ADNI data).

    cd out/burden_feasibility_20261102/causal/stage266 && \
        PYTHONPATH=.:../stage260:../stage222:../stage251 ~/miniconda3/envs/monai_env/bin/python -m unittest test_score266
"""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import score251
import score266 as P
import seeds260

N_TRAIN, N_NEW = 120, 60
UNITS = 48
HERE = Path(__file__).resolve().parent


def stand_in(root, rng, memorise=None, shared=8, noise=0.3):
    """Exports in the real format under root (the cluster's adni/ layout): one shared latent for every side, each seed a
    random mix of it plus noise, and, for the sides in ``memorise``, an own part that both views share for training
    people only. IDs are made-up strings shaped like ADNI's (checked never to reach the score)."""
    memorise = memorise or {}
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
            np.savez(path, code_train=code[:, :N_TRAIN], code_val=code[:, N_TRAIN:N_TRAIN + 40],
                     code_test=code[:, N_TRAIN + 40:], ids_train=ids[:N_TRAIN], ids_val=ids[N_TRAIN:N_TRAIN + 40],
                     ids_test=ids[N_TRAIN + 40:])
    return ids


def fake_anatomy(points):
    """An anatomy block in score266's format, with each difference's held-out point and a +-.01 interval."""
    out = {}
    for tb in P.TABLES:
        m = {x: {"seeds": 3, "all": {"point": 0.2, "lo": 0.19, "hi": 0.21},
                 "heldout": {"point": P.GATE_RA[tb] if x == "E512" else 0.2, "lo": 0.19, "hi": 0.21}}
             for x in P.ANATOMY}
        diffs = {f"{x}-{y}": {"all": {"point": 0.0, "lo": -0.01, "hi": 0.01},
                              "heldout": {"point": points.get((x, tb), 0.0), "lo": points.get((x, tb), 0.0) - 0.01,
                                          "hi": points.get((x, tb), 0.0) + 0.01}} for x, y in P.DIFFS}
        out[tb] = {"readable": 10, "M": m, "seeds": {f"{x}_s{s}": {"all": 0.2, "heldout": 0.2} for x in P.ANATOMY
                                                       for s in P.SEEDS}, "diffs": diffs}
    return out


def finals_text(first=1.9, last=0.4):
    lines = []
    for x in P.ARMS:
        for s in P.SEEDS:
            run = P.RUN_NAME[x].format(s)
            lines += [f"{run}: gpu Tesla V100-SXM2-32GB, 32768 MiB", f"{run}: step    50 global {first:.3f} 2.32s/step",
                      f"{run}: step 20000 global {last:.3f} 1.52s/step",
                      f"{run}: step 20000 val top-1 0.950 (train 0.990) top-1@32 1.000 | GAP top-1 0.95 | held-out loss "
                      f"0.300 | rank T1 54.2"]
    return "\n".join(lines) + "\n"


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
        self.assertEqual(P.word_a({"point": -0.02, "lo": -0.025, "hi": -0.015}), "unresolved")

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
        r = P.reading("not memorised", "less memorisation", {"whole": "unresolved", "own": "level"},
                      {"whole": -0.02, "own": 0.0}, "unresolved", -0.02)
        self.assertEqual(r, ("sufficient", []))  # unresolved but its point above -.03: not an open cost
        self.assertEqual(P.reading("partly", "less memorisation", level, zero, "no different", 0.0)[0],
                         "reduces it, not enough")
        self.assertEqual(P.reading("memorised", "no difference", level, zero, "no different", 0.0)[0], "no help")
        self.assertEqual(P.reading("memorised", "more memorisation", level, zero, "no different", 0.0)[0], "no help")

    def test_answer(self):
        self.assertEqual(P.answer({"EM": ("reduces it, not enough", []), "ES": ("sufficient", [])}),
                         "augmentation is sufficient")
        self.assertTrue(P.answer({"EM": ("no help", []), "ES": ("prevents memorisation, at a cost", ["x"])})
                        .startswith("augmentation can prevent memorisation"))
        self.assertEqual(P.answer({"EM": ("no help", []), "ES": ("reduces it, not enough", [])}),
                         "augmentation is not sufficient")


class Plumbing(unittest.TestCase):
    def test_paths_are_the_earlier_stages_and_the_job(self):
        self.assertEqual(P.CODES["E512"], seeds260.WIDE["E512"])
        self.assertEqual(P.CODES["E512"], score251.RUNS["E512"])
        self.assertEqual(P.CODES["E512_10k"], score251.RUNS["E512_10k"])
        self.assertEqual(P.CODES["ae512"], seeds260.WIDE["ae512"])
        job = (HERE / "job_train.sh").read_text()
        tags = dict(re.findall(r"^\s+([MS])\) EXTRA=\(.*?\); TAG=(\w+) ;;$", job, flags=re.M))
        self.assertEqual(tags, {"M": "augmod", "S": "augstr"})
        self.assertIn("RUN=adni_n4_96_codebatch_predict0_c512_20k_aeenc_${TAG}_s$SEED", job)
        self.assertEqual(P.RUN_NAME["EM"].format(1), "adni_n4_96_codebatch_predict0_c512_20k_aeenc_augmod_s1")
        moves = {arm: re.search(r"--jitter (\d+) --rotate (\d+)", flags)
                 for arm, flags in re.findall(r"^\s+([MS])\) EXTRA=\((.*?)\);", job, flags=re.M)}
        self.assertEqual({a: (int(m[1]), int(m[2])) for a, m in moves.items()}, {"M": P.MOVES["EM"], "S": P.MOVES["ES"]})

    def test_plan(self):
        labels = [f"{side}_s{s}" for side in P.AGREEING for s in P.SEEDS]
        plan = P.agreement_plan(labels)
        self.assertEqual(sorted(plan["EM_s1"]), ["E512pc20_s1", "E512pc20_s2", "E512pc20_s42", "EMpc20_s2", "EMpc20_s42"])
        self.assertEqual(sorted(plan["E512_s42"]), ["E512pc20_s1", "E512pc20_s2", "EMpc20_s1", "EMpc20_s2", "EMpc20_s42",
                                                    "ESpc20_s1", "ESpc20_s2", "ESpc20_s42"])
        fake = {(i, j): {"x": 1} for i, ts in plan.items() for j in ts}
        wp, _ = seeds260.within(fake, {})
        self.assertEqual(len(wp), 6 * len(P.AGREEING))
        self.assertTrue(all(P.side_of(i) == P.side_of(j) for i, j in wp))

    def test_gate_l(self):
        finals = score251.finals_of(finals_text())
        loaded = [f"{x}_s{s}" for x in P.ARMS for s in P.SEEDS]
        gl = P.gate_l(finals, loaded)
        self.assertTrue(all(r["passes"] for r in gl.values()))
        self.assertEqual(gl["EM_s42"]["gpu"], "Tesla V100-SXM2-32GB, 32768 MiB")
        gl = P.gate_l(score251.finals_of(finals_text(1.9, 0.96)), loaded)
        self.assertFalse(any(r["passes"] for r in gl.values()))


class EndToEnd(unittest.TestCase):
    """The cluster's score (memorisation and agreement; the anatomy readout needs FreeSurfer and is stage 251's
    calls) and the PC's rules on stand-in exports: the arms memorise less than E512 by construction."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.ids = stand_in(root, np.random.default_rng(266),
                           memorise={"E512": 1.2, "E512_10k": 1.2, "EM": 0.05, "EM_10k": 0.05})
        found = P.paths(root)
        codes, _, (n_train, n_new) = seeds260.load({k: p for k, p in found.items() if p.exists()})
        cls.n = (n_train, n_new)
        sc = {"loaded": sorted(codes), "missing": [], "subjects": {"train": n_train, "new": n_new},
              "units": {k: UNITS for k in codes}}
        sc["memorisation"] = P.memorised(codes, n_train)
        sc["agreement"], sc["pairs"] = P.agreement(codes, n_train)
        sc["anatomy"] = fake_anatomy({("EM", "whole"): -0.005, ("ES", "whole"): -0.06})
        cls.sc = sc
        cls.score = root / "score.json"
        cls.score.write_text(json.dumps(sc))
        cls.finals = root / "finals.txt"
        cls.finals.write_text(finals_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_no_subject_id_in_the_score(self):
        text = self.score.read_text()
        self.assertFalse(re.search(r"\d{3}_S_\d{4}", text))

    def test_memorisation_as_built(self):
        mem = self.sc["memorisation"]
        self.assertEqual(set(mem), set(P.MEMORISED))
        self.assertGreater(P.median_drop(mem["E512"]), P.median_drop(mem["EM"]) + 0.08)
        self.assertLess(P.median_drop(mem["ES"]), 0.1)

    def test_real_gates_stop_the_stand_in(self):
        v = P.rules(self.score, self.finals)
        self.assertEqual(v["answer"], "not read (a gate fails)")
        self.assertFalse(v["gates"]["R_M"])

    def test_rules_at_the_stand_in_own_gates(self):
        mem, cells = self.sc["memorisation"], self.sc["agreement"]["cells"]
        own_rm = {s: mem["E512"][str(s)]["own"]["drop"] for s in P.SEEDS}
        own_rs = cells["EM-E512"]["A"]["kernel"]["a"]["median"]
        with mock.patch.object(P, "GATE_RM", own_rm), mock.patch.object(P, "GATE_RS", own_rs):
            v = P.rules(self.score, self.finals)
        self.assertTrue(v["gates"]["R_M"] and v["gates"]["R_S"] and v["gates"]["R_A"])
        self.assertEqual(v["arms"]["EM"]["rule_b"], "less memorisation")
        self.assertEqual(v["arms"]["ES"]["rule_a"]["whole"], "costs anatomy")
        self.assertEqual(v["arms"]["EM"]["rule_a"]["whole"], "level")
        if v["arms"]["ES"]["rule_m"] == "not memorised":
            self.assertEqual(v["arms"]["ES"]["reading"], "prevents memorisation, at a cost")
        self.assertIn(v["answer"], ("augmentation is sufficient", "augmentation is not sufficient",
                                    "augmentation can prevent memorisation, at a cost (named per arm)"))

    def test_gate_t_with_one_seed(self):
        sc = json.loads(self.score.read_text())
        sc["loaded"] = [k for k in sc["loaded"] if not (k.startswith("ES_s") and not k.endswith("_s42"))]
        path = Path(self.tmp.name) / "score_one.json"
        path.write_text(json.dumps(sc))
        mem, cells = self.sc["memorisation"], self.sc["agreement"]["cells"]
        own_rm = {s: mem["E512"][str(s)]["own"]["drop"] for s in P.SEEDS}
        own_rs = cells["EM-E512"]["A"]["kernel"]["a"]["median"]
        with mock.patch.object(P, "GATE_RM", own_rm), mock.patch.object(P, "GATE_RS", own_rs):
            v = P.rules(path, self.finals)
        self.assertFalse(v["gates"]["T"]["ES"])
        self.assertNotIn("ES", v["arms"])
        self.assertIn("EM", v["arms"])


if __name__ == "__main__":
    unittest.main()
