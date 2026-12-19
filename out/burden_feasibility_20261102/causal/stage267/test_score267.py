"""Tests for stage 267's scorer (score267.py). Torch-free; stand-in exports only (no ADNI data).

    cd out/burden_feasibility_20261102/causal/stage267 && \
        PYTHONPATH=.:../stage260:../stage222:../stage251 ~/miniconda3/envs/monai_env/bin/python -m unittest test_score267

Stage 266's test_score266.py, adapted: the cluster's score() runs end to end on stand-in exports and validation curves
(the anatomy readout needs FreeSurfer, so it is replaced by a stand-in block in its format).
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
import score267 as P
import seeds260

N_TRAIN, N_VAL, N_TEST = 120, 40, 20
N_NEW = N_VAL + N_TEST
UNITS = 48
HERE = Path(__file__).resolve().parent
STOPS = {42: 4000, 1: 2000, 2: 6000}  # the stand-in's stopping points
WEAK = 0.05
STRONG = 1.2
MEMORISE = {"E512": STRONG, "E512_10k": STRONG, "V": WEAK, "W": STRONG, "R": STRONG,
            **{P.KSIDE[t]: (WEAK if t <= 6000 else STRONG) for t in P.CKPT_STEPS}}


def stand_in(root, rng, memorise, shared=8, noise=0.3):
    """Exports in the real format under root (the cluster's adni/ layout): one shared latent for every side, each seed a
    random mix of it plus noise, and, for the sides in ``memorise``, an own part that both views share for training
    people only. K's final export too. IDs are made-up strings shaped like ADNI's (checked never to reach the score)."""
    z = rng.normal(size=(N_TRAIN + N_NEW, shared))
    ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(N_TRAIN + N_NEW)])
    files = {**P.CODES, "K_final": P.K_FINAL}
    for side, pattern in files.items():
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


def curve_of(stop, lowest=0.08, slope=0.004):
    """A validation curve in job_train.sh's format, lowest at ``stop`` (None: falling to step 20,000)."""
    rows = [{"step": 0, "heldout_loss": 1.8123, "top1": 0.05, "train_top1": 0.05, "subjects": N_VAL}]
    for t in P.CKPT_STEPS:
        loss = lowest + slope * (20000 - t) / 1000 if stop is None else lowest + slope * abs(t - stop) / 1000 + 0.0003
        rows.append({"step": t, "heldout_loss": round(loss, 4), "top1": 0.95, "train_top1": 0.99, "subjects": N_VAL})
    return rows


def write_curves(root, curves):
    for s, curve in curves.items():
        path = Path(root) / P.CURVE.format(s)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"run": P.RUN_NAME["K"].format(s), "curve": curve}))


def fake_anatomy(points):
    """An anatomy block in score267's format, with each difference's held-out point and a +-.01 interval."""
    out = {"subjects": {"train": N_TRAIN, "heldout": N_NEW}, "measures": 12}
    for tb in P.TABLES:
        m = {x: {"seeds": 3, "all": {"point": 0.2, "lo": 0.19, "hi": 0.21},
                 "heldout": {"point": P.GATE_RA[tb] if x == "E512" else 0.2, "lo": 0.19, "hi": 0.21}}
             for x in P.ANATOMY}
        diffs = {}
        for x, y in P.DIFFS:
            d = points.get((x, tb), 0.0)
            diffs[f"{x}-{y}"] = {"all": {"point": 0.0, "lo": -0.01, "hi": 0.01},
                                 "heldout": {"point": d, "lo": d - 0.01, "hi": d + 0.01}}
        out[tb] = {"readable": 10, "M": m, "seeds": {f"{x}_s{s}": {"all": 0.2, "heldout": 0.2} for x in P.ANATOMY
                                                       for s in P.SEEDS}, "diffs": diffs}
    return out


def finals_text(curves, first=1.9, last=0.4):
    """finals.txt as job_s267_score.sh greps it: each run's GPU, its step-50 and step-20,000 training lines (V's with
    VICReg's terms), and its evaluations (K: every 1,000 steps, the held-out loss as the trainer prints it)."""
    lines = []
    for x in P.ARMS:
        for s in P.SEEDS:
            run = P.RUN_NAME[x].format(s)
            vic = "vicreg 23.710 inv 0.032 var 0.900 cov 0.421 " if x == "V" else ""
            lines += [f"{run}: gpu Tesla V100-SXM2-32GB, 32768 MiB",
                      f"{run}: step    50 {vic}global {first:.3f} 2.32s/step",
                      f"{run}: step 20000 {vic}global {last:.3f} 1.52s/step"]
            evals = curves[s] if x == "K" else [{"step": t, "heldout_loss": 0.3} for t in (0, 10000, 20000)]
            for r in evals:
                lines.append(f"{run}: step {r['step']:5d} val top-1 0.950 (train 0.990) top-1@32 1.000 | GAP top-1 0.95 "
                             f"| held-out loss {r['heldout_loss']:.3f} | rank T1 54.2")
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

    def test_lever_answers(self):
        """The answers in NOTES.md, each lever and reading."""
        v = {r: P.lever_answer("V", r, b) for r, b in (("sufficient", "less memorisation"),
                                                         ("prevents memorisation, at a cost", "less memorisation"),
                                                         ("prevents memorisation, cost unresolved", "less memorisation"),
                                                         ("reduces it, not enough", "less memorisation"))}
        self.assertEqual(set(v.values()) - {"pushing people apart drives the memorisation"},
                         {"pushing people apart drives part of it"})
        self.assertEqual(v["reduces it, not enough"], "pushing people apart drives part of it")
        self.assertEqual(P.lever_answer("V", "no help", "no difference"), "pushing people apart is not what drives it")
        self.assertEqual(P.lever_answer("V", "no help", "more memorisation"),
                         "the negative-free objective memorises more")
        self.assertEqual(P.lever_answer("K", "sufficient", "less memorisation"), "early stopping is sufficient")
        self.assertEqual(P.lever_answer("K", "prevents memorisation, at a cost", "less memorisation"),
                         "early stopping prevents it, at a cost")
        self.assertEqual(P.lever_answer("W", "reduces it, not enough", "less memorisation"),
                         "sharing the encoder reduces it, not enough")
        self.assertEqual(P.lever_answer("R", "no help", "more memorisation"), "removing the residual is no help")
        notes = (HERE / "NOTES.md").read_text()
        for words in ("pushing people apart drives the memorisation", "drives part of it", "is not what drives it",
                      "the negative-free objective memorises more", "early stopping", "sharing the encoder",
                      "removing the residual", "does not stop early"):
            self.assertIn(words, notes)


class Stopping(unittest.TestCase):
    def test_the_rule(self):
        self.assertEqual(P.stopping_point(curve_of(4000)), 4000)
        self.assertEqual(P.stopping_point(curve_of(None)), 20000)
        c = curve_of(4000)
        c[0]["heldout_loss"] = 0.0001  # step 0 is never a stopping point
        self.assertEqual(P.stopping_point(c), 4000)
        c = curve_of(4000)
        c[8]["heldout_loss"] = c[4]["heldout_loss"]  # a tie at 4,000 and 8,000: the earlier
        self.assertEqual(P.stopping_point(c), 4000)
        c[2]["heldout_loss"] = c[4]["heldout_loss"]  # and at 2,000
        self.assertEqual(P.stopping_point(c), 2000)
        self.assertIsNone(P.stopping_point([curve_of(4000)[0]]))

    def test_complete(self):
        self.assertTrue(P.complete(curve_of(4000)))
        self.assertFalse(P.complete(curve_of(4000)[:-1]))
        c = curve_of(4000)
        c[5]["heldout_loss"] = float("nan")
        self.assertFalse(P.complete(c))
        c = curve_of(4000) + [{"step": 500, "heldout_loss": 0.1}]
        self.assertFalse(P.complete(c))
        self.assertEqual(P.stops_of({42: curve_of(4000), 1: curve_of(2000)[:-1]}), {42: 4000})

    def test_paths(self):
        root = Path("/stand/in")
        found = P.paths(root, {42: 4000, 2: 20000})
        self.assertEqual(found["Kstop_s42"], root / P.CODES["K4k"].format(42))
        self.assertEqual(found["Kstop_s2"], root / P.CODES["K20k"].format(2))
        self.assertNotIn("Kstop_s1", found)
        self.assertEqual(found["K4k_s42"].name, "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_ckpt1k_s42_step4k.npz")


class Plumbing(unittest.TestCase):
    def test_paths_are_the_earlier_stages_and_the_job(self):
        self.assertEqual(P.CODES["E512"], seeds260.WIDE["E512"])
        self.assertEqual(P.CODES["E512"], score251.RUNS["E512"])
        self.assertEqual(P.CODES["E512_10k"], score251.RUNS["E512_10k"])
        self.assertEqual(P.CODES["ae512"], seeds260.WIDE["ae512"])
        job = (HERE / "job_train.sh").read_text()
        arms = {m[0]: (m[1], m[2]) for m in re.findall(r"^\s+([VKWR])\) EXTRA=\((.*?)\); TAG=(\w+);", job, flags=re.M)}
        self.assertEqual({x: t for x, (_, t) in arms.items()}, P.TAGS)
        self.assertEqual({x: e for x, (e, _) in arms.items()},
                         {"V": "--residual --vicreg", "K": "--residual", "W": "--residual --shared-encoder",
                          "R": "--cut-residual"})
        self.assertIn("RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_${TAG}_s$SEED", job)
        self.assertEqual(P.RUN_NAME["K"].format(1), "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_ckpt1k_s1")
        self.assertIn("O=$A/stage267", job)
        for text in ('"$O/exports/$RUN.npz"', 'checkpoint "$step" "$O/exports_ckpt"', 'checkpoint 10000 "$O/exports_10k"',
                     '"$2/${RUN}_step${k}k.npz"', '"$O/curves/${ARM}_s$SEED.json"', "for step in $(seq 1000 1000 20000)"):
            self.assertIn(text, job)
        self.assertEqual(P.K_FINAL.format(2), "stage267/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_ckpt1k_s2.npz")
        self.assertEqual(P.CURVE.format(2), "stage267/curves/K_s2.json")

    def test_side_names(self):
        """seed_stability splits a label at its first '_s': no side may hold one."""
        sides = set(P.CODES) | {P.KSTOP} | set(P.MEMORISED) | set(P.AGREEING) | set(P.ANATOMY)
        self.assertFalse([s for s in sides if "_s" in s])
        self.assertEqual(len(P.TRAJ), 20)
        self.assertEqual(P.K20, "K20k")

    def test_plan(self):
        labels = [f"{side}_s{s}" for side in P.AGREEING for s in P.SEEDS]
        plan = P.agreement_plan(labels)
        self.assertEqual(sorted(plan["V_s1"]), ["E512pc20_s1", "E512pc20_s2", "E512pc20_s42", "Vpc20_s2", "Vpc20_s42"])
        self.assertEqual(sorted(plan["Kstop_s2"]), ["Kstoppc20_s1", "Kstoppc20_s42"])
        self.assertEqual(sorted(plan["K3k_s2"]), ["K3kpc20_s1", "K3kpc20_s42"])
        self.assertEqual(len(plan["E512_s42"]), 2 + 4 * 3)  # its own side, then V, W, R and K20k
        fake = {(i, j): {"x": 1} for i, ts in plan.items() for j in ts}
        wp, _ = seeds260.within(fake, {})
        self.assertEqual(len(wp), 6 * len(P.AGREEING))
        self.assertTrue(all(P.side_of(i) == P.side_of(j) for i, j in wp))

    def test_gate_l(self):
        curves = {s: curve_of(STOPS[s]) for s in P.SEEDS}
        loaded = [f"{x}_s{s}" for x in ("V", "W", "R", "K20k") for s in P.SEEDS]
        gl = P.gate_l(score251.finals_of(finals_text(curves)), loaded)
        self.assertEqual(sorted(gl), sorted(f"{x}_s{s}" for x in P.ARMS for s in P.SEEDS))
        self.assertTrue(all(r["passes"] for r in gl.values()))
        self.assertEqual(gl["V_s42"]["first"], 1.9)  # V: the InfoNCE logged without gradient, not VICReg's 23.71
        self.assertEqual(gl["K_s1"]["gpu"], "Tesla V100-SXM2-32GB, 32768 MiB")
        gl = P.gate_l(score251.finals_of(finals_text(curves, 1.9, 0.96)), loaded)
        self.assertFalse(any(r["passes"] for r in gl.values()))
        gl = P.gate_l(score251.finals_of(finals_text(curves)), [k for k in loaded if not k.startswith("K20k")])
        self.assertFalse([k for k in gl if k.startswith("K_")])

    def test_gate_p(self):
        curves = {s: curve_of(STOPS[s]) for s in P.SEEDS}
        finals = score251.finals_of(finals_text(curves))
        sc = {"curves": {str(s): c for s, c in curves.items()}, "stops": {str(s): t for s, t in STOPS.items()}}
        with tempfile.TemporaryDirectory() as tmp:
            write_curves(tmp, curves)
            here = Path(tmp) / "stage267" / "curves"
            gp = P.gate_p(sc, finals, here)
            self.assertTrue(all(r["passes"] for r in gp.values()), gp)
            self.assertEqual({k: r["rule"] for k, r in gp.items()}, {str(s): t for s, t in STOPS.items()})
            wrong = json.loads(json.dumps(sc))
            wrong["stops"]["42"] = 2000
            self.assertFalse(P.gate_p(wrong, finals, here)["42"]["passes"])
            changed = json.loads(json.dumps(curves[1]))
            changed[3]["heldout_loss"] += 0.01
            (here / "K_s1.json").write_text(json.dumps({"curve": changed}))
            gp = P.gate_p(sc, finals, here)
            self.assertFalse(gp["1"]["curve_file_equal"] or gp["1"]["passes"])
            self.assertTrue(gp["42"]["passes"] and gp["2"]["passes"])
        off = {s: json.loads(json.dumps(c)) for s, c in curves.items()}
        off[2][7]["heldout_loss"] += 0.002  # the log no longer agrees for seed 2
        gp = P.gate_p(sc, score251.finals_of(finals_text(off)))
        self.assertFalse(gp["2"]["log_agrees"] or gp["2"]["passes"])
        self.assertTrue(gp["42"]["log_agrees"] and gp["1"]["passes"])
        short = json.loads(json.dumps(sc))
        short["curves"]["1"] = short["curves"]["1"][:-1]
        self.assertEqual(P.gate_p(short, finals)["1"], {"complete": False, "passes": False})


class EndToEnd(unittest.TestCase):
    """The cluster's score (curves, stopping points, memorisation, agreement; a stand-in anatomy block) and the PC's
    rules on stand-in exports: E512 and K's late checkpoints memorise, V and K's early checkpoints barely, W and R as
    E512 does, R with an anatomy cost."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.root = root
        cls.ids = stand_in(root, np.random.default_rng(267), MEMORISE)
        cls.curves = {s: curve_of(STOPS[s]) for s in P.SEEDS}
        write_curves(root, cls.curves)
        cls.anatomy_codes = {}

        def anatomy(codes, a):
            cls.anatomy_codes = dict(codes)
            return fake_anatomy({("R", "whole"): -0.06})

        cls.score = root / "score.json"
        with mock.patch.object(P, "anatomy", anatomy):
            quiet(P.score, cls.score, SimpleNamespace(adni=str(root)))
        cls.sc = json.loads(cls.score.read_text())
        cls.finals = root / "finals.txt"
        cls.finals.write_text(finals_text(cls.curves))
        cls.curve_dir = root / "stage267" / "curves"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def own_gates(self):
        mem, cells = self.sc["memorisation"], self.sc["agreement"]["cells"]
        own_rm = {s: mem["E512"][str(s)]["own"]["drop"] for s in P.SEEDS}
        own_rs = cells["V-E512"]["A"]["kernel"]["a"]["median"]
        return mock.patch.object(P, "GATE_RM", own_rm), mock.patch.object(P, "GATE_RS", own_rs)

    def rules(self, score=None, finals=None, curve_dir="default", **kw):
        rm, rs = self.own_gates()
        with rm, rs:
            return quiet(P.rules, score or self.score, finals or self.finals,
                         self.curve_dir if curve_dir == "default" else curve_dir, **kw)

    def test_no_subject_id_in_the_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.rules(summary_path=Path(tmp) / "rules.txt", json_path=Path(tmp) / "rules.json")
            for text in (self.score.read_text(), (Path(tmp) / "rules.txt").read_text(),
                         (Path(tmp) / "rules.json").read_text()):
                self.assertFalse(re.search(r"\d{3}_S_\d{4}", text))

    def test_the_score_holds_the_curves_and_stops(self):
        sc = self.sc
        self.assertEqual(sc["stops"], {str(s): t for s, t in STOPS.items()})
        self.assertEqual(sc["curves"], {str(s): c for s, c in self.curves.items()})
        self.assertEqual(sc["k_final"], {str(s): True for s in P.SEEDS})
        self.assertEqual(sc["subjects"], {"train": N_TRAIN, "new": N_NEW, "val": N_VAL})
        self.assertEqual(sc["missing"], [])
        for s, t in STOPS.items():
            self.assertIn(f"Kstop_s{s}", sc["loaded"])
        self.assertEqual({P.side_of(k) for k in self.anatomy_codes}, set(P.ANATOMY))
        self.assertTrue(self.anatomy_codes["Kstop_s1"].endswith("_ckpt1k_s1_step2k.npz"))

    def test_memorisation_as_built(self):
        mem = self.sc["memorisation"]
        self.assertEqual(set(mem), set(P.MEMORISED))
        self.assertEqual(set(self.sc["memorisation_test"]), set(P.TEST_ONLY))
        self.assertGreater(P.median_drop(mem["E512"]), P.median_drop(mem["V"]) + 0.08)
        self.assertGreater(P.median_drop(mem["K20k"]), P.median_drop(mem["Kstop"]) + 0.08)
        self.assertLess(P.median_drop(mem["ae512"]), 0.1)

    def test_real_gates_stop_the_stand_in(self):
        v = quiet(P.rules, self.score, self.finals, self.curve_dir)
        self.assertEqual(v["answers"], {x: "not read (a gate fails)" for x in P.ARMS})
        self.assertFalse(v["gates"]["R_M"])

    def test_rules_at_the_stand_in_own_gates(self):
        v = self.rules()
        g = v["gates"]
        self.assertTrue(g["R_M"] and g["R_S"] and g["R_A"] and g["A"])
        self.assertTrue(all(g["T"].values()))
        self.assertTrue(all(r["passes"] for r in g["P"].values()))
        self.assertEqual(g["kept"]["K"], list(P.SEEDS))
        arms = v["arms"]
        self.assertEqual((arms["K"]["side"], arms["K"]["reference"]), ("Kstop", "K20k"))
        self.assertEqual(arms["K"]["rule_b"], "less memorisation")
        self.assertTrue(v["answers"]["K"].startswith("early stopping "))
        self.assertEqual(arms["V"]["rule_b"], "less memorisation")
        self.assertIn(v["answers"]["V"], ("pushing people apart drives the memorisation",
                                          "pushing people apart drives part of it"))
        self.assertEqual(arms["W"]["rule_b"], "no difference")
        self.assertEqual(v["answers"]["W"], "sharing the encoder is no help")
        self.assertEqual(arms["R"]["rule_a"]["whole"], "costs anatomy")
        self.assertEqual(arms["R"]["named"], ["anatomy (whole)"])
        self.assertEqual(v["answers"]["R"], "removing the residual is no help")

    def test_trajectory(self):
        traj, below = P.trajectory(self.sc)
        self.assertEqual([r["step"] for r in traj], list(P.CKPT_STEPS))
        self.assertTrue(below is None or below <= 6000)
        self.assertTrue(all(r["rule_m"] == "memorised" for r in traj if r["step"] > 6000))
        self.assertTrue(all(r["a"] is not None for r in traj))

    def test_gate_t_with_one_seed(self):
        sc = json.loads(self.score.read_text())
        sc["loaded"] = [k for k in sc["loaded"] if not (k.startswith("W_s") and not k.endswith("_s42"))]
        path = self.root / "score_one.json"
        path.write_text(json.dumps(sc))
        v = self.rules(path)
        self.assertFalse(v["gates"]["T"]["W"])
        self.assertNotIn("W", v["arms"])
        self.assertEqual(v["answers"]["W"], "not read (gate T)")
        self.assertIn("V", v["arms"])

    def test_a_wrong_pick_drops_that_seed(self):
        sc = json.loads(self.score.read_text())
        sc["stops"]["42"] = 2000
        path = self.root / "score_pick.json"
        path.write_text(json.dumps(sc))
        v = self.rules(path)
        self.assertFalse(v["gates"]["P"]["42"]["passes"])
        self.assertEqual(v["arms"]["K"]["seeds"], [1, 2])

    def test_k_that_never_stops_early(self):
        sc = json.loads(self.score.read_text())
        falling = {s: curve_of(None) for s in P.SEEDS}
        sc["curves"] = {str(s): c for s, c in falling.items()}
        sc["stops"] = {str(s): 20000 for s in P.SEEDS}
        path = self.root / "score_late.json"
        path.write_text(json.dumps(sc))
        finals = self.root / "finals_late.txt"
        finals.write_text(finals_text(falling))
        v = self.rules(path, finals, None)
        self.assertEqual(v["answers"]["K"], "early stopping does not stop early")
        self.assertNotIn("K", v["arms"])
        self.assertIn("V", v["arms"])


if __name__ == "__main__":
    unittest.main()
