"""Tests for stage 272's scorer (score272.py). Torch-free; stand-in exports only (no ADNI data).

    cd out/burden_feasibility_20261102/causal/stage272 && \
        PYTHONPATH=.:../stage260:../stage222:../stage251 ~/miniconda3/envs/monai_env/bin/python -m unittest test_score272

Stage 267's test_score267.py, adapted: the cluster's score() runs end to end on stand-in exports and validation curves
(the anatomy readout needs FreeSurfer, so it is replaced by a stand-in block in its format).
"""

import contextlib
import hashlib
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
import score272 as P
import seeds260

N_TRAIN, N_VAL, N_TEST = 120, 40, 20
N_NEW = N_VAL + N_TEST
UNITS = 48
HERE = Path(__file__).resolve().parent
STOPS = {42: 8000, 1: 4000, 2: 6000}  # the stand-in's stopping points
WEAK = 0.05
STRONG = 1.2
MEMORISE = {"E512": STRONG, **{P.RSIDE[t]: (WEAK if t <= 8000 else STRONG) for t in P.CKPT_STEPS}}


def stage267():
    spec = importlib.util.spec_from_file_location("score267_for_272", HERE.parent / "stage267" / "score267.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save(path, code, ids, step=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if step is None else {"meta": json.dumps({"run": path.stem, "step": step, "units": UNITS})}
    np.savez(path, code_train=code[:, :N_TRAIN], code_val=code[:, N_TRAIN:N_TRAIN + N_VAL],
             code_test=code[:, N_TRAIN + N_VAL:], ids_train=ids[:N_TRAIN], ids_val=ids[N_TRAIN:N_TRAIN + N_VAL],
             ids_test=ids[N_TRAIN + N_VAL:], **extra)


def stand_in(root, rng, memorise, shared=8, noise=0.3):
    """Exports in the real format under root (the cluster's adni/ layout): one shared latent for every side, each seed a
    random mix of it plus noise, and, for the sides in ``memorise``, an own part that both views share for training
    people only. Checkpoint exports record their step; stage 267's exports of steps 10,000 and 20,000 are copies of
    this stage's. IDs are made-up strings shaped like ADNI's (checked never to reach the score)."""
    z = rng.normal(size=(N_TRAIN + N_NEW, shared))
    ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(N_TRAIN + N_NEW)])
    steps = {side: t for t, side in P.RSIDE.items()}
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
            save(Path(root) / pattern.format(s), code, ids, steps.get(side))
            if side in P.STAGE267:
                save(Path(root) / P.STAGE267[side].format(s), code, ids, steps[side])
    return ids


def curve_of(stop, lowest=0.05, slope=0.002):
    """A validation curve in job_s272.sh's format, lowest at ``stop`` (None: falling to step 20,000)."""
    rows = [{"step": 0, "heldout_loss": 2.0421, "top1": 0.8, "train_top1": 0.87, "subjects": N_VAL}]
    for t in P.CKPT_STEPS:
        loss = lowest + slope * (20000 - t) / 1000 if stop is None else lowest + slope * abs(t - stop) / 1000 + 0.0003
        rows.append({"step": t, "heldout_loss": round(loss, 4), "top1": 0.995, "train_top1": 0.998, "subjects": N_VAL})
    return rows


def write_curves(root, curves):
    for s, curve in curves.items():
        path = Path(root) / P.CURVE.format(s)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"run": P.R_RUN.format(s), "curve": curve}))


def fake_anatomy(points):
    """An anatomy block in score272's format, with each difference's held-out point and a +-.01 interval; E512's and
    R20k's held-out M are gates R_A's and R_R's values."""
    out = {"subjects": {"train": N_TRAIN, "heldout": N_NEW}, "measures": 12}
    for tb in P.TABLES:
        fixed = {"E512": P.GATE_RA[tb], P.R20: P.GATE_RR_M[tb]}
        m = {x: {"seeds": 3, "all": {"point": 0.2, "lo": 0.19, "hi": 0.21},
                 "heldout": {"point": fixed.get(x, 0.2), "lo": 0.19, "hi": 0.21}} for x in P.ANATOMY}
        diffs = {}
        for x, y in P.DIFFS:
            d = points.get((x, y, tb), 0.0)
            diffs[f"{x}-{y}"] = {"all": {"point": 0.0, "lo": -0.01, "hi": 0.01},
                                 "heldout": {"point": d, "lo": d - 0.01, "hi": d + 0.01}}
        out[tb] = {"readable": 10, "M": m, "seeds": {f"{x}_s{s}": {"all": 0.2, "heldout": 0.2} for x in P.ANATOMY
                                                       for s in P.SEEDS}, "diffs": diffs}
    return out


def finals_text(curves):
    """finals.txt as job_s272.sh greps it: each R run's GPU, its step-50 and step-20,000 training lines and its
    evaluations (every 2,000 steps, the held-out loss as the trainer prints it)."""
    lines = []
    for s in P.SEEDS:
        run = P.R_RUN.format(s)
        lines += [f"{run}: gpu Tesla V100-SXM2-32GB, 32768 MiB", f"{run}: step    50 global 4.370 1.19s/step",
                  f"{run}: step 20000 global 0.006 0.83s/step"]
        for r in curves[s]:
            lines.append(f"{run}: step {r['step']:5d} val top-1 0.995 (train 0.998) top-1@32 1.000 | GAP top-1 0.995 "
                         f"| held-out loss {r['heldout_loss']:.3f} | rank T1 30.5")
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

    def test_reading_is_stage_267s(self):
        """The rule words and the reading are stage 267's, unchanged."""
        Q = stage267()
        for d in (-0.1, -0.08, -0.05, 0.0, 0.0799, 0.08, 0.2):
            self.assertEqual(P.word_b(d), Q.word_b(d))
        for point in (-0.05, -0.03, -0.01, 0.0, 0.01, 0.03, 0.05):
            for half in (0.005, 0.02, 0.04):
                d = {"point": point, "lo": point - half, "hi": point + half}
                self.assertEqual(P.word_a(d), Q.word_a(d))
                self.assertEqual(P.word_s(d), Q.word_s(d))
        for m in ("not memorised", "partly", "memorised", "unresolved"):
            for b in ("less memorisation", "no difference", "more memorisation"):
                for w in ("level", "costs anatomy", "unresolved", "gains anatomy"):
                    for s, sp in (("no different", 0.0), ("agrees less", -0.05), ("unresolved", -0.04)):
                        args = (m, b, {"whole": w, "own": "level"}, {"whole": -0.04, "own": 0.0}, s, sp)
                        self.assertEqual(P.reading(*args), Q.reading(*args))
        self.assertEqual(P.ANSWER_WORDS, Q.LEVER_WORDS)
        for name in ("D_STAR", "MARGIN_B", "MARGIN_S", "COST", "LEVEL", "LEVEL_INTERVAL", "TOL", "GATE_RM", "GATE_RS",
                     "GATE_RA", "REDUCED", "ROUNDED"):
            self.assertEqual(getattr(P, name), getattr(Q, name), name)

    def test_answers(self):
        self.assertEqual(P.answer("1", "sufficient"), "scan only with early stopping is sufficient")
        self.assertEqual(P.answer("1", "reduces it, not enough"), "scan only with early stopping reduces it, not enough")
        self.assertEqual(P.answer("2", "no help"), "early stopping on scan only is no help")
        self.assertEqual(P.answer("2", "prevents memorisation, at a cost"), "early stopping on scan only prevents it, at a cost")
        notes = (HERE / "NOTES.md").read_text()
        for words in ("scan only with early stopping", "early stopping on scan only", "does not stop early",
                      "is sufficient / prevents it, at a cost / prevents it, cost unresolved / reduces it, not enough "
                      "/ is no help"):
            self.assertIn(words, notes.replace("\n     ", " ").replace("\n  ", " "))


class Stopping(unittest.TestCase):
    def test_the_rule(self):
        self.assertEqual(P.stopping_point(curve_of(8000)), 8000)
        self.assertEqual(P.stopping_point(curve_of(None)), 20000)
        c = curve_of(8000)
        c[0]["heldout_loss"] = 0.0001  # step 0 is never a stopping point
        self.assertEqual(P.stopping_point(c), 8000)
        c = curve_of(8000)
        c[8]["heldout_loss"] = c[4]["heldout_loss"]  # a tie at 8,000 and 16,000: the earlier
        self.assertEqual(P.stopping_point(c), 8000)
        c[2]["heldout_loss"] = c[4]["heldout_loss"]  # and at 4,000
        self.assertEqual(P.stopping_point(c), 4000)
        self.assertIsNone(P.stopping_point([curve_of(8000)[0]]))

    def test_the_rule_is_stage_267s(self):
        """Stage 267's rule on the same curve gives the same point (its CKPT_STEPS reach every 2,000-step one)."""
        Q = stage267()
        for stop in (2000, 8000, 16000, None):
            c = curve_of(stop)
            self.assertEqual(P.stopping_point(c), Q.stopping_point(c))

    def test_complete(self):
        self.assertTrue(P.complete(curve_of(8000)))
        self.assertEqual(len(curve_of(8000)), 11)
        self.assertFalse(P.complete(curve_of(8000)[:-1]))
        c = curve_of(8000)
        c[5]["heldout_loss"] = float("nan")
        self.assertFalse(P.complete(c))
        c = curve_of(8000) + [{"step": 1000, "heldout_loss": 0.1}]
        self.assertFalse(P.complete(c))
        self.assertEqual(P.stops_of({42: curve_of(8000), 1: curve_of(4000)[:-1]}), {42: 8000})

    def test_paths(self):
        root = Path("/stand/in")
        found = P.paths(root, {42: 8000, 2: 20000})
        self.assertEqual(found["Rstop_s42"], root / P.CODES["R8k"].format(42))
        self.assertEqual(found["Rstop_s2"], root / P.CODES["R20k"].format(2))
        self.assertNotIn("Rstop_s1", found)
        self.assertEqual(found["R8k_s42"].name, "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s42_step8k.npz")


class Plumbing(unittest.TestCase):
    def test_paths_are_the_earlier_stages_and_the_job(self):
        Q = stage267()
        self.assertEqual(P.CODES["E512"], seeds260.WIDE["E512"])
        self.assertEqual(P.CODES["E512"], score251.RUNS["E512"])
        self.assertEqual(P.CODES["E512"], Q.CODES["E512"])
        self.assertEqual(P.CODES["ae512"], seeds260.WIDE["ae512"])
        self.assertEqual(P.R_RUN, Q.RUN_NAME["R"])
        self.assertEqual(P.STAGE267[P.R20], Q.CODES["R"])
        self.assertEqual(P.STAGE267[P.R10], Q.CODES["R_10k"])
        job = (HERE / "job_s272.sh").read_text()
        for text in ("O=$A/stage272", "RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s$SEED",
                     "for step in $(seq 2000 2000 20000)", 'out=$O/exports_ckpt/${RUN}_step${k}k.npz',
                     'f=$O/ckpt/${RUN}_step${k}k', '"$O/curves/R_s$SEED.json"', 'ln -sfn "$ckpt" "$f/model.pt"',
                     'python "$D/stage228/export228.py" "$O/exports_ckpt" "$f"', 'good_export "$out" "$step"',
                     '"$D/stage272/score272.py" score "$O/score.json"'):
            self.assertIn(text, job)
        self.assertEqual(P.CODES["R8k"].format(2),
                         "stage272/exports_ckpt/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s2_step8k.npz")
        self.assertEqual(P.CURVE.format(2), "stage272/curves/R_s2.json")
        stage267_job = (HERE.parent / "stage267" / "job_train.sh").read_text()
        self.assertIn("R) EXTRA=(--cut-residual); TAG=scanonly;", stage267_job)  # R's runs: EVERY 2,000, kept
        self.assertIn("EVERY=2000", stage267_job)

    def test_job_names_this_scorer(self):
        job = (HERE / "job_s272.sh").read_text()
        sha = hashlib.sha256((HERE / "score272.py").read_bytes()).hexdigest()[:12]
        self.assertIn(f"\nSCORE_SHA={sha}\n", job)

    def test_gate_rr_values_are_stage_267s(self):
        """Gate R_R's constants are stage 267's score.json values (copied back on the PC), to six decimals."""
        sc = json.loads((HERE.parent / "stage267" / "score.json").read_text())
        mem, an = sc["memorisation"], sc["anatomy"]
        for side, theirs in ((P.R20, "R"), (P.R10, "R_10k")):
            for s in P.SEEDS:
                self.assertAlmostEqual(P.GATE_RR_DROPS[side][s], mem[theirs][str(s)]["own"]["drop"], delta=5e-7)
        for tb in P.TABLES:
            self.assertAlmostEqual(P.GATE_RR_M[tb], an[tb]["M"]["R"]["heldout"]["point"], delta=5e-7)
        self.assertAlmostEqual(P.GATE_RR_A, sc["agreement"]["cells"]["R-E512"]["C"]["kernel"]["a"]["median"], delta=5e-7)
        self.assertEqual(sc["stops"], {"42": 5000, "1": 2000, "2": 5000})  # K_STOP_267's steps
        self.assertIn("5,000 / 2,000 / 5,000", P.K_STOP_267)

    def test_side_names(self):
        """seed_stability splits a label at its first '_s': no side may hold one."""
        sides = set(P.CODES) | {P.RSTOP} | set(P.MEMORISED) | set(P.AGREEING) | set(P.ANATOMY)
        self.assertFalse([s for s in sides if "_s" in s])
        self.assertEqual(len(P.TRAJ), 10)
        self.assertEqual((P.R20, P.R10), ("R20k", "R10k"))
        self.assertEqual(P.CKPT_STEPS, (2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000))

    def test_plan(self):
        labels = [f"{side}_s{s}" for side in P.AGREEING for s in P.SEEDS]
        plan = P.agreement_plan(labels)
        self.assertEqual(sorted(plan["Rstop_s2"]), ["E512pc20_s1", "E512pc20_s2", "E512pc20_s42", "Rstoppc20_s1",
                                                     "Rstoppc20_s42"])
        self.assertEqual(sorted(plan["R6k_s2"]), ["R6kpc20_s1", "R6kpc20_s42"])
        self.assertEqual(len(plan["E512_s42"]), 2 + 3)  # its own side, then R_stop
        fake = {(i, j): {"x": 1} for i, ts in plan.items() for j in ts}
        wp, _ = seeds260.within(fake, {})
        self.assertEqual(len(wp), 6 * len(P.AGREEING))
        self.assertTrue(all(P.side_of(i) == P.side_of(j) for i, j in wp))

    def test_gate_p(self):
        curves = {s: curve_of(STOPS[s]) for s in P.SEEDS}
        finals = score251.finals_of(finals_text(curves))
        sc = {"curves": {str(s): c for s, c in curves.items()}, "stops": {str(s): t for s, t in STOPS.items()}}
        with tempfile.TemporaryDirectory() as tmp:
            write_curves(tmp, curves)
            here = Path(tmp) / "stage272" / "curves"
            gp = P.gate_p(sc, finals, here)
            self.assertTrue(all(r["passes"] for r in gp.values()), gp)
            self.assertEqual({k: r["rule"] for k, r in gp.items()}, {str(s): t for s, t in STOPS.items()})
            wrong = json.loads(json.dumps(sc))
            wrong["stops"]["42"] = 2000
            self.assertFalse(P.gate_p(wrong, finals, here)["42"]["passes"])
            changed = json.loads(json.dumps(curves[1]))
            changed[3]["heldout_loss"] += 0.01
            (here / "R_s1.json").write_text(json.dumps({"curve": changed}))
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

    def test_gate_p_on_rs_logged_curve(self):
        """Stage 267's copied-back R logs, through job_s272.sh's grep: eleven evaluations per seed, each three-decimal
        loss parsed (seed 2's lowest at 8,000 steps, as the notes say)."""
        lines = []
        for s in P.SEEDS:
            run = P.R_RUN.format(s)
            text = (HERE.parent / "stage267" / "logs" / f"{run}.log").read_text()
            lines += [f"{run}: {x[:240]}" for x in text.splitlines()
                      if re.match(r"^step +(0|50|[0-9]*000) ", x) and "rebuilt" not in x]
        finals = score251.finals_of("\n".join(lines))
        for s in P.SEEDS:
            logged = {t: r["heldout"] for t, r in finals[P.R_RUN.format(s)].items() if isinstance(t, int) and "heldout" in r}
            self.assertEqual(sorted(logged), [0, *P.CKPT_STEPS])
        seed2 = {t: r["heldout"] for t, r in finals[P.R_RUN.format(2)].items() if isinstance(t, int) and "heldout" in r}
        self.assertEqual(min((v, t) for t, v in seed2.items() if t > 0)[1], 8000)


class EndToEnd(unittest.TestCase):
    """The cluster's score (curves, stopping points, export steps, the export check, memorisation, agreement; a stand-in
    anatomy block) and the PC's rules on stand-in exports: E512 and R's late checkpoints memorise, R's early ones
    barely."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.root = root
        cls.ids = stand_in(root, np.random.default_rng(272), MEMORISE)
        cls.curves = {s: curve_of(STOPS[s]) for s in P.SEEDS}
        write_curves(root, cls.curves)
        cls.anatomy_codes = {}

        def anatomy(codes, a):
            cls.anatomy_codes = dict(codes)
            return fake_anatomy({(P.RSTOP, P.R20, "whole"): -0.06})

        cls.score = root / "score.json"
        with mock.patch.object(P, "anatomy", anatomy):
            quiet(P.score, cls.score, SimpleNamespace(adni=str(root)))
        cls.sc = json.loads(cls.score.read_text())
        cls.finals = root / "finals.txt"
        cls.finals.write_text(finals_text(cls.curves))
        cls.curve_dir = root / "stage272" / "curves"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def own_gates(self):
        mem, cells = self.sc["memorisation"], self.sc["agreement"]["cells"]
        own_rm = {s: mem["E512"][str(s)]["own"]["drop"] for s in P.SEEDS}
        own_rs = cells[f"{P.RSTOP}-E512"]["A"]["kernel"]["a"]["median"]
        own_rr = {side: {s: mem[side][str(s)]["own"]["drop"] for s in P.SEEDS} for side in (P.R20, P.R10)}
        own_a = cells[f"{P.R20}-E512"]["C"]["kernel"]["a"]["median"]
        return (mock.patch.object(P, "GATE_RM", own_rm), mock.patch.object(P, "GATE_RS", own_rs),
                mock.patch.object(P, "GATE_RR_DROPS", own_rr), mock.patch.object(P, "GATE_RR_A", own_a))

    def rules(self, score=None, finals=None, curve_dir="default", **kw):
        rm, rs, rr, ra = self.own_gates()
        with rm, rs, rr, ra:
            return quiet(P.rules, score or self.score, finals or self.finals,
                         self.curve_dir if curve_dir == "default" else curve_dir, **kw)

    def altered(self, name, change):
        sc = json.loads(self.score.read_text())
        change(sc)
        path = self.root / name
        path.write_text(json.dumps(sc))
        return path

    def test_no_subject_id_in_the_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.rules(summary_path=Path(tmp) / "rules.txt", json_path=Path(tmp) / "rules.json")
            for text in (self.score.read_text(), (Path(tmp) / "rules.txt").read_text(),
                         (Path(tmp) / "rules.json").read_text()):
                self.assertFalse(re.search(r"\d{3}_S_\d{4}", text))

    def test_the_score_holds_the_curves_stops_and_steps(self):
        sc = self.sc
        self.assertEqual(sc["stops"], {str(s): t for s, t in STOPS.items()})
        self.assertEqual(sc["curves"], {str(s): c for s, c in self.curves.items()})
        self.assertEqual(sc["subjects"], {"train": N_TRAIN, "new": N_NEW, "val": N_VAL})
        self.assertEqual(sc["missing"], [])
        self.assertEqual(sc["steps"], {f"{P.RSIDE[t]}_s{s}": t for t in P.CKPT_STEPS for s in P.SEEDS})
        for s in P.SEEDS:
            self.assertIn(f"Rstop_s{s}", sc["loaded"])
        self.assertEqual({P.side_of(k) for k in self.anatomy_codes}, set(P.ANATOMY))
        self.assertTrue(self.anatomy_codes["Rstop_s1"].endswith("_scanonly_s1_step4k.npz"))

    def test_export_check(self):
        check = self.sc["export_check"]
        self.assertEqual(sorted(check), sorted(f"{side}_s{s}" for side in (P.R20, P.R10) for s in P.SEEDS))
        self.assertTrue(all(c["max_abs_difference"] == 0.0 and c["same_ids"] for c in check.values()))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stand_in(root, np.random.default_rng(1), {})
            p = root / P.STAGE267[P.R10].format(42)
            with np.load(p) as d:
                arrays = dict(d)
            arrays["code_test"] = arrays["code_test"] + np.float32(0.25)
            np.savez(p, **arrays)
            check = P.export_check(root)
            self.assertAlmostEqual(check["R10k_s42"]["max_abs_difference"], 0.25, places=6)
            self.assertEqual(check["R10k_s1"]["max_abs_difference"], 0.0)

    def test_memorisation_as_built(self):
        mem = self.sc["memorisation"]
        self.assertEqual(set(mem), set(P.MEMORISED))
        self.assertEqual(set(self.sc["memorisation_test"]), set(P.TEST_ONLY))
        self.assertGreater(P.median_drop(mem["E512"]), P.median_drop(mem["Rstop"]) + 0.08)
        self.assertGreater(P.median_drop(mem["R20k"]), P.median_drop(mem["Rstop"]) + 0.08)
        self.assertLess(P.median_drop(mem["ae512"]), 0.1)

    def test_real_gates_stop_the_stand_in(self):
        v = quiet(P.rules, self.score, self.finals, self.curve_dir)
        self.assertEqual(v["answers"], {n: "not read (a gate fails)" for n in P.READINGS})
        self.assertFalse(v["gates"]["R_M"] or v["gates"]["R_R"])

    def test_gate_rr_alone_stops_the_reading(self):
        rm, rs, rr, ra = self.own_gates()
        with rm, rs, ra:  # gate R_R at stage 267's real values: the stand-in's drops are not those
            v = quiet(P.rules, self.score, self.finals, self.curve_dir)
        self.assertTrue(v["gates"]["R_M"] and v["gates"]["R_S"] and v["gates"]["R_A"])
        self.assertFalse(v["gates"]["R_R"])
        self.assertEqual(v["answers"], {n: "not read (a gate fails)" for n in P.READINGS})

    def test_rules_at_the_stand_in_own_gates(self):
        v = self.rules()
        g = v["gates"]
        self.assertTrue(g["R_M"] and g["R_S"] and g["R_A"] and g["R_R"] and g["A"])
        self.assertTrue(all(g["T"].values()))
        self.assertTrue(all(r["passes"] for r in g["P"].values()))
        self.assertEqual(g["kept"], list(P.SEEDS))
        one, two = v["readings"]["1"], v["readings"]["2"]
        self.assertEqual((one["reference"], two["reference"]), ("E512", "R20k"))
        self.assertEqual(one["rule_b"], "less memorisation")
        self.assertEqual(two["rule_b"], "less memorisation")
        self.assertEqual(one["rule_m"], two["rule_m"])
        self.assertEqual(two["rule_a"]["whole"], "costs anatomy")
        self.assertIn("anatomy (whole)", two["named"])
        self.assertNotIn("anatomy (whole)", one["named"])
        self.assertTrue(v["answers"]["1"].startswith("scan only with early stopping "))
        self.assertTrue(v["answers"]["2"].startswith("early stopping on scan only "))

    def test_trajectory(self):
        traj, below = P.trajectory(self.sc)
        self.assertEqual([r["step"] for r in traj], list(P.CKPT_STEPS))
        self.assertTrue(below is None or below <= 8000)
        self.assertTrue(all(r["rule_m"] == "memorised" for r in traj if r["step"] > 8000))
        self.assertTrue(all(r["a"] is not None and r["participation"] is not None for r in traj))

    def test_gate_t_with_one_seed(self):
        path = self.altered("score_one.json", lambda sc: sc.update(
            loaded=[k for k in sc["loaded"] if not (P.side_of(k) == "R8k" and not k.endswith("_s42"))]))
        v = self.rules(path)
        self.assertFalse(v["gates"]["T"]["R"])
        self.assertEqual(v["gates"]["kept"], [42])
        self.assertEqual(v["answers"], {n: "not read (a gate fails)" for n in P.READINGS})

    def test_a_wrong_step_drops_that_seed(self):
        path = self.altered("score_step.json", lambda sc: sc["steps"].update({"R14k_s1": 12000}))
        v = self.rules(path)
        self.assertEqual(v["gates"]["kept"], [42, 2])
        self.assertEqual(v["readings"]["1"]["seeds"], [42, 2])

    def test_a_wrong_pick_drops_that_seed(self):
        path = self.altered("score_pick.json", lambda sc: sc["stops"].update({"42": 2000}))
        v = self.rules(path)
        self.assertFalse(v["gates"]["P"]["42"]["passes"])
        self.assertEqual(v["readings"]["2"]["seeds"], [1, 2])

    def test_r_that_never_stops_early(self):
        falling = {s: curve_of(None) for s in P.SEEDS}

        def change(sc):
            sc["curves"] = {str(s): c for s, c in falling.items()}
            sc["stops"] = {str(s): 20000 for s in P.SEEDS}

        path = self.altered("score_late.json", change)
        finals = self.root / "finals_late.txt"
        finals.write_text(finals_text(falling))
        v = self.rules(path, finals, None)
        self.assertEqual(v["answers"]["2"], "early stopping on scan only does not stop early")
        self.assertNotIn("2", v["readings"])
        self.assertIn("1", v["readings"])


if __name__ == "__main__":
    unittest.main()
