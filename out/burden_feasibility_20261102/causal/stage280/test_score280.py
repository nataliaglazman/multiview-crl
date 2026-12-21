"""Tests for stage 280's scorer (score280.py). Torch-free; stand-in exports only (no ADNI data).

    cd out/burden_feasibility_20261102/causal/stage280 && \
        PYTHONPATH=.:../stage260:../stage222:../stage251 ~/miniconda3/envs/monai_env/bin/python -m unittest test_score280

Stage 272's test_score272.py, adapted: the cluster's score() runs end to end on stand-in exports and validation curves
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
import score280 as P
import seeds260

N_TRAIN, N_VAL, N_TEST = 120, 40, 20
N_NEW = N_VAL + N_TEST
UNITS = 48
HERE = Path(__file__).resolve().parent
STOPS = {42: 8000, 1: 4000, 2: 6000}  # the stand-in's stopping points
WEAK = 0.05
STRONG = 1.2
MEMORISE = {"E512": STRONG, P.RSTOP: STRONG, **{P.GSIDE[t]: (WEAK if t <= 8000 else STRONG) for t in P.CKPT_STEPS}}


def load(stage, name):
    spec = importlib.util.spec_from_file_location(f"{name}_for_280", HERE.parent / stage / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save(path, code, ids, step=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {} if step is None else {"meta": json.dumps({"run": path.stem, "step": step, "units": UNITS})}
    np.savez(path, code_train=code[:, :N_TRAIN], code_val=code[:, N_TRAIN:N_TRAIN + N_VAL],
             code_test=code[:, N_TRAIN + N_VAL:], ids_train=ids[:N_TRAIN], ids_val=ids[N_TRAIN:N_TRAIN + N_VAL],
             ids_test=ids[N_TRAIN + N_VAL:], **extra)


def stand_in(root, rng, memorise, shared=8, noise=0.3, rstop_steps=None):
    """Exports in the real format under root (the cluster's adni/ layout): one shared latent for every side, each seed a
    random mix of it plus noise, and, for the sides in ``memorise``, an own part that both views share for training
    people only. Checkpoint exports record their step; stage 274's exports of steps 10,000 and 20,000 are copies of
    this stage's; stage 272's R_stop exports record stage 272's stopping points (or ``rstop_steps``). IDs are made-up
    strings shaped like ADNI's (checked never to reach the score)."""
    z = rng.normal(size=(N_TRAIN + N_NEW, shared))
    ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(N_TRAIN + N_NEW)])
    steps = {side: t for t, side in P.GSIDE.items()}
    rsteps = rstop_steps or P.R272_STOPS
    targets = [(side, s, Path(root) / pattern.format(s)) for side, pattern in P.CODES.items() for s in P.SEEDS]
    targets += [(P.RSTOP, s, P.rstop_path(root, s)) for s in P.SEEDS]
    for side, s, path in targets:
        mix = rng.normal(size=(shared, UNITS))
        views = [z @ mix + noise * rng.normal(size=(len(z), UNITS)) for _ in range(2)]
        if side in memorise:
            own = rng.normal(size=(len(z), 4)) @ rng.normal(size=(4, UNITS)) * memorise[side]
            fresh = rng.normal(size=(N_NEW, 4)) @ rng.normal(size=(4, UNITS)) * memorise[side]
            views[0] = views[0] + own
            views[1] = views[1] + np.concatenate([own[:N_TRAIN], fresh])
        code = np.stack(views).astype(np.float32)
        save(path, code, ids, rsteps[s] if side == P.RSTOP else steps.get(side))
        if side in P.STAGE274:
            save(Path(root) / P.STAGE274[side].format(s), code, ids, steps[side])
    return ids


def curve_of(stop, lowest=0.05, slope=0.002):
    """A validation curve in job_s280.sh's format, lowest at ``stop`` (None: falling to step 20,000)."""
    rows = [{"step": 0, "heldout_loss": 1.9330, "top1": 0.8, "train_top1": 0.87, "subjects": N_VAL}]
    for t in P.CKPT_STEPS:
        loss = lowest + slope * (20000 - t) / 1000 if stop is None else lowest + slope * abs(t - stop) / 1000 + 0.0003
        rows.append({"step": t, "heldout_loss": round(loss, 4), "top1": 0.995, "train_top1": 0.998, "subjects": N_VAL})
    return rows


def write_curves(root, curves):
    for s, curve in curves.items():
        path = Path(root) / P.CURVE.format(s)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"run": P.G_RUN.format(s), "curve": curve}))


def fake_anatomy(points):
    """An anatomy block in score280's format, with each difference's held-out point and a +-.01 interval; E512's,
    G20k's and R_stop's held-out M are gates R_A's, R_G's and R_272's values."""
    out = {"subjects": {"train": N_TRAIN, "heldout": N_NEW}, "measures": 12}
    for tb in P.TABLES:
        fixed = {"E512": P.GATE_RA[tb], P.G20: P.GATE_RG_M[tb], P.RSTOP: P.GATE_R272_M[tb]}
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
    """finals.txt as job_s280.sh greps it: each G run's GPU, its readout line, its step-50 and step-20,000 training
    lines and its evaluations (every 2,000 steps, the held-out loss as the trainer prints it)."""
    lines = []
    for s in P.SEEDS:
        run = P.G_RUN.format(s)
        lines += [f"{run}: gpu Tesla V100-SXM2-32GB, 32768 MiB", f"{run}: readout: grid3, 885,248 weights",
                  f"{run}: step    50 global 3.907 1.48s/step", f"{run}: step 20000 global 0.007 1.31s/step"]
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

    def test_reading_is_stage_272s_and_267s(self):
        """The rule words, the reading, the answer words and the margins are stage 272's (and so stage 267's)."""
        for Q in (load("stage272", "score272"), load("stage267", "score267")):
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
            self.assertEqual(P.ANSWER_WORDS, getattr(Q, "ANSWER_WORDS", getattr(Q, "LEVER_WORDS", None)))
            for name in ("D_STAR", "MARGIN_B", "MARGIN_S", "COST", "LEVEL", "LEVEL_INTERVAL", "TOL", "GATE_RM",
                         "GATE_RS", "GATE_RA", "REDUCED", "ROUNDED"):
                self.assertEqual(getattr(P, name), getattr(Q, name), name)

    def test_answers(self):
        self.assertEqual(P.answer("1", "reduces it, not enough"),
                         "scan only with the coarser grid and early stopping reduces it, not enough")
        self.assertEqual(P.answer("2", "no help"), "the coarser grid on scan only with early stopping is no help")
        self.assertEqual(P.answer("3", "sufficient"), "early stopping on scan only with the coarser grid is sufficient")
        notes = (HERE / "NOTES.md").read_text().replace("\n     ", " ").replace("\n  ", " ")
        for words in ("scan only with the coarser grid and early stopping", "the coarser grid on scan only with early "
                      "stopping", "early stopping on scan only with the coarser grid", "does not stop early",
                      "is sufficient / prevents it, at a cost / prevents it, cost unresolved / reduces it, not enough "
                      "/ is no help"):
            self.assertIn(words, notes)


class Stopping(unittest.TestCase):
    def test_the_rule_is_stage_272s(self):
        Q = load("stage272", "score272")
        for stop in (2000, 8000, 16000, None):
            c = curve_of(stop)
            self.assertEqual(P.stopping_point(c), Q.stopping_point(c))
            self.assertEqual(P.complete(c), Q.complete(c))
        c = curve_of(8000)
        c[8]["heldout_loss"] = c[4]["heldout_loss"]  # a tie at 8,000 and 16,000: the earlier
        self.assertEqual(P.stopping_point(c), 8000)
        c[0]["heldout_loss"] = 0.0001  # step 0 is never a stopping point
        self.assertEqual(P.stopping_point(c), 8000)

    def test_gs_curves_in_the_notes(self):
        """The four-decimal curves in NOTES.md give the stopping points the notes name: 20,000 / 16,000 / 18,000."""
        table = {42: ".0899 .0735 .0585 .0525 .0487 .0700 .0449 .0438 .0427 .0419",
                 1: ".0895 .0679 .0592 .0544 .0518 .0473 .0506 .0437 .0457 .0453",
                 2: ".0874 .0691 .0596 .0531 .0491 .0470 .0468 .0441 .0436 .0440"}
        notes = (HERE / "NOTES.md").read_text()
        got = {}
        for s, row in table.items():
            self.assertIn(f"| seed {s} | " + " | ".join(row.split()).replace(min(row.split()), f"**{min(row.split())}**"),
                          notes)
            curve = [{"step": 0, "heldout_loss": 1.9}] + [{"step": t, "heldout_loss": float(x)}
                                                          for t, x in zip(P.CKPT_STEPS, row.split())]
            got[s] = P.stopping_point(curve)
        self.assertEqual(got, {42: 20000, 1: 16000, 2: 18000})

    def test_paths(self):
        root = Path("/stand/in")
        found = P.paths(root, {42: 8000, 2: 20000})
        self.assertEqual(found["Gstop_s42"], root / P.CODES["G8k"].format(42))
        self.assertEqual(found["Gstop_s2"], root / P.CODES["G20k"].format(2))
        self.assertNotIn("Gstop_s1", found)
        self.assertEqual(found["Rstop_s1"].name, "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s1_step16k.npz")
        self.assertEqual(found["G8k_s42"].name,
                         "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_grid3_s42_step8k.npz")


class Plumbing(unittest.TestCase):
    def test_paths_are_the_earlier_stages_and_the_job(self):
        Q272, Q274 = load("stage272", "score272"), load("stage274", "score274")
        self.assertEqual(P.CODES["E512"], seeds260.WIDE["E512"])
        self.assertEqual(P.CODES["E512"], score251.RUNS["E512"])
        self.assertEqual(P.CODES["ae512"], seeds260.WIDE["ae512"])
        self.assertEqual(P.G_RUN, Q274.RUN_NAME["G"])
        self.assertEqual(P.STAGE274[P.G20], Q274.CODES["G"])
        self.assertEqual(P.STAGE274[P.G10], Q274.CODES["G_10k"])
        self.assertEqual(P.R_RUN, Q272.R_RUN)
        for s, t in P.R272_STOPS.items():
            self.assertEqual(P.rstop_path(Path("x"), s), Path("x") / Q272.CODES[Q272.RSIDE[t]].format(s))
        job = (HERE / "job_s280.sh").read_text()
        for text in ("O=$A/stage280", "RUN=adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_grid3_s$SEED",
                     "for step in $(seq 2000 2000 20000)", 'out=$O/exports_ckpt/${RUN}_step${k}k.npz',
                     'f=$O/ckpt/${RUN}_step${k}k', '"$O/curves/G_s$SEED.json"', 'ln -sfn "$ckpt" "$f/model.pt"',
                     'python "$D/stage274/export274.py" "$O/exports_ckpt" "$f"', 'good_export "$out" "$step"',
                     '"$D/stage280/score280.py" score "$O/score.json"'):
            self.assertIn(text, job)
        self.assertEqual(P.CODES["G8k"].format(2), "stage280/exports_ckpt/"
                         "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_grid3_s2_step8k.npz")
        self.assertEqual(P.CURVE.format(2), "stage280/curves/G_s2.json")
        stage274_job = (HERE.parent / "stage274" / "job_train.sh").read_text()
        self.assertIn("G) EXTRA=(--cut-residual --readout grid3); TAG=scanonly_grid3;", stage274_job)
        self.assertIn("EVERY=2000", stage274_job)
        self.assertIn("--keep-checkpoints", stage274_job)

    def test_job_names_this_scorer(self):
        job = (HERE / "job_s280.sh").read_text()
        sha = hashlib.sha256((HERE / "score280.py").read_bytes()).hexdigest()[:12]
        self.assertIn(f"\nSCORE_SHA={sha}\n", job)

    def test_gate_values_are_stage_274s_and_272s(self):
        """Gates R_G's and R_272's constants are stage 274's and 272's score.json values (copied back on the PC), to
        six decimals; R_stop's steps are stage 272's stopping points."""
        sc = json.loads((HERE.parent / "stage274" / "score.json").read_text())
        mem, an = sc["memorisation"], sc["anatomy"]
        for side, theirs in ((P.G20, "G"), (P.G10, "G_10k")):
            for s in P.SEEDS:
                self.assertAlmostEqual(P.GATE_RG_DROPS[side][s], mem[theirs][str(s)]["own"]["drop"], delta=5e-7)
        for tb in P.TABLES:
            self.assertAlmostEqual(P.GATE_RG_M[tb], an[tb]["M"]["G"]["heldout"]["point"], delta=5e-7)
        self.assertAlmostEqual(P.GATE_RG_A, sc["agreement"]["cells"]["G-R"]["C"]["kernel"]["a"]["median"], delta=5e-7)
        sc = json.loads((HERE.parent / "stage272" / "score.json").read_text())
        mem, an = sc["memorisation"], sc["anatomy"]
        for s in P.SEEDS:
            self.assertAlmostEqual(P.GATE_R272_DROPS[s], mem["Rstop"][str(s)]["own"]["drop"], delta=5e-7)
        for tb in P.TABLES:
            self.assertAlmostEqual(P.GATE_R272_M[tb], an[tb]["M"]["Rstop"]["heldout"]["point"], delta=5e-7)
        self.assertAlmostEqual(P.GATE_R272_A, sc["agreement"]["cells"]["Rstop-E512"]["C"]["kernel"]["a"]["median"],
                               delta=5e-7)
        self.assertEqual(sc["stops"], {str(s): t for s, t in P.R272_STOPS.items()})

    def test_side_names(self):
        """seed_stability splits a label at its first '_s': no side may hold one."""
        sides = set(P.CODES) | {P.GSTOP, P.RSTOP} | set(P.MEMORISED) | set(P.AGREEING) | set(P.ANATOMY)
        self.assertFalse([s for s in sides if "_s" in s])
        self.assertEqual(len(P.TRAJ), 10)
        self.assertEqual((P.G20, P.G10), ("G20k", "G10k"))
        self.assertEqual(P.CKPT_STEPS, (2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000))

    def test_plan(self):
        labels = [f"{side}_s{s}" for side in P.AGREEING for s in P.SEEDS]
        plan = P.agreement_plan(labels)
        self.assertEqual(sorted(plan["Gstop_s2"]), ["E512pc20_s1", "E512pc20_s2", "E512pc20_s42", "Gstoppc20_s1",
                                                     "Gstoppc20_s42"])
        self.assertEqual(sorted(plan["Rstop_s2"]), ["Rstoppc20_s1", "Rstoppc20_s42"])
        self.assertEqual(sorted(plan["G6k_s2"]), ["G6kpc20_s1", "G6kpc20_s42"])
        self.assertEqual(len(plan["E512_s42"]), 2 + 3)  # its own side, then G_stop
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
            here = Path(tmp) / "stage280" / "curves"
            gp = P.gate_p(sc, finals, here)
            self.assertTrue(all(r["passes"] for r in gp.values()), gp)
            wrong = json.loads(json.dumps(sc))
            wrong["stops"]["42"] = 2000
            self.assertFalse(P.gate_p(wrong, finals, here)["42"]["passes"])
            changed = json.loads(json.dumps(curves[1]))
            changed[3]["heldout_loss"] += 0.01
            (here / "G_s1.json").write_text(json.dumps({"curve": changed}))
            gp = P.gate_p(sc, finals, here)
            self.assertFalse(gp["1"]["curve_file_equal"] or gp["1"]["passes"])
            self.assertTrue(gp["42"]["passes"] and gp["2"]["passes"])
        off = {s: json.loads(json.dumps(c)) for s, c in curves.items()}
        off[2][7]["heldout_loss"] += 0.002  # the log no longer agrees for seed 2
        gp = P.gate_p(sc, score251.finals_of(finals_text(off)))
        self.assertFalse(gp["2"]["log_agrees"] or gp["2"]["passes"])
        self.assertTrue(gp["42"]["log_agrees"] and gp["1"]["passes"])

    def test_gate_p_on_gs_logged_curve(self):
        """Stage 274's copied-back finals.txt (its job's grep of G's logs): eleven evaluations per seed, each
        three-decimal loss parsed, and they agree with the four-decimal curves in NOTES.md to the log's rounding."""
        finals = score251.finals_of((HERE.parent / "stage274" / "finals.txt").read_text())
        notes = {42: [0.0899, 0.0735, 0.0585, 0.0525, 0.0487, 0.0700, 0.0449, 0.0438, 0.0427, 0.0419],
                 1: [0.0895, 0.0679, 0.0592, 0.0544, 0.0518, 0.0473, 0.0506, 0.0437, 0.0457, 0.0453],
                 2: [0.0874, 0.0691, 0.0596, 0.0531, 0.0491, 0.0470, 0.0468, 0.0441, 0.0436, 0.0440]}
        for s in P.SEEDS:
            logged = {t: r["heldout"] for t, r in finals[P.G_RUN.format(s)].items() if isinstance(t, int) and "heldout" in r}
            self.assertEqual(sorted(logged), [0, *P.CKPT_STEPS])
            for t, x in zip(P.CKPT_STEPS, notes[s]):
                self.assertLessEqual(abs(logged[t] - x), P.ROUNDED + 1e-9, (s, t))


class EndToEnd(unittest.TestCase):
    """The cluster's score (curves, stopping points, export steps, the export check, memorisation, agreement; a stand-in
    anatomy block) and the PC's rules on stand-in exports: E512, R_stop and G's late checkpoints memorise, G's early
    ones barely."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.root = root
        cls.ids = stand_in(root, np.random.default_rng(280), MEMORISE)
        cls.curves = {s: curve_of(STOPS[s]) for s in P.SEEDS}
        write_curves(root, cls.curves)
        cls.anatomy_codes = {}

        def anatomy(codes, a):
            cls.anatomy_codes = dict(codes)
            return fake_anatomy({(P.GSTOP, P.G20, "whole"): -0.06, (P.GSTOP, P.RSTOP, "own"): 0.05})

        cls.score = root / "score.json"
        with mock.patch.object(P, "anatomy", anatomy):
            quiet(P.score, cls.score, SimpleNamespace(adni=str(root)))
        cls.sc = json.loads(cls.score.read_text())
        cls.finals = root / "finals.txt"
        cls.finals.write_text(finals_text(cls.curves))
        cls.curve_dir = root / "stage280" / "curves"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def own_gates(self):
        mem, cells = self.sc["memorisation"], self.sc["agreement"]["cells"]
        own = {"GATE_RM": {s: mem["E512"][str(s)]["own"]["drop"] for s in P.SEEDS},
               "GATE_RS": cells[f"{P.GSTOP}-E512"]["A"]["kernel"]["a"]["median"],
               "GATE_RG_DROPS": {side: {s: mem[side][str(s)]["own"]["drop"] for s in P.SEEDS} for side in (P.G20, P.G10)},
               "GATE_RG_A": cells[f"{P.G20}-E512"]["C"]["kernel"]["a"]["median"],
               "GATE_R272_DROPS": {s: mem[P.RSTOP][str(s)]["own"]["drop"] for s in P.SEEDS},
               "GATE_R272_A": cells[f"{P.RSTOP}-E512"]["C"]["kernel"]["a"]["median"]}
        return own

    def rules(self, score=None, finals=None, curve_dir="default", skip=(), **kw):
        with contextlib.ExitStack() as stack:
            for name, value in self.own_gates().items():
                if name not in skip:
                    stack.enter_context(mock.patch.object(P, name, value))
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
        want = {f"{P.GSIDE[t]}_s{s}": t for t in P.CKPT_STEPS for s in P.SEEDS}
        want.update({f"{P.RSTOP}_s{s}": t for s, t in P.R272_STOPS.items()})
        self.assertEqual(sc["steps"], want)
        for s in P.SEEDS:
            self.assertIn(f"Gstop_s{s}", sc["loaded"])
            self.assertIn(f"Rstop_s{s}", sc["loaded"])
        self.assertEqual({P.side_of(k) for k in self.anatomy_codes}, set(P.ANATOMY))
        self.assertTrue(self.anatomy_codes["Gstop_s1"].endswith("_scanonly_grid3_s1_step4k.npz"))
        self.assertTrue(self.anatomy_codes["Rstop_s1"].endswith("stage272/exports_ckpt/"
                                                                "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s1_step16k.npz"))

    def test_export_check(self):
        check = self.sc["export_check"]
        self.assertEqual(sorted(check), sorted(f"{side}_s{s}" for side in (P.G20, P.G10) for s in P.SEEDS))
        self.assertTrue(all(c["max_abs_difference"] == 0.0 and c["same_ids"] for c in check.values()))

    def test_memorisation_as_built(self):
        mem = self.sc["memorisation"]
        self.assertEqual(set(mem), set(P.MEMORISED))
        self.assertEqual(set(self.sc["memorisation_test"]), set(P.TEST_ONLY))
        for strong in ("E512", P.RSTOP, P.G20):
            self.assertGreater(P.median_drop(mem[strong]), P.median_drop(mem[P.GSTOP]) + 0.08, strong)
        self.assertLess(P.median_drop(mem["ae512"]), 0.1)

    def test_real_gates_stop_the_stand_in(self):
        v = quiet(P.rules, self.score, self.finals, self.curve_dir)
        self.assertEqual(v["answers"], {n: "not read (a gate fails)" for n in P.READINGS})
        self.assertFalse(v["gates"]["R_M"] or v["gates"]["R_G"] or v["gates"]["R_272"])

    def test_gate_rg_alone_stops_the_reading(self):
        v = self.rules(skip=("GATE_RG_DROPS",))
        g = v["gates"]
        self.assertTrue(g["R_M"] and g["R_S"] and g["R_A"] and g["R_272"])
        self.assertFalse(g["R_G"])
        self.assertEqual(v["answers"], {n: "not read (a gate fails)" for n in P.READINGS})

    def test_gate_r272_alone_stops_the_reading(self):
        v = self.rules(skip=("GATE_R272_DROPS",))
        g = v["gates"]
        self.assertTrue(g["R_M"] and g["R_S"] and g["R_A"] and g["R_G"])
        self.assertFalse(g["R_272"])
        self.assertEqual(v["answers"], {n: "not read (a gate fails)" for n in P.READINGS})

    def test_a_wrong_rstop_step_fails_gate_r272(self):
        path = self.altered("score_rstep.json", lambda sc: sc["steps"].update({"Rstop_s1": 8000}))
        v = self.rules(path)
        self.assertFalse(v["gates"]["R_272"])
        self.assertEqual(v["gates"]["R_272_values"]["steps"][1], 8000)
        self.assertEqual(v["answers"], {n: "not read (a gate fails)" for n in P.READINGS})

    def test_rules_at_the_stand_in_own_gates(self):
        v = self.rules()
        g = v["gates"]
        self.assertTrue(g["R_M"] and g["R_S"] and g["R_A"] and g["R_G"] and g["R_272"] and g["A"])
        self.assertTrue(all(g["T"].values()))
        self.assertTrue(all(r["passes"] for r in g["P"].values()))
        self.assertEqual(g["kept"], list(P.SEEDS))
        one, two, three = (v["readings"][n] for n in ("1", "2", "3"))
        self.assertEqual((one["reference"], two["reference"], three["reference"]), ("E512", "Rstop", "G20k"))
        self.assertTrue(all(r["rule_b"] == "less memorisation" for r in (one, two, three)))
        self.assertEqual(one["rule_m"], two["rule_m"])
        self.assertEqual(three["rule_a"]["whole"], "costs anatomy")
        self.assertIn("anatomy (whole)", three["named"])
        self.assertEqual(two["rule_a"]["own"], "gains anatomy")
        self.assertEqual(one["named"], [])
        self.assertTrue(v["answers"]["1"].startswith("scan only with the coarser grid and early stopping "))
        self.assertTrue(v["answers"]["2"].startswith("the coarser grid on scan only with early stopping "))
        self.assertTrue(v["answers"]["3"].startswith("early stopping on scan only with the coarser grid "))

    def test_trajectory(self):
        traj, below = P.trajectory(self.sc)
        self.assertEqual([r["step"] for r in traj], list(P.CKPT_STEPS))
        self.assertTrue(below is None or below <= 8000)
        self.assertTrue(all(r["rule_m"] == "memorised" for r in traj if r["step"] > 8000))
        self.assertTrue(all(r["a"] is not None and r["participation"] is not None for r in traj))

    def test_gate_t_with_one_seed(self):
        path = self.altered("score_one.json", lambda sc: sc.update(
            loaded=[k for k in sc["loaded"] if not (P.side_of(k) == "G8k" and not k.endswith("_s42"))]))
        v = self.rules(path)
        self.assertFalse(v["gates"]["T"]["G"])
        self.assertEqual(v["gates"]["kept"], [42])
        self.assertEqual(v["answers"], {n: "not read (a gate fails)" for n in P.READINGS})

    def test_a_wrong_step_drops_that_seed(self):
        path = self.altered("score_step.json", lambda sc: sc["steps"].update({"G14k_s1": 12000}))
        v = self.rules(path)
        self.assertEqual(v["gates"]["kept"], [42, 2])
        self.assertEqual(v["readings"]["1"]["seeds"], [42, 2])

    def test_a_wrong_pick_drops_that_seed(self):
        path = self.altered("score_pick.json", lambda sc: sc["stops"].update({"42": 2000}))
        v = self.rules(path)
        self.assertFalse(v["gates"]["P"]["42"]["passes"])
        self.assertEqual(v["readings"]["3"]["seeds"], [1, 2])

    def test_g_that_never_stops_early(self):
        falling = {s: curve_of(None) for s in P.SEEDS}

        def change(sc):
            sc["curves"] = {str(s): c for s, c in falling.items()}
            sc["stops"] = {str(s): 20000 for s in P.SEEDS}

        path = self.altered("score_late.json", change)
        finals = self.root / "finals_late.txt"
        finals.write_text(finals_text(falling))
        v = self.rules(path, finals, None)
        self.assertEqual(v["answers"]["3"], "early stopping on scan only with the coarser grid does not stop early")
        self.assertNotIn("3", v["readings"])
        self.assertIn("1", v["readings"])
        self.assertIn("2", v["readings"])


if __name__ == "__main__":
    unittest.main()
