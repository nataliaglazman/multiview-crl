"""Tests for score253.py (torch-free; PC), on made-up values and end to end on stand-in exports (no ADNI data):
  PYTHONPATH=<stage253>:<stage187>:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
  python -m unittest test_score253
"""

import contextlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import adni_anchors
import core240 as C
import core246 as K
import own_parts
import score253 as X
import seed_stability as S
import shared_measures

HERE = Path(__file__).resolve().parent
STAGE246_MARGINS = HERE.parent / "stage246" / "sim" / "margins.json"


def summ(point, lo=None, hi=None):
    lo = point - 0.02 if lo is None else lo
    hi = point + 0.02 if hi is None else hi
    return {"point": point, "lo": lo, "hi": hi}


def arm_row(a_new):
    d = {"median": a_new, "min": a_new, "max": a_new, "n": 6, "P": a_new, "linear": a_new}
    return {"a_new": d, "s": dict(d, median=a_new - 0.1), "w": dict(d, median=a_new - 0.05),
            "scan_specific": summ(0.1), "s_over_w": summ(0.9),
            "directions": {"0.9": {"median": 3.0}, "0.5": {"median": 8.0}}}


def fake_score(d_a=0.0, d_m=(0.0, 0.0), c_a=0.658262, c_m=(0.186154, 0.093520), d_a_ci=0.02, d_m_ci=0.004):
    loaded = [f"{x}_s{s}" for x in X.ARMS for s in X.SEEDS]
    deltas = {"G": {"A": summ(d_a, d_a - d_a_ci, d_a + d_a_ci), "s": summ(0.0), "R": summ(0.0)},
              "C": {"A": summ(0.0), "s": summ(0.0), "R": summ(0.0)}}
    arms = {x: arm_row(0.66) for x in ("G", "CV")}
    arms["C"] = arm_row(c_a)
    arms["C"]["s"]["median"] = 0.565616
    anatomy = {}
    for t, (table, _) in enumerate(C.TABLES):
        m = {g: {C.RULE_SET: summ(0.15)} for g in ("CV", "image")}
        m["C"] = {C.RULE_SET: summ(c_m[t])}
        m["G"] = {C.RULE_SET: summ(0.15 + d_m[t])}
        delta = {"M": {C.RULE_SET: summ(d_m[t], d_m[t] - d_m_ci, d_m[t] + d_m_ci)},
                 "M_C": {C.RULE_SET: summ(0.0)}}
        anatomy[table] = {"readable": 40, "M": m, "delta": delta}
    return {"subjects": {"train": 1121, "new": 431}, "missing": [], "loaded": loaded,
            "new": {"arms": arms, "deltas": deltas}, "split": {}, "anatomy": anatomy}


def rebuild_line(step, n=X.MAIN_ROWS):
    return (f"step {step:5d} rebuild gauge recomputed over {n} training subjects; running statistics from it: T1 mean "
            f"shift median 0.210 p90 0.650 SD, FLAIR mean shift median 0.180 p90 0.520 SD")


def finals_text(first=9.0, last=0.02, steps=X.REBUILDS, n=X.MAIN_ROWS, seeds=X.SEEDS):
    lines = []
    for s in seeds:
        run = X.RUN_G.format(s)
        lines += [f"{run}: {rebuild_line(t, n)}" for t in steps]
        lines += [f"{run}: step    50 global {first:.3f} predict 0.900 0.85s/step",
                  f"{run}: step 20000 global {last:.3f} predict 0.300 0.80s/step",
                  f"{run}: step 20000 val top-1 0.910 (train 1.000) top-1@32 0.990 | GAP top-1 0.100 | held-out loss "
                  f"0.420 | rank T1 15.0 FLAIR 14.0 | unit r 0.50 | global 0.020"]
    return "\n".join(lines) + "\n"


MARGINS = {"m_A": 0.0685, "m_s": 0.0673, "m_R": 0.0857, "m_M_whole": 0.01, "m_M_own": 0.01}


class Rules(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_rules(self, sc, finals=None):
        (self.dir / "score.json").write_text(json.dumps(sc))
        (self.dir / "finals.txt").write_text(finals_text() if finals is None else finals)
        with contextlib.redirect_stdout(io.StringIO()):
            return X.rules(self.dir / "score.json", finals_path=self.dir / "finals.txt",
                           summary_path=self.dir / "rules.txt", margins=MARGINS)

    def test_readings(self):
        cases = {
            "none": dict(d_a=0.01, d_m=(0.002, -0.003)),
            "better": dict(d_a=0.08, d_m=(0.0, 0.0)),
            "better_by_anatomy": dict(d_a=0.0, d_m=(0.02, 0.0)),
            "worse": dict(d_a=-0.08, d_m=(0.0, 0.0)),
            "worse_by_anatomy": dict(d_a=0.0, d_m=(0.0, -0.02)),
            "mixed": dict(d_a=0.08, d_m=(-0.02, 0.0)),
        }
        want = {"none": ("level", "none"), "better": ("more", "better"), "better_by_anatomy": ("level", "better"),
                "worse": ("less", "worse"), "worse_by_anatomy": ("level", "worse"), "mixed": ("more", "described")}
        for name, kw in cases.items():
            with self.subTest(name):
                out = self.run_rules(fake_score(**kw))
                self.assertTrue(out["gates_pass"])
                self.assertEqual((out["A"], out["reading"]), want[name])
        text = (self.dir / "rules.txt").read_text()
        self.assertIn("RULE A: THE EXPORT'S GAUGE, MORE AGREEMENT", text)
        self.assertIn("RULE M (whole table): LESS", text)
        self.assertTrue((self.dir / "rules.json").exists())

    def test_described_beside_level(self):
        """A verdict whose interval crosses its margin reads "described", and so does the reading together."""
        out = self.run_rules(fake_score(d_a=0.07, d_a_ci=0.08))
        self.assertEqual((out["A"], out["reading"]), ("described", "described"))
        out = self.run_rules(fake_score(d_m=(0.012, 0.0), d_m_ci=0.015))
        self.assertEqual((out["M"]["whole"], out["reading"]), ("described", "described"))

    def test_reading_words(self):
        self.assertEqual(X.reading(["level", "level", "level"]), "none")
        self.assertEqual(X.reading(["more", "described", "level"]), "better")
        self.assertEqual(X.reading(["less", "level", "described"]), "worse")
        self.assertEqual(X.reading(["level", "level", "not read"]), "described")
        self.assertEqual(X.reading(["more", "less", "level"]), "described")

    def test_gates(self):
        missing = tuple(t for t in X.REBUILDS if t != 9501)
        cases = {
            "G": dict(sc=fake_score(c_a=0.658262 + 0.003)),
            "G_M": dict(sc=fake_score(c_m=(0.186154, 0.093520 - 0.0025))),
            "R_missing_line": dict(finals=finals_text(steps=missing)),
            "R_extra_line": dict(finals=finals_text(steps=X.REBUILDS + (20000,))),
            "R_other_subjects": dict(finals=finals_text(n=560)),
            "R_no_lines": dict(finals=finals_text(steps=())),
            "L": dict(finals=finals_text(first=0.03, last=0.02)),
        }
        for name, kw in cases.items():
            with self.subTest(name):
                out = self.run_rules(kw.pop("sc", fake_score()), **kw)
                self.assertFalse(out["gates_pass"])
                self.assertNotIn("A", out)
                self.assertIn("A GATE FAILS: nothing is read.", (self.dir / "rules.txt").read_text())
        sc = fake_score()
        sc["loaded"] = [k for k in sc["loaded"] if k not in ("G_s1", "G_s2")]
        out = self.run_rules(sc)
        self.assertFalse(out["gates"]["T"])
        sc = fake_score()  # two G seeds are enough (gate T), and gates R and L read the loaded seeds only
        sc["loaded"] = [k for k in sc["loaded"] if k != "G_s2"]
        out = self.run_rules(sc, finals=finals_text(seeds=(42, 1)))
        self.assertTrue(out["gates_pass"])

    def test_unrecorded_margins_refuse(self):
        (self.dir / "score.json").write_text(json.dumps(fake_score()))
        saved, X.MARGINS = X.MARGINS, None
        try:
            with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
                X.rules(self.dir / "score.json")
        finally:
            X.MARGINS = saved


class Finals(unittest.TestCase):
    def test_parse(self):
        f = X.finals_of(finals_text())
        rec = f[X.RUN_G.format(42)]
        self.assertEqual(tuple(sorted(rec["rebuilds"])), X.REBUILDS)
        self.assertEqual(len(X.REBUILDS), 40)
        self.assertEqual(rec["rebuilds"][1], {"n": 1121, "T1": {"median": 0.21, "p90": 0.65},
                                              "FLAIR": {"median": 0.18, "p90": 0.52}})
        self.assertEqual(rec[50]["train"], {"global": 9.0, "predict": 0.9})
        self.assertEqual(rec[20000]["train"]["global"], 0.02)
        self.assertEqual(rec[20000]["top1_new"], 0.91)
        self.assertEqual(rec[20000]["heldout"], 0.42)

    def test_real_lines(self):
        """Gate L's lines and the described ones as a real job wrote them (stage 233's finals, aggregates on the PC)."""
        f = X.finals_of((HERE.parent / "stage233" / "finals.txt").read_text())
        rec = f["adni_n4_96_codebatch_predict1_c20_20k_j3_half_s42"]
        self.assertEqual(rec[50]["train"], {"global": 8.561, "predict": 0.907})
        self.assertEqual(rec[20000]["train"], {"global": 0.012, "predict": 0.41})
        self.assertEqual((rec[20000]["top1_new"], rec[20000]["top1_train"], rec[20000]["heldout"]), (0.842, 1.0, 0.519))
        self.assertNotIn("rebuilds", rec)

    def test_trainer_format(self):
        """The trainer's own f-string, filled in, is what REBUILD reads."""
        src = (HERE / "warm.py").read_text()
        self.assertIn('print(f"step {step:5d} rebuild gauge recomputed over {len(train)} training subjects; running '
                      'statistics "\n                      f"from it: {gauge_offsets(pool, gauge_pool)}", flush=True)', src)
        self.assertIn('parts.append(f"{name} mean shift median {np.median(shift):.3f} p90 {np.percentile(shift, 90):.3f}'
                      ' SD")', src)
        self.assertIn('return ", ".join(parts)', src)
        self.assertIsNotNone(X.REBUILD.match(rebuild_line(19501)))
        self.assertIsNone(X.TRAIN_LOSS.match(rebuild_line(1)))
        self.assertIsNone(X.TOP1.match(rebuild_line(1)))


class Names(unittest.TestCase):
    def test_job_names(self):
        job = (HERE / "job_train253.sh").read_text()
        self.assertIn("RUN=" + X.RUN_G.format("$SEED") + "\n", job)
        self.assertIn('"$O/exports/$RUN.npz"', job)
        self.assertIn("--rebuild-gauge recomputed", job)
        self.assertEqual(X.RUNS["G"], "stage253/exports/" + X.RUN_G + ".npz")
        score_job = (HERE / "job_s253_score.sh").read_text()
        self.assertIn("run=" + X.RUN_G.format("$s") + "\n", score_job)
        for run in (X.RUN_CV, X.RUN_C):
            self.assertIn(run.format("$s"), score_job)

    def test_plan(self):
        present = {f"{g}_s{s}" for g in X.ARMS for s in X.SEEDS} | {"image"}
        groups, contrasts = X.plan(present)
        self.assertEqual(set(contrasts), set(X.CONTRASTS))
        groups, contrasts = X.plan({"G_s42", "CV_s42", "CV_s1", "image"})
        self.assertNotIn("G", groups)
        self.assertEqual(contrasts, {})


class Recorded(unittest.TestCase):
    def test_margins(self):
        self.assertEqual(set(X.MARGINS), {"m_A", "m_s", "m_R", "m_M_whole", "m_M_own"})
        self.assertEqual(X.MARGINS, json.loads(STAGE246_MARGINS.read_text())["margins"])
        notes = (HERE / "NOTES.md").read_text()
        for k, v in X.MARGINS.items():
            self.assertIn(f"{k} {v:.4f}", notes, f"NOTES.md does not record {k}")
            self.assertGreaterEqual(v, K.FLOORS["m_M" if k.startswith("m_M") else k])


class Agreement(unittest.TestCase):
    def test_same_as_core246(self):
        rng = np.random.default_rng(0)
        n, d = 60, 4
        z = rng.standard_normal((n, d))
        new = {}
        for a, arm in enumerate(("G", "CV")):
            for s in X.SEEDS:
                q, _ = np.linalg.qr(rng.standard_normal((d, d)))
                new[f"{arm}_s{s}"] = np.stack([0.8 * z @ q + rng.standard_normal((n, d)) * (0.4 + 0.2 * a)
                                               for _ in range(2)])
        folds, counts = S.fold_list(n), S.counts_of(n, boot=40)
        mine, _ = X.agreement(new, ["G", "CV"], folds, counts)
        theirs = K.agreement(new, ["G", "CV"], "CV", folds, counts)
        for x in mine["arms"]:
            self.assertEqual(set(mine["arms"][x].pop("directions")), {"0.9", "0.5"})
        self.assertEqual(json.dumps(mine, sort_keys=True), json.dumps(theirs, sort_keys=True))
        self.assertIn("G", mine["deltas"])


# --- end to end on stand-in exports ----------------------------------------------------------------------------------

N_TRAIN, N_VAL, N_TEST, UNITS, LATENT, MEASURES = 300, 90, 70, 20, 8, 6


def stand_in(root, g_noise=0.5, seed=0):
    """Exports for every label of X.paths, made-up subject labels: one latent z, each code a seed's mixing of it plus
    noise (G's ``g_noise``, everyone else's 0.5); measures that z sets, and an image that reads them."""
    rng = np.random.default_rng(seed)
    n = N_TRAIN + N_VAL + N_TEST
    ids = np.array([f"standin{i:04d}" for i in range(n)])
    z = rng.standard_normal((n, LATENT))
    for label, path in X.paths(root).items():
        noise = g_noise if S.side_of(label) == "G" else 0.5
        code = np.stack([z @ rng.standard_normal((LATENT, UNITS)) + noise * rng.standard_normal((n, UNITS))
                         for _ in range(2)])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids_train=ids[:N_TRAIN], ids_val=ids[N_TRAIN:N_TRAIN + N_VAL], ids_test=ids[N_TRAIN + N_VAL:],
                 code_train=code[:, :N_TRAIN], code_val=code[:, N_TRAIN:N_TRAIN + N_VAL],
                 code_test=code[:, N_TRAIN + N_VAL:])
    measures = z[:, :3] @ rng.standard_normal((3, MEASURES)) + 0.5 * rng.standard_normal((n, MEASURES))
    image = np.stack([np.hstack([measures, rng.standard_normal((n, 10))]) for _ in range(2)])
    return ids, measures, image


def patched(ids, measures, image):
    """The stage 187 entry points score() calls directly, on the stand-in (core240's own calls stay real)."""
    rows_tr, rows_he = np.arange(0, N_TRAIN, 2), np.arange(0, N_VAL + N_TEST, 2)

    def representations(found, _a, _b, _bank2):
        reps = {}
        for label, path in found.items():
            with np.load(path) as d:
                reps[label] = (None, None, None, d["code_train"],
                               np.concatenate([d["code_val"], d["code_test"]], axis=1))
        reps["image"] = (None, None, None, image[:, :N_TRAIN], image[:, N_TRAIN:])
        return reps, (ids[:N_TRAIN], ids[N_TRAIN:])

    def table(_raw, _cols, train_ids, new_ids, _main):
        names = [f"measure{j}" for j in range(MEASURES)]
        return (names, rows_tr, rows_he, measures[:N_TRAIN][rows_tr], measures[N_TRAIN:][rows_he], None, None)

    return [mock.patch.object(adni_anchors, "representations", representations),
            mock.patch.object(adni_anchors, "load_anchors", lambda *a, **k: ({}, set(), None)),
            mock.patch.object(shared_measures, "raw_measures", lambda *a, **k: (None, None, None)),
            mock.patch.object(own_parts, "table", table)]


class Args:
    def __init__(self, root):
        self.adni, self.bank2, self.anchors, self.freesurfer, self.manifest = root, None, None, None, None


class EndToEnd(unittest.TestCase):
    def run_score(self, tmp, g_noise):
        ids, measures, image = stand_in(tmp / "adni", g_noise=g_noise)
        with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
            for p in patched(ids, measures, image):
                stack.enter_context(p)
            X.score(tmp / "score.json", Args(tmp / "adni"))
        return json.loads((tmp / "score.json").read_text())

    def test_score_and_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sc = self.run_score(tmp, g_noise=0.5)
            self.assertEqual(sc["subjects"]["train"], N_TRAIN)
            self.assertEqual(sc["subjects"]["new"], N_VAL + N_TEST)
            self.assertEqual(len(sc["loaded"]), 9)
            for arm in X.ARMS:
                row = sc["new"]["arms"][arm]
                self.assertEqual((row["a_new"]["n"], row["s"]["n"], row["w"]["n"]), (6, 6, 3))
            self.assertEqual(set(sc["new"]["deltas"]), {"G", "C"})
            self.assertEqual(set(sc["split"]), {"G", "CV"})
            for table, _ in C.TABLES:
                self.assertEqual(set(sc["anatomy"][table]["delta"]), {"M", "M_C"})
                self.assertTrue(np.isfinite(sc["anatomy"][table]["M"]["CV"][C.RULE_SET]["point"]))
            # the stand-in's measures are three latents' mixtures, so only the whole table reads well (own parts at
            # k = 5 of six measures are mostly noise)
            self.assertGreater(sc["anatomy"]["whole"]["M"]["CV"][C.RULE_SET]["point"], 0.05)
            (tmp / "finals.txt").write_text(finals_text())
            with contextlib.redirect_stdout(io.StringIO()):
                out = X.rules(tmp / "score.json", tmp / "finals.txt", tmp / "rules.txt")
            self.assertTrue(out["gates"]["T"] and out["gates"]["R"] and out["gates"]["L"])
            self.assertFalse(out["gates"]["G"])  # stand-in codes do not reproduce stage 219's and 240's C
            text = (tmp / "rules.txt").read_text()
            self.assertIn("A GATE FAILS", text)
            self.assertIn("G's rebuilds", text)
            everything = text + (tmp / "score.json").read_text()
            self.assertNotRegex(everything, r"[0-9]{3}_S_[0-9]{3,5}")
            self.assertNotIn("standin0", everything)

    def test_planted_noise_lowers_g(self):
        """G drawn noisier than CV: agreement and anatomy both fall, with intervals below 0."""
        with tempfile.TemporaryDirectory() as tmp:
            sc = self.run_score(Path(tmp), g_noise=2.0)
            d = sc["new"]["deltas"]["G"]["A"]
            self.assertLess(d["point"], -0.1)
            self.assertLess(d["hi"], 0)
            self.assertLess(abs(sc["new"]["deltas"]["C"]["A"]["point"]), 0.1)
            m = sc["anatomy"]["whole"]["delta"]["M"][C.RULE_SET]
            self.assertLess(m["point"], -0.02)
            self.assertLess(m["hi"], 0)


if __name__ == "__main__":
    unittest.main()
