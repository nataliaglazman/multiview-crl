"""Tests for score246.py (torch-free; PC):
  PYTHONPATH=<stage246>:<stage240>:<stage187>:<stage219>:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
  python -m unittest test_score246
"""

import contextlib
import csv
import io
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

import core240 as C
import core246 as K
import score246 as X
import seed_stability as S

HERE = Path(__file__).resolve().parent
SHA = "ab" * 32
EXTRA_DIR = "out/burden_feasibility_20261102/adni/stage246/extra/bank"


def codes_for(arms, n, d, seed=0, shared=0.8):
    """Codes on n subjects: each arm's seeds carry one latent through seed-specific rotations, plus noise."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, d))
    out = {}
    for a, arm in enumerate(arms):
        for s in X.SEEDS:
            q, _ = np.linalg.qr(rng.standard_normal((d, d)))
            views = [shared * z @ q + rng.standard_normal((n, d)) * (0.4 + 0.2 * a) for _ in range(2)]
            out[f"{arm}_s{s}"] = np.stack(views)
    return out


def summ(point, lo=None, hi=None):
    lo = point - 0.02 if lo is None else lo
    hi = point + 0.02 if hi is None else hi
    return {"point": point, "lo": lo, "hi": hi}


def arm_row(a_new):
    d = {"median": a_new, "min": a_new, "max": a_new, "n": 6, "P": a_new, "linear": a_new}
    return {"a_new": d, "s": dict(d, median=a_new - 0.1), "w": dict(d, median=a_new - 0.05),
            "scan_specific": summ(0.1), "s_over_w": summ(0.9),
            "directions": {"0.9": {"median": 3.0}, "0.5": {"median": 8.0}}}


def fake_score(d_a=0.05, d_r=0.0, d_m=(0.02, 0.0), d_a50=None, c_a=0.658262, c_m=(0.186154, 0.093520),
               j=(0.02, 0.005)):
    loaded = [f"{x}_s{s}" for x in ("B", "B50", "CV", "C", "H") for s in X.SEEDS]
    deltas = {"B": {"A": summ(d_a), "s": summ(0.0), "R": summ(d_r)},
              "C": {"A": summ(0.0), "s": summ(0.0), "R": summ(0.0)}}
    if d_a50 is not None:
        deltas["B50"] = {"A": summ(d_a50), "s": summ(0.0), "R": summ(0.0)}
    arms = {x: arm_row(0.6) for x in ("B", "B50", "CV", "H")}
    arms["C"] = arm_row(c_a)
    arms["C"]["s"]["median"] = 0.565616
    anatomy = {}
    for t, (table, _) in enumerate(C.TABLES):
        m = {g: {C.RULE_SET: summ(0.15)} for g in ("B", "B50", "CV", "H", "B_S", "B_O", "B_J", "B_J20", "image")}
        m["C"] = {C.RULE_SET: summ(c_m[t])}
        m["B"] = {C.RULE_SET: summ(0.15 + d_m[t])}
        delta = {c: {C.RULE_SET: summ(0.0)} for c in X.CONTRASTS}
        delta["M"] = {C.RULE_SET: summ(d_m[t])}
        delta["K"] = {C.RULE_SET: summ(-0.002, -0.006, 0.002)}
        delta["J"] = {C.RULE_SET: summ(j[0], j[0] - 0.008, j[0] + 0.008)}
        delta["J20"] = {C.RULE_SET: summ(j[1], j[1] - 0.008, j[1] + 0.008)}
        anatomy[table] = {"readable": 40, "M": m, "delta": delta}
    return {"subjects": {"train": 1121, "new": 431}, "missing": [], "loaded": loaded,
            "new": {"arms": arms, "deltas": deltas}, "split": {}, "anatomy": anatomy}


def finals_text(rows=1600, sha=SHA, first=4.0, last=1.5, order=246, total=None):
    total = X.MAIN_ROWS + rows if total is None else total
    lines = []
    for s in X.SEEDS:
        run = X.RUN_B.format(s)
        lines += [f"{run}: step    50 global {first:.3f} predict 0.900 0.85s/step",
                  f"{run}: step 20000 global {last:.3f} predict 0.300 0.80s/step",
                  f"{run}: step 20000 val top-1 0.210 (train 0.400) top-1@32 0.700 | GAP top-1 0.100 | held-out loss "
                  f"2.100 | rank T1 15.0 FLAIR 14.0 | unit r 0.50 | global 1.500",
                  f"{run}: extra bank: {rows} rows from {EXTRA_DIR} (sha256 {sha}); training set {X.MAIN_ROWS} + {rows} "
                  f"= {total} rows, order seed {order}"]
    return "\n".join(lines) + "\n"


MARGINS = {"m_A": 0.03, "m_s": 0.03, "m_R": 0.02, "m_M_whole": 0.01, "m_M_own": 0.01}
GATES_OK = {"P": {"built": True, "pass": True}, "E": {"pass": True, "rows": 1600, "sha256": SHA}}


class Rules(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_rules(self, sc, gates=GATES_OK, finals=None, gate_e=None):
        (self.dir / "score.json").write_text(json.dumps(sc))
        (self.dir / "gates.json").write_text(json.dumps(gates))
        (self.dir / "finals.txt").write_text(finals_text() if finals is None else finals)
        with contextlib.redirect_stdout(io.StringIO()):
            return X.rules(self.dir / "score.json", self.dir / "gates.json", finals_path=self.dir / "finals.txt",
                           summary_path=self.dir / "rules.txt", margins=MARGINS,
                           gate_e={"rows": 1600, "sha256": SHA} if gate_e is None else gate_e)

    def test_reading(self):
        out = self.run_rules(fake_score(d_a=0.05, d_r=0.0, d_m=(0.03, 0.0)))
        self.assertTrue(out["gates_pass"])
        self.assertEqual(out["A"], "more")
        self.assertNotIn("R", out)  # correction 3: described only
        self.assertEqual(out["reading"], X.READING_A["more"])
        self.assertEqual(out["M"], {"whole": "more", "own": "level"})
        self.assertEqual(out["J"]["whole"]["J"], "adds")
        self.assertEqual(out["J"]["whole"]["S_J"], True)
        self.assertNotIn("equal_passes", out)  # no step-50,000 exports: not read
        text = (self.dir / "rules.txt").read_text()
        self.assertIn("RULE A: MORE PEOPLE, MORE AGREEMENT", text)
        self.assertIn("R, described only (correction 3)", text)
        self.assertNotIn("RULE R", text)
        out = self.run_rules(fake_score(d_a=0.0))
        self.assertEqual((out["A"], out["reading"]), ("level", K.READINGS["none"]))
        self.assertTrue((self.dir / "rules.json").exists())

    def test_equal_passes_one_way(self):
        out = self.run_rules(fake_score(d_a=0.0, d_a50=0.06))
        self.assertEqual((out["A"], out["equal_passes"]), ("level", "more people raise agreement at equal passes"))
        out = self.run_rules(fake_score(d_a=0.05, d_a50=0.0))  # the other way round reads nothing
        self.assertEqual(out["equal_passes"], "described")

    def test_j20_fallback(self):
        sc = fake_score(j=(0.02, 0.005))
        for table in sc["anatomy"].values():
            table["M"]["B_J"] = {C.RULE_SET: summ(0.10)}
            table["M"]["B_J20"] = {C.RULE_SET: summ(0.15)}
        out = self.run_rules(sc)
        self.assertEqual(out["J"]["whole"]["S_J"], False)
        self.assertEqual((out["J"]["whole"]["J read with"], out["J"]["whole"]["J"]), ("J20", "adds nothing"))

    def test_gates(self):
        cases = {
            "G": dict(sc=fake_score(c_a=0.658262 + 0.003)),
            "G_M": dict(sc=fake_score(c_m=(0.186154, 0.093520 - 0.0025))),
            "P": dict(gates={**GATES_OK, "P": {"built": False, "pass": False}}),
            "E_sha": dict(finals=finals_text(sha="cd" * 32)),
            "E_rows": dict(finals=finals_text(rows=1599)),
            "E_order": dict(finals=finals_text(order=1)),
            "E_file": dict(gates={**GATES_OK, "E": {"pass": True, "rows": 1600, "sha256": "cd" * 32}}),
            "E_unrecorded": dict(gate_e={"rows": None, "sha256": None}),
            "L": dict(finals=finals_text(first=2.0, last=1.5)),
        }
        for name, kw in cases.items():
            with self.subTest(name):
                out = self.run_rules(kw.pop("sc", fake_score()), **kw)
                self.assertFalse(out["gates_pass"])
                self.assertNotIn("A", out)
                self.assertIn("A GATE FAILS: nothing is read.", (self.dir / "rules.txt").read_text())
        sc = fake_score()
        sc["loaded"] = [k for k in sc["loaded"] if k not in ("B_s1", "B_s2")]
        out = self.run_rules(sc)
        self.assertFalse(out["gates"]["T"])

    def test_unrecorded_margins_refuse(self):
        (self.dir / "score.json").write_text(json.dumps(fake_score()))
        (self.dir / "gates.json").write_text(json.dumps(GATES_OK))
        saved, X.MARGINS = X.MARGINS, None
        try:
            with self.assertRaises(SystemExit), contextlib.redirect_stdout(io.StringIO()):
                X.rules(self.dir / "score.json", self.dir / "gates.json")
        finally:
            X.MARGINS = saved


class Finals(unittest.TestCase):
    def test_parse(self):
        f = X.finals_of(finals_text())
        rec = f[X.RUN_B.format(42)]
        self.assertEqual(rec[50]["train"], {"global": 4.0, "predict": 0.9})
        self.assertEqual(rec[20000]["train"]["global"], 1.5)
        self.assertEqual(rec[20000]["top1_new"], 0.21)
        self.assertEqual(rec[20000]["heldout"], 2.1)
        self.assertEqual(rec["extra"], {"rows": 1600, "dir": EXTRA_DIR, "sha256": SHA, "main": 1121, "total": 2721,
                                        "order_seed": 246})

    def test_trainer_format(self):
        """The trainer's own f-string, filled in, is what EXTRA reads (and job_train246.sh's EXTRA_LINE)."""
        src = (HERE / "warm.py").read_text()
        m = re.search(r'f"extra bank: \{n_extra\} rows from \{a\.extra_bank\} \(sha256 \{digest\}\); training set '
                      r'\{main_rows\} \+ \{n_extra\}"\s*f" = \{len\(train\)\} rows, order seed \{EXTRA_ORDER_SEED\}"', src)
        self.assertIsNotNone(m)
        self.assertIn("EXTRA_ORDER_SEED = 246", src)
        job = (HERE / "job_train246.sh").read_text()
        self.assertIn('EXTRA_LINE="extra bank: $ROWS rows from $EXTRA (sha256 $SHA); training set $MAIN_ROWS + $ROWS = '
                      '$TOTAL rows, order seed 246"', job)
        line = f"extra bank: 7 rows from {EXTRA_DIR} (sha256 {SHA}); training set 1121 + 7 = 1128 rows, order seed 246"
        self.assertIsNotNone(X.EXTRA.match(line))


class Names(unittest.TestCase):
    def test_job_names(self):
        job = (HERE / "job_train246.sh").read_text()
        self.assertIn("RUN=" + X.RUN_B.format("$SEED") + "\n", job)
        self.assertIn("CV=" + X.RUN_CV.format("$SEED") + "\n", job)
        self.assertIn('"$O/exports/$RUN.npz"', job)
        self.assertIn('"$O/exports_20k/${RUN}_step20k.npz"', job)
        self.assertIn('"$O/extra_codes/${RUN}_step20k.npz"', job)
        self.assertIn('"$O/extra_codes/$CV.npz"', job)
        self.assertEqual(X.RUNS["B"], "stage246/exports_20k/" + X.RUN_B + "_step20k.npz")
        self.assertEqual(X.RUNS["B50"], "stage246/exports/" + X.RUN_B + ".npz")
        self.assertIn(f"MAIN_ROWS={X.MAIN_ROWS}\n", job)
        score_job = (HERE / "job_s246_score.sh").read_text()
        self.assertIn("run=" + X.RUN_B.format("$s") + "\n", score_job)

    def test_plan(self):
        present = {f"{g}_s{s}" for g in X.ARMS for s in X.SEEDS} | {"image", "B_J", "B_J20"}
        present |= {f"B_{p}_s{s}" for p in "SO" for s in X.SEEDS}
        groups, contrasts = X.plan(present)
        self.assertEqual(set(contrasts), set(X.CONTRASTS))
        self.assertEqual(groups["B_J"], ["B_J"])
        groups, contrasts = X.plan({"B_s42", "CV_s42", "CV_s1", "image"})
        self.assertNotIn("B", groups)
        self.assertEqual(contrasts, {})


class Recorded(unittest.TestCase):
    def test_margins(self):
        self.assertEqual(set(X.MARGINS), {"m_A", "m_s", "m_R", "m_M_whole", "m_M_own"})
        notes = (HERE / "NOTES.md").read_text()
        for k, v in X.MARGINS.items():
            self.assertIn(f"{k} {v:.4f}", notes, f"NOTES.md does not record {k}")
            self.assertGreaterEqual(v, K.FLOORS["m_M" if k.startswith("m_M") else k])
        path = HERE / "sim" / "margins.json"
        if path.exists():  # run_sim246.sh writes it after Mfine; submit_s246.sh requires it
            self.assertEqual(X.MARGINS, json.loads(path.read_text())["margins"])

    def test_gate_e(self):
        if X.GATE_E["sha256"] is None:
            self.assertIsNone(X.GATE_E["rows"])
            return
        notes = (HERE / "NOTES.md").read_text()
        self.assertIn(X.GATE_E["sha256"], notes)
        self.assertIn(f"{X.GATE_E['rows']:,} rows", notes)


class Agreement(unittest.TestCase):
    def test_same_as_core246(self):
        n = 60
        new = codes_for(("B", "CV"), n, 4)
        folds, counts = S.fold_list(n), S.counts_of(n, boot=40)
        mine, _ = X.agreement(new, ["B", "CV"], folds, counts)
        theirs = K.agreement(new, ["B", "CV"], "CV", folds, counts)
        for x in mine["arms"]:
            self.assertEqual(set(mine["arms"][x].pop("directions")), {"0.9", "0.5"})
        self.assertEqual(json.dumps(mine, sort_keys=True), json.dumps(theirs, sort_keys=True))
        self.assertIn("B", mine["deltas"])


class Cohorts(unittest.TestCase):
    def test_readability(self):
        rng = np.random.default_rng(1)
        y = np.repeat(np.array(["a", "b", "c"]), 30)
        x = rng.standard_normal((90, 4)) + 3 * (y[:, None] == np.array(["a", "b", "c", "a"])[None, :])
        r = X.readability(x, y, permutations=3, jobs=1)
        self.assertGreater(r["balanced_accuracy"], 0.9)
        self.assertLess(r["null_mean"], 0.6)
        flat = X.readability(rng.standard_normal((90, 4)), y, permutations=3, jobs=1)
        self.assertLess(flat["balanced_accuracy"], 0.6)

    def test_cohorts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            extra = root / "stage246" / "extra"
            (extra / "bank").mkdir(parents=True)
            (root / "stage246" / "extra_codes").mkdir()
            folders = ["ADNI_MRI"] * 5 + ["SABRE", "EPAD", "PREVENTAD", "POPPY"] * 5
            with open(extra / "bank" / "manifest.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=("key", "folder", "rid", "row"))
                w.writeheader()
                for i, folder in enumerate(folders):
                    w.writerow({"key": f"k{i}", "folder": folder, "rid": "", "row": i})
                w.writerow({"key": "lost", "folder": "SABRE", "rid": "", "row": -1})
            rng = np.random.default_rng(2)
            tr = rng.standard_normal((2, 30, 4))
            src = np.array(X.sources_of(extra))
            shift = np.array([[0, 0, 0, 0], [3, 0, 0, 0], [0, 3, 0, 0], [0, 0, 3, 0], [0, 0, 0, 3]])
            ex = rng.standard_normal((2, len(folders), 4)) + shift[[X.SOURCES.index(s) for s in src]][None]
            for arm, run in (("B", X.RUN_B + "_step20k"), ("CV", X.RUN_CV)):
                meta = {"gauge_rows": 2721 if arm == "B" else 1121, "step": 20000, "extra_sha256": SHA}
                np.savez(root / "stage246" / "extra_codes" / f"{run.format(42)}.npz", code_adni_train=tr,
                         code_extra=ex, meta=json.dumps(meta))
            codes = {"B_s42": (tr + 0.001, None), "CV_s42": (tr, None)}
            out = X.cohorts(root, extra, codes, log=lambda s: None, permutations=2, jobs=1)
            self.assertEqual(out["rows"], {"ADNI": 35, "SABRE": 5, "EPAD": 5, "PREVENTAD": 5, "POPPY": 5})
            self.assertEqual(set(out["arms"]), {"B", "CV"})
            self.assertAlmostEqual(out["arms"]["B"]["seeds"]["42"]["training_codes_vs_export"], 0.001, places=6)
            self.assertEqual(out["arms"]["CV"]["seeds"]["42"]["training_codes_vs_export"], 0.0)
            self.assertGreater(out["arms"]["B"]["mean"]["T1"], 0.5)

    def test_unknown_source(self):
        with tempfile.TemporaryDirectory() as d:
            extra = Path(d)
            (extra / "bank").mkdir()
            (extra / "bank" / "manifest.csv").write_text("key,folder,rid,row\na,UKB,,0\n")
            with self.assertRaises(SystemExit):
                X.sources_of(extra)


if __name__ == "__main__":
    unittest.main()
