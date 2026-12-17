"""Tests for stage 236's rescore236.py (rules in causal/stage236/NOTES.md). Run from the repo root with
PYTHONPATH=out/burden_feasibility_20261102/causal/stage236:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
python -m unittest out/burden_feasibility_20261102/causal/stage236/test_rescore236.py
"""

import importlib.util
import itertools
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import recon_check as RC
import rescore236 as R
import seed_stability as S

HERE = Path(__file__).resolve().parent
ID_SHAPE = r"[0-9]{3}_S_[0-9]{3,5}"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def d(point, lo, hi, sep=True):
    return {"point": point, "lo": lo, "hi": hi, "seeds_separate": sep}


def stand_in(root, arms, n=(120, 50, 40), units=6, seed=0, skip=()):
    """Stand-in exports in the cluster's layout: each arm's seeds as recon_check.sim_codes draws them, with ADNI-shaped
    made-up subject IDs; labels in skip are not written."""
    rng = np.random.default_rng(seed)
    n_train, n_val, n_test = n
    total = sum(n)
    ids = np.array([f"{100 + i // 1000:03d}_S_{1000 + i:04d}" for i in range(total)])
    for x in arms:
        codes = RC.sim_codes(rng, (units - 2, 1, 1), x, n=total, seeds=3, units=units)
        for k, (label_seed, code) in enumerate(sorted(codes.items())):
            s = R.SEEDS[k]
            if f"{x}_s{s}" in skip:
                continue
            path = Path(root) / R.EXPORTS[x].format(s)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, ids_train=ids[:n_train], ids_val=ids[n_train:n_train + n_val],
                     ids_test=ids[n_train + n_val:], code_train=code[:, :n_train].astype(np.float32),
                     code_val=code[:, n_train:n_train + n_val].astype(np.float32),
                     code_test=code[:, n_train + n_val:].astype(np.float32))
    for s in R.SEEDS:
        folder = Path(root) / "stage157" / f"ae96_u20_s{s}"
        if folder.exists():
            views = {v: {"epoch": 40 + s, "validation_loss": 0.29, "epochs_run": 90 + s, "stopped": "patience",
                         "curve": [0.5, 0.3]} for v in ("t1", "flair")}
            (folder / "training.json").write_text(json.dumps({"seed": s, "views": views}))
    return ids


class Verdicts(unittest.TestCase):
    def test_wording(self):
        m = 0.03
        self.assertEqual(R.verdict(d(0.05, 0.01, 0.09), m), "more")
        self.assertEqual(R.verdict(d(0.05, -0.01, 0.09), m), "unresolved")
        self.assertEqual(R.verdict(d(-0.04, -0.06, -0.02), m), "less")
        self.assertEqual(R.verdict(d(-0.04, -0.06, 0.001), m), "unresolved")
        self.assertEqual(R.verdict(d(0.029, 0.02, 0.04), m), "level")
        self.assertEqual(R.verdict(d(0.03, 0.001, 0.05), m), "more")
        self.assertEqual(R.verdict(d(-0.03, -0.05, -0.001), m), "less")

    def test_rule_h_table(self):
        cases = {("more", "level", "level"): 1, ("more", "less", "unresolved"): 1, ("more", "more", "less"): 2,
                 ("less", "more", "level"): 3, ("less", "level", "less"): 4, ("less", "unresolved", "more"): 4,
                 ("level", "more", "less"): 5, ("level", "less", "level"): 6, ("level", "level", "more"): 7,
                 ("level", "unresolved", "level"): 8, ("unresolved", "more", "level"): 8}
        for (vs, vscan, vw), want in cases.items():
            self.assertEqual(R.rule_h(vs, vscan, vw)[0], want, (vs, vscan, vw))

    def test_copies_match_stages_222_and_228(self):
        r222 = load_module("remedies222_t", HERE.parent / "stage222" / "remedies222.py")
        r228 = load_module("remedies228_t", HERE.parent / "stage228" / "remedies228.py")
        grid = [d(p, p - w, p + w) for p in (-0.2, -0.05, -0.03, -0.01, 0.0, 0.02, 0.03, 0.06, 0.2)
                for w in (0.005, 0.04, 0.5)]
        for a, b in itertools.product(grid, grid):
            for side in ("A", "E"):
                self.assertEqual(R.verdict_on(a, b, 0.03, side), r222.verdict(a, b, 0.03, side))
            self.assertEqual(R.verdict_p(a, b, 0.03), r228.verdict_p(a, b, 0.03))
        for a in grid:
            self.assertEqual(R.verdict_piece(a, 0.03), r228.verdict_piece(a, 0.03))
        for o, n in itertools.product(("all of it", "part of it", "not", "agrees less", "described"), repeat=2):
            self.assertEqual(R.reading_222(o, n), r222.reading(o, n))

    def test_separate_and_flags(self):
        self.assertTrue(R.separate([0.7, 0.72], [0.6, 0.69]))
        self.assertFalse(R.separate([0.7, 0.6], [0.65]))
        self.assertTrue(R.separate([0.5], [0.6, 0.7]))
        self.assertEqual(R.flags(d(0.05, 0.01, 0.09, sep=False), "more", "s", []), ["seed-sensitive"])
        self.assertEqual(R.flags(d(0.05, 0.01, 0.09, sep=True), "more", "s", ["s"]), ["provisional"])
        self.assertEqual(R.flags(d(0.01, -0.01, 0.02, sep=False), "level", "a_new", []), [])


class Splits(unittest.TestCase):
    def test_all_rows_equal_plan_pairs(self):
        rng = np.random.default_rng(1)
        codes = {}
        for x in ("C", "AE"):
            codes.update(RC.sim_codes(rng, (3, 1, 1), x, n=70, seeds=3, units=5))
        labels = list(codes)
        swapped = RC.with_swaps(codes)
        plan = RC.cross_plan(labels, ("C", "AE"))
        folds, counts = S.fold_list(70), S.counts_of(70, boot=50)
        p0, b0, _ = S.plan_pairs(swapped, plan, folds, counts, S.READOUTS)
        out = R.plan_split(swapped, plan, folds, {"all": (np.arange(70), counts),
                                                  "val": (np.arange(40), S.counts_of(40, boot=50)),
                                                  "test": (np.arange(40, 70), S.counts_of(30, boot=50))})
        p1, b1 = out["all"]
        self.assertEqual(set(p0), set(p1))
        for k in p0:
            self.assertEqual(json.dumps(p0[k], sort_keys=True), json.dumps(p1[k], sort_keys=True))
            self.assertTrue(np.array_equal(b0[k], b1[k]))
        # a subset is scored from the same predictions: re-scoring its rows by hand gives the same values
        i = labels[0]
        j = plan[i][0]
        fitted = S.cross_fit(swapped[i][0], [swapped[j][0]], folds)
        y, p = fitted[0]
        rows = np.arange(40, 70)
        self.assertAlmostEqual(out["test"][0][(i, j)]["T1"]["kernel"]["a"], S.scores(y[rows], p["kernel"][rows])["a"],
                               places=12)

    def test_scan_is_a_new_minus_s(self):
        rng = np.random.default_rng(2)
        codes = {}
        for x in ("C", "CV"):
            codes.update(RC.sim_codes(rng, (3, 1, 1), x, n=60, seeds=3, units=5))
        swapped = RC.with_swaps(codes)
        pairs, boots, _ = S.plan_pairs(swapped, RC.cross_plan(list(codes), ("C", "CV")), S.fold_list(60),
                                       S.counts_of(60, boot=40), S.READOUTS)
        st = R.new_stats(pairs, boots, ("C", "CV"))
        dl = st["deltas"]["CV-C"]
        self.assertAlmostEqual(dl["a_new"]["point"], dl["s"]["point"] + dl["scan"]["point"], places=12)
        arm = st["arms"]["C"]
        self.assertEqual(len(arm["a_new"]["pairs"]), 6)
        self.assertEqual(len(arm["w"]["pairs"]), 3)
        self.assertEqual(len(arm["a_new"]["unordered"]), 3)
        for key, v in arm["scan"]["unordered"].items():
            self.assertAlmostEqual(v, arm["a_new"]["unordered"][key] - arm["s"]["unordered"][key], places=12)


def made_up_score(points):
    """A score.json-shaped dict with every gate passing and chosen D(a_new), D(s), D(w) per comparison."""
    arms = {}
    for x in R.ARMS:
        row = {k: {"median": 0.6, "lo": 0.58, "hi": 0.62, "P": 0.7, "linear": 0.5, "n": 6, "min": 0.55, "max": 0.65,
                   "pairs": {"42->1": {"value": 0.6, "lo": 0.59, "hi": 0.61}}, "unordered": {"1-42": 0.6},
                   "directions": {"0.9": 5.0, "0.5": 15.0}} for k in ("a_new", "s", "w")}
        row["scan"] = {"median": 0.0, "lo": -0.01, "hi": 0.01, "unordered": {"1-42": 0.0}}
        row["s_over_w"] = {"point": 1.0, "lo": 0.9, "hi": 1.1}
        arms[x] = row
    for x, want in R.GATE_G.items():
        for k, v in want.items():
            arms[x][k]["median"] = v
    deltas = {}
    for (x, ref) in R.COMPARISONS:
        a, s, w = points.get(f"{x}-{ref}", (0.0, 0.0, 0.0))
        deltas[f"{x}-{ref}"] = {"a_new": d(a, a - 0.01, a + 0.01), "s": d(s, s - 0.01, s + 0.01),
                                "w": d(w, w - 0.01, w + 0.01), "scan": d(a - s, a - s - 0.01, a - s + 0.01)}
    sub = {"arms": arms, "deltas": deltas}
    return {"subjects": {"train": 1121, "val": 275, "test": 156}, "missing": [], "loaded": [],
            "read": list(R.ARMS), "seeds": {x: 3 for x in R.ARMS},
            "pooled": {x: {"median": R.POOLED.get(x, 0.7), "pairs": {}} for x in R.ARMS},
            "new": {"all": sub, "val": json.loads(json.dumps(sub)), "test": json.loads(json.dumps(sub))},
            "ae20_training": {"42": {"t1": {"epoch": 50, "validation_loss": 0.29, "epochs_run": 100,
                                            "stopped": "patience"}}}}


class Rules(unittest.TestCase):
    def run_rules(self, sc):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "score.json"
            path.write_text(json.dumps(sc))
            R.rules(path, Path(tmp) / "rules.txt")
            return json.loads((Path(tmp) / "rules.json").read_text()), (Path(tmp) / "rules.txt").read_text()

    def test_readings_on_made_up_values(self):
        sc = made_up_score({"R206-C": (0.02, -0.06, -0.15), "W205-C": (0.035, 0.04, 0.0), "AE-C": (0.18, -0.05, -0.2),
                            "X201-C": (-0.05, -0.04, 0.0), "N205-C": (-0.1, -0.1, 0.0),
                            "A222-CV": (0.0, -0.1, -0.2), "A222-AE": (-0.18, 0, 0),
                            "E222-CV": (0.0, 0, 0), "E222-AE": (-0.15, 0, 0), "CV-C": (0.01, 0.0, 0.01)})
        out, text = self.run_rules(sc)
        self.assertTrue(out["gate_T"] and out["gate_G"])
        self.assertEqual(out["E"]["R206-C"]["status"], "changes")  # agree more -> no difference
        self.assertEqual(out["E"]["W205-C"]["now"], "agree more")
        self.assertEqual(out["E"]["W205-C"]["status"], "stands")
        self.assertEqual(out["E"]["AE-C"]["status"], "stands")
        self.assertEqual(out["E"]["X201-C"]["status"], "stands")
        self.assertEqual(out["E"]["D205-C"]["status"], "stands")
        self.assertEqual(out["E"]["222"]["O"], "not")
        self.assertEqual(out["E"]["222"]["status"]["reading"], "stands")
        self.assertEqual(out["H"]["R206-C"]["H"], 3)
        self.assertEqual(out["H"]["W205-C"]["H"], 1)
        self.assertEqual(out["H"]["AE-C"]["H"], 3)
        self.assertEqual(out["H"]["A222-CV"]["H"], 3)
        self.assertEqual(out["H"]["N205-C"]["H"], 4)
        self.assertEqual(out["E"]["N205-C"]["status"], "stands")
        self.assertEqual(out["fixes"], ["W205-C"])
        self.assertEqual(out["provisional"], [])
        self.assertIn("propose that ae20 stop serving", text)

    def test_provisional_and_gates(self):
        sc = made_up_score({"CV-C": (0.01, 0.04, 0.0)})
        out, text = self.run_rules(sc)
        self.assertEqual(out["provisional"], ["s", "scan"])
        sc["new"]["all"]["arms"]["C"]["s"]["median"] += 0.003
        out, text = self.run_rules(sc)
        self.assertFalse(out["gate_G"])
        self.assertIn("nothing is read", text)
        sc = made_up_score({})
        sc["pooled"]["W205"]["median"] += 0.01
        out, text = self.run_rules(sc)
        self.assertEqual(out["gate_P"]["W205"], "FAILS")
        self.assertNotIn("W205-C", out["E"])
        self.assertEqual(out["gate_P"]["P228"], "not checked")

    def test_selection_check(self):
        sc = made_up_score({})
        for x in R.CONTRASTIVE_LAST:
            sc["new"]["val"]["arms"][x]["a_new"]["median"] = 0.62
            sc["new"]["test"]["arms"][x]["a_new"]["median"] = 0.61
        sc["new"]["val"]["arms"]["AE"]["a_new"]["median"] = 0.86
        sc["new"]["test"]["arms"]["AE"]["a_new"]["median"] = 0.81
        out, text = self.run_rules(sc)
        self.assertIn("AE", out["selection"]["flagged"])
        self.assertIn("comparisons with ae20 on the test rows", text)
        sc["new"]["val"]["arms"]["AE"]["a_new"]["median"] = 0.83
        out, _ = self.run_rules(sc)
        self.assertNotIn("AE", out["selection"]["flagged"])


class EndToEnd(unittest.TestCase):
    def test_score_and_rules_as_subprocesses(self):
        arms = ("C", "CV", "AE", "X201", "Y202", "R206", "A222", "E222")
        env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   PYTHONWARNINGS="ignore")
        with tempfile.TemporaryDirectory() as tmp:
            ids = stand_in(tmp, arms, skip=("Y202_s42",))
            out = Path(tmp) / "score.json"
            res = subprocess.run([sys.executable, str(HERE / "rescore236.py"), "score", str(out), "--adni", tmp],
                                 env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr[-2000:])
            sc = json.loads(out.read_text())
            self.assertEqual(sc["subjects"], {"train": 120, "val": 50, "test": 40})
            self.assertEqual(sc["read"], list(arms))
            self.assertIn("Y202_s42", sc["missing"])
            self.assertEqual(sc["seeds"]["Y202"], 2)
            self.assertEqual(len(sc["new"]["all"]["arms"]["Y202"]["a_new"]["pairs"]), 2)
            self.assertEqual(len(sc["new"]["all"]["arms"]["C"]["a_new"]["pairs"]), 6)
            self.assertIn("A222-AE", sc["new"]["test"]["deltas"])
            self.assertNotIn("P228-CV", sc["new"]["all"]["deltas"])
            self.assertEqual(sc["ae20_training"]["42"]["t1"]["epoch"], 82)
            text = out.read_text() + res.stdout
            for i in ids[:50]:
                self.assertNotIn(str(i), text)
            res = subprocess.run([sys.executable, str(HERE / "rescore236.py"), "rules", str(out), "--summary",
                                  str(Path(tmp) / "rules.txt")], env=env, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr[-2000:])
            self.assertIn("gate G", res.stdout)
            self.assertIn("nothing is read", res.stdout)  # stand-ins cannot reproduce stage 219's values
            # with the gates set to the stand-ins' own values, the whole reading runs
            arms_all = sc["new"]["all"]["arms"]
            gate_g = {x: {k: arms_all[x][k]["median"] for k in ("a_new", "s", "w")} for x in ("C", "R206", "AE")}
            pooled = {x: r["median"] for x, r in sc["pooled"].items()}
            old = R.GATE_G, R.POOLED
            try:
                R.GATE_G, R.POOLED = gate_g, pooled
                R.rules(out, Path(tmp) / "rules2.txt")
            finally:
                R.GATE_G, R.POOLED = old
            text = (Path(tmp) / "rules2.txt").read_text()
            for part in ("RULE E", "RULE H", "READING FOR THE SET", "PER ARM", "VALIDATION (275) AGAINST TEST",
                         "AE20 TRAINING", "stage 228 (P, J, Q): not read"):
                self.assertIn(part, text)
            block = text.split("   Y202-C:")[1].split("   W205-C:")[0] if "   W205-C:" in text else \
                text.split("   Y202-C:")[1].split("   R206-C:")[0]
            self.assertIn("1 vs 3 values", block)  # Y202: one pair of seeds
            self.assertIn("2 vs 3 values", block)  # w: two seeds
            self.assertIn("seed pairs span", text)
            js = json.loads((Path(tmp) / "rules2.json").read_text())
            self.assertTrue(js["gate_G"])
            self.assertIn("X201-C", js["E"])
            self.assertIn("222", js["E"])


if __name__ == "__main__":
    unittest.main()
