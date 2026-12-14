"""Stage 189's tests, on stand-ins only (no ADNI data). Run from the repository root:
    PYTHONPATH=out/burden_feasibility_20261102/causal/stage189 python -m unittest test_batches
"""

import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

import batches as B
import memorisation as M

N_TRAIN, N_VAL, N_TEST = 150, 40, 20
ID = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")


def write_export(path, pair, ids):
    """pair: (training (2, n, d), new (2, m, d)), saved in adni_width.py's layout."""
    train, new = pair
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, code_train=train, code_val=new[:, :N_VAL], code_test=new[:, N_VAL:], ids_train=ids[:N_TRAIN],
             ids_val=ids[N_TRAIN:N_TRAIN + N_VAL], ids_test=ids[N_TRAIN + N_VAL:])


def stand_ins(root, rng):
    """C memorises (stage 188's 'memorised' scenario, a fourth seed as R), U does not ('real'); 64-unit stand-ins for
    the autoencoders."""
    n_new = N_VAL + N_TEST
    ids = np.array([f"{100 + i % 900:03d}_S_{1000 + i}" for i in range(N_TRAIN + n_new)])
    c = M.simulated_codes("memorised", rng, N_TRAIN, n_new, seeds=4)
    u = M.simulated_codes("real", rng, N_TRAIN, n_new, seeds=3)
    ae = M.simulated_codes("real", rng, N_TRAIN, n_new, units=64, seeds=3)
    p = B.paths(root)
    for k, s in enumerate(B.SEEDS):
        write_export(p[f"C_s{s}"], c[k], ids)
        write_export(p[f"U_s{s}"], u[k], ids)
        write_export(p[f"AE_s{s}"], ae[k], ids)
    write_export(p["R_s42"], c[3], ids)


def fake_sims(root):
    sim188 = {"cells": [{"scenario": "real", "runs": [{str(s): {"own": {"drop": d}} for s, d in zip(B.SEEDS, row)}
                                                      for row in ((0.01, 0.02, 0.0), (0.02, 0.025, 0.01))]}]}
    rep = lambda d: {"D": {"point": d, "lo": d - 0.01, "hi": d + 0.01}}
    sim184 = {"cells": {"adni_null_low_linear": {"reps": [rep(0.01), rep(-0.02)]},
                        "synthetic_null_u10_linear": {"reps": [rep(0.0)]}}}
    (root / "sim188.json").write_text(json.dumps(sim188))
    (root / "sim184.json").write_text(json.dumps(sim184))
    return root / "sim188.json", root / "sim184.json"


class Verdicts(unittest.TestCase):
    def test_rule_b(self):
        c = [0.49, 0.44, 0.46]
        self.assertEqual(B.verdict_b(c, [0.10, 0.15, 0.20])[0], "code batches drive the memorising")
        self.assertEqual(B.verdict_b(c, [0.30, 0.35, 0.33])[0], "partly")
        self.assertEqual(B.verdict_b(c, [0.42, 0.45, 0.50])[0], "not the code batches")
        self.assertEqual(B.verdict_b(c, [0.60, 0.58, 0.62])[0], "uniform batches memorise more")
        self.assertAlmostEqual(B.verdict_b(c, [0.10, 0.15, 0.20])[1], 0.46 - 0.15)

    def test_rule_s(self):
        d = lambda p, lo, hi: {"point": p, "lo": lo, "hi": hi}
        self.assertEqual(B.verdict_s(d(0.06, 0.05, 0.07), 0.03), "uniform batches agree more")
        self.assertEqual(B.verdict_s(d(-0.06, -0.07, -0.05), 0.03), "uniform batches agree less")
        self.assertEqual(B.verdict_s(d(0.01, -0.01, 0.02), 0.03), "no difference beyond seed noise")
        self.assertEqual(B.verdict_s(d(0.05, -0.01, 0.09), 0.03), "unresolved")

    def test_finals(self):
        text = ("adni_x_s1: step 20000 val top-1 0.875 (train 0.998) top-1@32 0.973 | GAP top-1 0.915 | held-out "
                "loss 0.460 | rank\nadni_x_s1: step 20000 global 0.020 predict 0.338 1.23s/step\n")
        self.assertEqual(B.finals_of(text), {"adni_x_s1": {"new": 0.875, "train": 0.998, "heldout": 0.46,
                                                          "loss": 0.02}})

    def test_plan(self):
        labels = ["C_s42", "C_s1", "C_s2", "U_s42", "U_s1", "R_s42", "AE_s42"]
        plan = B.plan_of(labels)
        self.assertEqual(plan["U_s42"], ["U_s1"])
        self.assertEqual(plan["C_s1"], ["C_s42", "C_s2", "R_s42"])
        self.assertEqual(plan["R_s42"], ["C_s42", "C_s1", "C_s2"])
        self.assertEqual(plan["AE_s42"], ["C_s42", "C_s1", "C_s2", "U_s42", "U_s1"])


class EndToEnd(unittest.TestCase):
    def test_score_and_rules_on_stand_ins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stand_ins(root, np.random.default_rng(189))
            out = root / "score.json"
            B.score(out, root)
            text = out.read_text()
            self.assertIsNone(ID.search(text))
            sc = json.loads(text)
            self.assertEqual(sc["missing"], [])
            self.assertEqual(sc["agreement"]["cell"]["pairs"], {"C": 6, "A": 6})
            mem = sc["memorisation"]
            self.assertEqual(set(mem), {"C", "U", "R"})
            self.assertGreater(min(r["own"]["drop"] for r in mem["C"].values()), 0.1)  # the stand-in C memorises
            self.assertLess(max(r["own"]["drop"] for r in mem["U"].values()), 0.08)  # the stand-in U does not
            sim188, sim184 = fake_sims(root)
            ref = {"groups": {"contrastive_2mm": {"seeds": {s: {"own": {"drop": r["own"]["drop"]}}
                                                            for s, r in mem["C"].items()}}}}
            (root / "score188.json").write_text(json.dumps(ref))
            finals = root / "finals.txt"
            finals.write_text("U_run: step 20000 val top-1 0.900 (train 0.950) top-1@32 0.97 | held-out loss 0.40 |\n")
            v = B.rules(out, sim188, sim184, root / "score188.json", finals, root / "rules.txt")
            self.assertTrue(v["gate_G"] and v["gate_T"])
            self.assertEqual(v["B"], "code batches drive the memorising")
            self.assertIn(v["S"], ("uniform batches agree more", "uniform batches agree less",
                                   "no difference beyond seed noise", "unresolved"))
            self.assertIsNone(ID.search((root / "rules.txt").read_text()))
            # gate G: a reference .01 away from the recomputed drops stops the reading
            for r in ref["groups"]["contrastive_2mm"]["seeds"].values():
                r["own"]["drop"] += 0.01
            (root / "score188.json").write_text(json.dumps(ref))
            v = B.rules(out, sim188, sim184, root / "score188.json")
            self.assertFalse(v["gate_G"])
            self.assertEqual(v["B"], "not read")

    def test_missing_uniform_seed_and_subject_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stand_ins(root, np.random.default_rng(7))
            p = B.paths(root)
            p["U_s2"].unlink()
            codes, missing, _ = B.load(p)
            self.assertEqual(missing, ["U_s2"])
            self.assertEqual(B.plan_of(list(codes))["U_s42"], ["U_s1"])
            with np.load(p["U_s1"]) as d:
                arrays = dict(d)
            arrays["ids_train"] = arrays["ids_train"][::-1]
            np.savez(p["U_s1"], **arrays)
            with self.assertRaises(SystemExit):
                B.load(p)


if __name__ == "__main__":
    unittest.main()
