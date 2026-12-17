"""Stage 219's tests: the verdicts on made-up values, rule H on planted simulated arms, and score + rules end to end
on stand-in exports with made-up subject labels (no ADNI data)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import recon_check as RC
import seed_stability as S


def d(point, lo, hi):
    return {"point": point, "lo": lo, "hi": hi}


class Verdicts(unittest.TestCase):
    def test_k(self):
        self.assertEqual(RC.verdict_k(d(-0.01, -0.02, 0.0)), "keeps")
        self.assertEqual(RC.verdict_k(d(0.04, 0.03, 0.05)), "keeps")
        self.assertEqual(RC.verdict_k(d(-0.05, -0.06, -0.04)), "loses part")
        self.assertEqual(RC.verdict_k(d(-0.05, -0.09, 0.01)), "unresolved")

    def test_g(self):
        self.assertTrue(RC.g_holds(d(0.10, 0.08, 0.12)))
        self.assertFalse(RC.g_holds(d(0.02, 0.01, 0.03)))
        self.assertFalse(RC.g_holds(d(0.04, -0.01, 0.09)))

    def test_h(self):
        m = 0.03
        self.assertEqual(RC.verdict_h(d(0.05, 0.02, 0.08), d(0.06, 0.03, 0.09), m), "in the shared content")
        self.assertEqual(RC.verdict_h(d(0.00, -0.02, 0.02), d(0.06, 0.03, 0.09), m), "specific to each scan")
        self.assertEqual(RC.verdict_h(d(-0.05, -0.07, -0.03), d(0.06, 0.03, 0.09), m), "shared content displaced")
        self.assertEqual(RC.verdict_h(d(0.00, -0.02, 0.02), d(0.01, -0.01, 0.03), m), "unresolved")
        self.assertEqual(RC.verdict_h(d(0.05, -0.01, 0.10), d(0.06, 0.03, 0.09), m), "unresolved")

    def test_reading(self):
        self.assertIn("genuine", RC.reading("keeps", "in the shared content"))
        self.assertIn("scan-specific", RC.reading("keeps", "specific to each scan"))
        self.assertIn("trades", RC.reading("loses part", "unresolved"))
        self.assertEqual(RC.reading("unresolved", "unresolved"), "described as it comes")


class Plans(unittest.TestCase):
    def test_plans(self):
        labels = [f"{a}_s{s}" for a in RC.ARMS for s in RC.SEEDS]
        same = RC.same_plan(labels)
        self.assertEqual({len(t) for i, t in same.items() if S.side_of(i) in ("C", "R")}, {5})
        self.assertEqual({len(t) for i, t in same.items() if S.side_of(i) == "AE"}, {8})
        self.assertNotIn("C_s42", same["C_s42"])
        cross = RC.cross_plan(labels, RC.ARMS)
        self.assertEqual(cross["R_s1"], ["R_s42", "R_s2", "Rx_s42", "Rx_s1", "Rx_s2"])

    def test_swap(self):
        code = np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4)
        out = RC.with_swaps({"C_s42": code})
        np.testing.assert_array_equal(out["Cx_s42"][0], code[1])
        np.testing.assert_array_equal(out["Cx_s42"][1], code[0])
        with self.assertRaises(ValueError):
            RC.sim_codes(np.random.default_rng(0), (13, 2, 4), "A", n=10)


def planted(sources_b, n=200, seed=3):
    rng = np.random.default_rng(seed)
    codes = {**RC.sim_codes(rng, RC.SIM["null"], "A", n=n), **RC.sim_codes(rng, sources_b, "B", n=n)}
    pairs, boots, _ = S.plan_pairs(RC.with_swaps(codes), RC.cross_plan(list(codes), ("A", "B")), S.fold_list(n),
                                   S.counts_of(n, boot=100), S.READOUTS)
    return RC.cross_stats(pairs, boots, ("A", "B"), "B", "A")


class Simulated(unittest.TestCase):
    def test_content_plant_raises_s(self):
        st = planted((18, 1, 1))
        self.assertGreater(st["delta_s"]["point"], 0.1)
        self.assertGreater(st["delta_new"]["point"], 0.1)

    def test_scan_plant_raises_a_new_only(self):
        st = planted((13, 6, 1))
        self.assertGreater(st["delta_new"]["point"], 0.1)
        self.assertLess(abs(st["delta_s"]["point"]), 0.08)
        row = st["arms"]["B"]
        self.assertGreater(row["scan_specific"]["point"], st["arms"]["A"]["scan_specific"]["point"] + 0.1)


def stand_in(root, n_train=90, n_val=25, n_test=20, units=20, seed=0):
    rng = np.random.default_rng(seed)
    n = n_train + n_val + n_test
    ids = np.array([f"subject{i:04d}" for i in range(n)])
    z = rng.standard_normal((n, 12))
    for label, path in RC.paths(root).items():
        mix = [rng.standard_normal((12, units)) for _ in range(2)]
        code = np.stack([z @ m + 0.5 * rng.standard_normal((n, units)) for m in mix])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids_train=ids[:n_train], ids_val=ids[n_train:n_train + n_val], ids_test=ids[n_train + n_val:],
                 code_train=code[:, :n_train], code_val=code[:, n_train:n_train + n_val],
                 code_test=code[:, n_train + n_val:])


class EndToEnd(unittest.TestCase):
    def test_score_and_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stand_in(tmp / "adni")
            RC.score(tmp / "score.json", tmp / "adni")
            sc = json.loads((tmp / "score.json").read_text())
            self.assertEqual(sc["subjects"], {"train": 90, "new": 45})
            self.assertEqual(len(sc["loaded"]), 9)
            for key in ("D_K", "G", "kappa", "gate"):
                self.assertIn(key, sc["same"])
            for arm in RC.ARMS:
                self.assertEqual(sc["new"]["arms"][arm]["s"]["n"], 6)
                self.assertEqual(sc["new"]["arms"][arm]["w"]["n"], 3)
            self.assertIn("delta_s_AE", sc["new"])
            sim = {"margin": {"m_H": 0.04, "q95_abs_delta_s": 0.035, "q95_abs_delta_new": 0.03},
                   "checks": {"passes": True}}
            (tmp / "sim.json").write_text(json.dumps(sim))
            out = RC.rules(tmp / "score.json", tmp / "sim.json", tmp / "rules.txt")
            self.assertTrue(out["gate_T"])
            self.assertFalse(out["gate_R"])  # stand-in codes do not reproduce stage 205's values
            text = (tmp / "rules.txt").read_text()
            self.assertIn("gate R", text)
            self.assertNotIn("RULE K", text)
            self.assertNotRegex(text + (tmp / "score.json").read_text(), r"[0-9]{3}_S_[0-9]{3,5}")


if __name__ == "__main__":
    unittest.main()
