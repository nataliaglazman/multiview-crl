"""Stage 233's tests: the readings on made-up values, the log parser and gates, the export's half-gauge patch, and score
+ rules end to end on stand-in exports with made-up subject labels (no ADNI data)."""

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import score233 as SC
import seed_stability as S


def d(point, lo, hi):
    return {"point": point, "lo": lo, "hi": hi}


class Readings(unittest.TestCase):
    def test_verdict(self):
        m = 0.03
        self.assertEqual(SC.verdict(d(-0.06, -0.09, -0.03), m), "less")
        self.assertEqual(SC.verdict(d(-0.06, -0.09, 0.01), m), "described")  # interval reaches 0
        self.assertEqual(SC.verdict(d(-0.02, -0.05, 0.01), m), "level")
        self.assertEqual(SC.verdict(d(0.029, 0.01, 0.05), m), "level")
        self.assertEqual(SC.verdict(d(0.05, 0.02, 0.08), m), "more")
        self.assertEqual(SC.verdict(d(0.05, -0.01, 0.10), m), "described")
        self.assertEqual(SC.verdict(d(-0.03, -0.05, -0.01), m), "less")  # at the margin counts

    def test_reading(self):
        self.assertIn("limits what the seeds share", SC.reading("less", "less"))
        self.assertIn("outside the shared content", SC.reading("less", "level"))
        self.assertIn("does not set agreement", SC.reading("level", "level"))
        self.assertIn("wrong in direction", SC.reading("more", "level"))
        self.assertIn("wrong in direction", SC.reading("less", "more"))
        self.assertEqual(SC.reading("described", "level"), "described as it comes")
        self.assertEqual(SC.reading("level", "less"), "described as it comes")

    def test_equal_passes_one_way(self):
        self.assertIn("even at equal passes", SC.equal_passes(d(-0.05, -0.08, -0.02), 0.03))
        self.assertEqual(SC.equal_passes(d(0.05, 0.02, 0.08), 0.03), "described")
        self.assertEqual(SC.equal_passes(d(-0.05, -0.08, 0.01), 0.03), "described")


FINALS = """\
{h}: step    50 global 9.100 predict 0.900 2.60s/step
{h}: step 10000 global 0.030 predict 0.300 1.80s/step
{h}: step 20000 global 0.010 predict 0.320 1.80s/step
{h}: step 20000 val top-1 0.700 (train 1.000) top-1@32 0.900 | GAP top-1 0.800 | held-out loss 0.900 | rank T1 8.0
{h}: training rows: 560 of 1121 from out/x/adni/stage233/half_rows.npy (sha256 {sha})
"""


class Finals(unittest.TestCase):
    def test_parse_and_gates(self):
        h = SC.RUNS["H"].format(42)
        text = FINALS.format(h=h, sha=SC.HALF_SHA) + FINALS.format(h=SC.RUNS["H"].format(1), sha="0" * 64)
        f = SC.finals_of(text)
        self.assertEqual(f[h][50]["train"]["global"], 9.1)
        self.assertEqual(f[h][20000]["top1_new"], 0.7)
        self.assertEqual(f[h]["rows"], {"n": 560, "of": 1121, "file": "out/x/adni/stage233/half_rows.npy",
                                        "sha256": SC.HALF_SHA})
        sc = {"loaded": ["H_s42", "H_s1", "CV_s42", "CV_s1"],
              "half": {"n": 560, "of": 1121, "sha256": SC.HALF_SHA, "in_range": True},
              "new": {"arms": {"C": {"a_new": {"median": 0.6590}, "s": {"median": 0.5650}}}, "deltas": {"N": d(0, 0, 0)}}}
        g = SC.gates(sc, f)
        self.assertTrue(g["G"] and g["T"] and g["L"])
        self.assertFalse(g["S"])  # seed 1's log names another file
        self.assertEqual(g["S_detail"], {"H_s42": True, "H_s1": False})
        sc["new"]["arms"]["C"]["s"]["median"] = 0.5700
        self.assertFalse(SC.gates(sc, f)["G"])


def stand_in(root, n_train=400, n_val=100, n_test=80, units=20, seed=0, h_noise=0.5):
    """Exports for every label of SC.paths with made-up subject labels: one shared latent, each code a seed's mixing
    of it plus noise (H's and H10's noise ``h_noise``, everyone else's 0.5); a stand-in bank's ids and manifest and
    an anchors file."""
    rng = np.random.default_rng(seed)
    n = n_train + n_val + n_test
    ids = np.array([f"subject{i:04d}" for i in range(n)])
    z = rng.standard_normal((n, 12))
    for label, path in SC.paths(root).items():
        noise = h_noise if S.side_of(label) in ("H", "H10") else 0.5
        mix = [rng.standard_normal((12, units)) for _ in range(2)]
        code = np.stack([z @ m + noise * rng.standard_normal((n, units)) for m in mix])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids_train=ids[:n_train], ids_val=ids[n_train:n_train + n_val], ids_test=ids[n_train + n_val:],
                 code_train=code[:, :n_train], code_val=code[:, n_train:n_train + n_val],
                 code_test=code[:, n_train + n_val:])
    bank = Path(root) / "bank"
    bank.mkdir(parents=True, exist_ok=True)
    np.save(bank / "train_ids.npy", ids[:n_train])
    with open(bank / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "group", "split", "row", "excluded"])
        for i in range(n_train):
            w.writerow([ids[i], ("CN", "MCI", "AD")[i % 3], "train", i, 0])
        w.writerow(["subject9999", "CN", "train", "", 1])
    anchors = Path(root) / "anchors.csv"
    with open(anchors, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "field_strength", "phase", "icv"])
        for i in range(0, n_train, 2):
            w.writerow([ids[i], ("1.5", "3")[i % 4 == 0], "ADNI3", 1400 + i])
    return bank, anchors


class Args:
    def __init__(self, root, half, bank, anchors):
        self.adni, self.half, self.bank2, self.anchors = root, half, bank, anchors
        self.freesurfer = self.manifest = None
        self.anatomy = False


class EndToEnd(unittest.TestCase):
    def run_score(self, tmp, h_noise):
        bank, anchors = stand_in(tmp / "adni", h_noise=h_noise)
        # memorisation.cross_view draws as many training subjects as there are new ones: the half must reach 180
        rows = np.sort(np.random.default_rng(233).choice(400, 200, replace=False)).astype(np.int64)
        np.save(tmp / "half.npy", rows)
        SC.score(tmp / "score.json", Args(tmp / "adni", tmp / "half.npy", bank, anchors))
        return json.loads((tmp / "score.json").read_text())

    def test_score_and_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sc = self.run_score(tmp, h_noise=0.5)
            self.assertEqual(sc["subjects"], {"train": 400, "new": 180})
            self.assertEqual(len(sc["loaded"]), 15)
            self.assertEqual(sc["half"]["n"], 200)
            self.assertTrue(sc["half"]["in_range"])
            for arm in SC.ARMS:
                row = sc["new"]["arms"][arm]
                self.assertEqual((row["a_new"]["n"], row["s"]["n"], row["w"]["n"]), (6, 6, 3))
                self.assertIn("0.9", row["directions"])
            for name in SC.COMPARE:
                self.assertIn(name, sc["new"]["deltas"])
            self.assertEqual(set(sc["memorisation"]), {"H", "CV"})
            mk = sc["makeup"]
            self.assertEqual((mk["half"]["subjects"], mk["rest"]["subjects"], mk["all"]["subjects"]), (200, 200, 400))
            self.assertEqual(mk["all"]["group"]["n"], 400)
            self.assertEqual(mk["all"]["icv"]["n"], 200)
            sim = {"margin": {"q95_abs_delta_s": 0.027, "q95_abs_delta_new": 0.029}}
            (tmp / "sim.json").write_text(json.dumps(sim))
            (tmp / "finals.txt").write_text("".join(FINALS.format(h=SC.RUNS["H"].format(s), sha=SC.HALF_SHA)
                                                    for s in SC.SEEDS))
            out = SC.rules(tmp / "score.json", tmp / "sim.json", tmp / "finals.txt", tmp / "rules.txt")
            self.assertEqual(out["margin"], 0.03)
            self.assertTrue(out["gates"]["T"] and out["gates"]["L"])
            self.assertFalse(out["gates"]["G"])  # stand-in codes do not reproduce stage 219's C
            self.assertFalse(out["gates"]["S"])  # the stand-in half is not the drawn one
            text = (tmp / "rules.txt").read_text()
            self.assertIn("A GATE FAILS", text)
            self.assertNotIn("RULE N", text)
            self.assertNotRegex(text + (tmp / "score.json").read_text(), r"[0-9]{3}_S_[0-9]{3,5}")
            self.assertNotIn("subject00", text + (tmp / "score.json").read_text())

    def test_planted_noise_lowers_h(self):
        """H drawn noisier than CV: both a_new and s fall, so D_N and D_F are clearly negative."""
        with tempfile.TemporaryDirectory() as tmp:
            sc = self.run_score(Path(tmp), h_noise=1.5)
            dn, df = sc["new"]["deltas"]["N"], sc["new"]["deltas"]["F"]
            self.assertLess(dn["point"], -0.1)
            self.assertLess(dn["hi"], 0)
            self.assertLess(df["point"], -0.1)
            self.assertLess(df["hi"], 0)
            self.assertLess(abs(sc["new"]["deltas"]["GPU_a"]["point"]), 0.1)


class RulesPassing(unittest.TestCase):
    def test_rules_read_when_gates_pass(self):
        arm = {"a_new": {"median": 0.70, "P": 0.6}, "s": {"median": 0.60, "P": 0.5}, "w": {"median": 0.75},
               "scan_specific": d(0.1, 0.08, 0.12), "s_over_w": d(0.8, 0.75, 0.85),
               "directions": {"0.9": {"median": 5.0}, "0.5": {"median": 12.0}}}
        deltas = {"N": d(-0.06, -0.09, -0.03), "F": d(-0.05, -0.08, -0.02), "N10": d(-0.04, -0.07, -0.01)}
        sc = {"subjects": {"train": 1121, "new": 431}, "missing": [], "loaded": [f"{x}_s{s}" for x in SC.ARMS
                                                                               for s in SC.SEEDS],
              "half": {"n": 560, "of": 1121, "sha256": SC.HALF_SHA, "in_range": True},
              "new": {"arms": {"H": arm, "CV": arm, "C": {**arm, "a_new": {"median": SC.GATE_G["a_new"], "P": 0.6},
                                                           "s": {"median": SC.GATE_G["s"], "P": 0.5}}},
                      "deltas": deltas}}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "score.json").write_text(json.dumps(sc))
            (tmp / "sim.json").write_text(json.dumps({"margin": {"q95_abs_delta_s": 0.027,
                                                                 "q95_abs_delta_new": 0.029}}))
            (tmp / "finals.txt").write_text("".join(FINALS.format(h=SC.RUNS["H"].format(s), sha=SC.HALF_SHA)
                                                    for s in SC.SEEDS))
            out = SC.rules(tmp / "score.json", tmp / "sim.json", tmp / "finals.txt", tmp / "rules.txt")
            self.assertTrue(out["gates_pass"])
            self.assertEqual(out["N"], "fewer subjects, less agreement")
            self.assertEqual(out["F"], "less shared content reproduced")
            self.assertIn("limits what the seeds share", out["reading"])
            self.assertIn("even at equal passes", out["equal_passes"])
            self.assertIn("RULE N: FEWER SUBJECTS, LESS AGREEMENT", (tmp / "rules.txt").read_text())


class Export(unittest.TestCase):
    def test_rows_of_checks_the_record(self):
        import export233 as E

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rows = np.arange(0, 64, 2, dtype=np.int64)
            np.save(tmp / "rows.npy", rows)
            digest = hashlib.sha256((tmp / "rows.npy").read_bytes()).hexdigest()
            run = tmp / "run"
            run.mkdir()
            report = {"args": {"train_rows": str(tmp / "rows.npy")},
                      "train_rows": {"file": str(tmp / "rows.npy"), "n": 32, "of": 64, "sha256": digest}}
            (run / "report.json").write_text(json.dumps(report))
            np.testing.assert_array_equal(E.rows_of(run), rows)
            report["train_rows"]["sha256"] = "0" * 64
            (run / "report.json").write_text(json.dumps(report))
            with self.assertRaises(SystemExit):
                E.rows_of(run)
            (run / "report.json").write_text(json.dumps({"args": {"train_rows": "None"}}))
            self.assertIsNone(E.rows_of(run))
            (run / "report.json").write_text(json.dumps({"args": {"train_rows": "x.npy"}}))
            with self.assertRaises(SystemExit):
                E.rows_of(run)


if __name__ == "__main__":
    unittest.main()
