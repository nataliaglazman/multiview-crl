"""Tests for stage 300's reader and rules (unittest; monai_env has no pytest). Run from out/burden_feasibility_20261102 with
PYTHONPATH=.:../regional_pilot_20261028/shim:../..
    python causal/stage300/test_rules300.py
"""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import read300 as R3  # noqa: E402
import rules300 as RU  # noqa: E402

K, R86 = RU.K, RU.R86
NAMES = RU.NAMES


def own(values):
    return {"T1": list(values), "FLAIR": list(values)}


def code_row(values, complete=True):
    return {"T1": {"linear": [0.5, 0.5], "kernel": [0.6, 0.6], "own_r2": dict(zip(NAMES, values))},
            "FLAIR": {"linear": [0.5, 0.5], "kernel": [0.6, 0.6], "own_r2": dict(zip(NAMES, values))},
            "complete_linear": complete, "complete_kernel": complete}


def write_bundle(path, zc, value, untrained, run):
    np.savez(path, z_content=zc[:, K.COLUMNS], emb_view1=np.full((len(zc), 8), value, np.float32),
             emb_view2=np.full((len(zc), 8), value + 0.5, np.float32),
             meta=json.dumps({"untrained": untrained, "source_run": f"out/burden_feasibility_20261102/runs/{run}"}))


class Names(unittest.TestCase):
    def test_parcels(self):
        self.assertEqual(len(R3.NEW), 14)
        self.assertNotIn("g09", R3.NEW)
        self.assertNotIn("g10", R3.NEW)
        self.assertEqual(R3.PARCELS, [f"g{i:02d}" for i in range(16)])

    def test_run_names_and_bundles(self):
        self.assertEqual(R3.run_name("g09", 166), f"{R3.P}_g09_nb1999_codebatch_predict0_c8_20k_s166")
        self.assertEqual(R3.run_name("g03", 167), f"{R3.P}_g03_codebatch_predict0_c8_20k_s167")
        self.assertEqual(R3.bundle_path("g10", 168).parent, R3.B293)
        self.assertEqual(R3.bundle_path("g00", 168, untrained=True).name, f"{R3.P}_g00_codebatch_predict0_c8_20k_s168.floor.npz")
        self.assertEqual(R3.bundle_path("g00", 168).parent, R3.B300)
        for parcel in ("g09", "g10"):  # stage 293's bundles exist under these names
            for s in R3.SEEDS:
                self.assertTrue(R3.bundle_path(parcel, s).exists(), parcel)
                self.assertTrue(R3.bundle_path(parcel, s, untrained=True).exists(), parcel)


class Regional(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.saved = (R3.B300, R3.B293)
        R3.B300 = R3.B293 = self.dir
        self.zc = R3.test_rows()

    def tearDown(self):
        R3.B300, R3.B293 = self.saved
        self.tmp.cleanup()

    def fill(self, seed, untrained=False):
        for i, parcel in enumerate(R3.PARCELS):
            write_bundle(R3.bundle_path(parcel, seed, untrained), self.zc, float(i), untrained, R3.run_name(parcel, seed))

    def test_blocks_in_parcel_order(self):
        self.fill(166)
        path = R3.regional(166, self.zc, out_dir=self.dir / "codes")
        d = np.load(path, allow_pickle=True)
        self.assertEqual(d["code_test"].shape, (2, 1000, 128))
        for i in range(16):
            self.assertTrue(np.all(d["code_test"][0][:, 8 * i : 8 * (i + 1)] == i))
            self.assertTrue(np.all(d["code_test"][1][:, 8 * i : 8 * (i + 1)] == i + 0.5))
        self.assertTrue(np.array_equal(d["zc_test"], self.zc))
        self.assertEqual(json.loads(str(d["meta"]))["blocks"]["g10"], [80, 88])

    def test_refuses_other_rows(self):
        self.fill(167)
        p = R3.bundle_path("g04", 167)
        zc = self.zc.copy()
        zc[0] += 1.0
        write_bundle(p, zc, 4.0, False, R3.run_name("g04", 167))
        with self.assertRaises(SystemExit):
            R3.regional(167, self.zc, out_dir=self.dir / "codes")

    def test_refuses_a_floor_as_trained(self):
        self.fill(168)
        write_bundle(R3.bundle_path("g12", 168), self.zc, 12.0, True, R3.run_name("g12", 168))
        with self.assertRaises(SystemExit):
            R3.regional(168, self.zc, out_dir=self.dir / "codes")

    def test_refuses_another_run(self):
        self.fill(169)
        write_bundle(R3.bundle_path("g12", 169), self.zc, 12.0, False, R3.run_name("g13", 169))
        with self.assertRaises(SystemExit):
            R3.regional(169, self.zc, out_dir=self.dir / "codes")


class Rules(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_fr_words(self):
        base = [0.98, 0.86, 0.24, 0.94, 0.95, 0.96, 0.86]
        er = {s: code_row([0.98, 0.86, 0.64 + 0.001 * (s - 166), 0.80, 0.95, 0.96, 0.86]) for s in R3.SEEDS}
        r = {s: code_row([*base[:2], 0.20 + 0.001 * (s - 166), 0.94, *base[4:]]) for s in R3.SEEDS}
        fr = {f: (d, RU.FR_WORDS.get(w, w)) for f, (d, w) in R86.rule_f(er, r).items()}
        self.assertEqual(fr["burden"][1], "E's network reads more")
        self.assertEqual(fr["thickness"][1], "C's network reads more")
        self.assertEqual(fr["brain"][1], "level")

    def test_gate_m(self):
        banks = self.dir / "banks"
        banks.mkdir()
        log = self.dir / "banks.log"
        text = []
        for parcel in R3.NEW:
            files = {f"{s}_{v}.npy": {"inside_max_diff": 0.0, "outside_max_abs": 0.0, "sha256": "x"}
                     for s in ("train", "val", "test") for v in ("t1_04", "flair")}
            (banks / f"manifest_{parcel}.json").write_text(json.dumps({"label": int(parcel[1:]), "writer_sha256": "72cc9b5a460f", "files": files}))
            text.append(f"2026-12-21 19:00:00 {parcel}: written (gate M passes), copied, its six scans and manifest have the PC's checksums, its ten links are the PC's; the PC copy removed")
        log.write_text("\n".join(text) + "\n")
        saved = RU.HERE
        RU.HERE = self.dir
        try:
            self.assertEqual(RU.gate_m(log), [])
            m = json.loads((banks / "manifest_g03.json").read_text())
            m["files"]["test_flair.npy"]["outside_max_abs"] = 0.5
            (banks / "manifest_g03.json").write_text(json.dumps(m))
            self.assertTrue(any("g03" in p for p in RU.gate_m(log)))
        finally:
            RU.HERE = saved

    def test_gate_w_arguments(self):
        runs = self.dir / "runs"
        log = self.dir / "submit.log"
        log.write_text("the trainer and the 36 repo files it imports are the same on the cluster\n"
                       "the bundler and the 40 repo files it imports are the same on the cluster\n")
        for s in (166,):
            base = {"bank": "b", "out": "o", "seed": str(s), "content_units": "8", "code_neighbours": "31"}
            (runs / R3.run_name("g10", s)).mkdir(parents=True)
            (runs / R3.run_name("g10", s) / "report.json").write_text(json.dumps({"args": base}))
            for parcel in R3.NEW:
                name = R3.run_name(parcel, s)
                args = {**base, "bank": f"out/burden_feasibility_20261102/bank_causal_nofield_fixedpos_{parcel}",
                        "out": f"out/burden_feasibility_20261102/runs/{name}"}
                (runs / name).mkdir()
                (runs / name / "report.json").write_text(json.dumps({"args": args}))
        self.assertEqual(RU.gate_w(log, (166,), runs), [])
        name = R3.run_name("g05", 166)
        a = json.loads((runs / name / "report.json").read_text())
        a["args"]["code_neighbours"] = "1999"
        (runs / name / "report.json").write_text(json.dumps(a))
        self.assertTrue(any("g05" in p and "code_neighbours" in p for p in RU.gate_w(log, (166,), runs)))
        log.write_text("the trainer and the 36 repo files it imports are the same on the cluster\n")
        self.assertTrue(any("bundler" in p for p in RU.gate_w(log, (166,), runs)))
        a["args"]["code_neighbours"] = "31"
        (runs / name / "report.json").write_text(json.dumps(a))
        log.write_text("the trainer and the 36 repo files it imports are the same on the cluster\n"
                       "the bundler and the 41 repo files it imports are the same on the cluster, but for bank.py: the "
                       "cluster's is the 24 Nov version without --lesion-position sections; the CAUSAL_FACTORS and "
                       "CAUSAL_EDGES the bundler reads are equal\n")
        self.assertEqual(RU.gate_w(log, (166,), runs), [])
        log.write_text("the trainer and the 36 repo files it imports are the same on the cluster\n"
                       "the bundler and the 41 repo files it imports are the same on the cluster, but for bank.py: other\n")
        self.assertTrue(any("bundler" in p for p in RU.gate_w(log, (166,), runs)))

    def make(self, seeds, early):
        """A full set of inputs for rules(): banks log and manifests, submit log, runs, logs and reads."""
        banks = self.dir / "banks"
        banks.mkdir(exist_ok=True)
        lines = []
        for parcel in R3.NEW:
            files = {f"{s}_{v}.npy": {"inside_max_diff": 0.0, "outside_max_abs": 0.0, "sha256": "x"}
                     for s in ("train", "val", "test") for v in ("t1_04", "flair")}
            (banks / f"manifest_{parcel}.json").write_text(json.dumps({"label": int(parcel[1:]), "writer_sha256": "72cc9b5a460f", "files": files}))
            lines.append(f"t {parcel}: written (gate M passes), copied, its six scans and manifest have the PC's checksums, x")
        (self.dir / "banks.log").write_text("\n".join(lines) + "\n")
        (self.dir / "submit.log").write_text("the trainer and the 36 repo files it imports are the same on the cluster\n"
                                            "the bundler and the 40 repo files it imports are the same on the cluster\n")
        runs, logs = self.dir / "runs", self.dir / "logs"
        logs.mkdir(exist_ok=True)
        for s in seeds:
            base = {"bank": "b", "out": "o", "seed": str(s)}
            (runs / R3.run_name("g10", s)).mkdir(parents=True, exist_ok=True)
            (runs / R3.run_name("g10", s) / "report.json").write_text(json.dumps({"args": base}))
            for parcel in R3.NEW:
                name = R3.run_name(parcel, s)
                (runs / name).mkdir(exist_ok=True)
                (runs / name / "report.json").write_text(json.dumps({"args": {**base,
                    "bank": f"out/burden_feasibility_20261102/bank_causal_nofield_fixedpos_{parcel}",
                    "out": f"out/burden_feasibility_20261102/runs/{name}"}}))
                (logs / f"{name}.log").write_text("step    50 global 10.000 0.3s/step\nstep 20000 global 3.000 0.3s/step\n"
                                                  "step 20000 code volume R2 T1 +0.7\nDONE\n")
        blocks = {}
        for s in seeds:
            for parcel in R3.NEW:
                blocks[f"{parcel}_s{s}"] = {"rows_match": True, "own": own([0.5, 0.1, 0.0, 0.4, 0.0, 0.9, 0.5])}
                blocks[f"f{parcel}_s{s}"] = {"rows_match": True, "own": own([0.1] * 7)}
        er = {f"er_s{s}": code_row([0.99, 0.83, 0.65 + 0.001 * (s - 166), 0.90, 0.95, 0.96, 0.85]) for s in seeds}
        fer = {f"fer_s{s}": code_row([0.9, 0.3, 0.0, 0.5, 0.6, 0.9, 0.4], complete=False) for s in seeds}
        reads = {"gate_g": {"largest_gap": 0.0, "verdicts_same": True, "passes": True}, "seeds": list(seeds),
                 "blocks": blocks, "er": er, "fer": fer}
        path = self.dir / "reads.json"
        path.write_text(json.dumps(reads))
        saved = RU.HERE
        RU.HERE = self.dir
        out = io.StringIO()
        try:
            with redirect_stdout(out):
                report, lines = RU.rules(path, early, banks_log=self.dir / "banks.log", submit_log=self.dir / "submit.log",
                                         logs=logs, runs=runs)
        finally:
            RU.HERE = saved
        return report, "\n".join(lines)

    def test_early_reads_no_rule(self):
        report, text = self.make((166,), early=True)
        self.assertIn("EARLY READ", text)
        self.assertNotIn("rule Q", text)
        self.assertNotIn("ANSWER", text)
        self.assertIn("ER s166: complete", text)
        self.assertNotIn("Q", report)

    def test_full_reads_every_rule(self):
        report, text = self.make(R3.SEEDS, early=False)
        for line in ("gate M (the banks): passes", "gate W (the code and the commands): passes", "gate T: passes",
                     "rule Q: ER complete in 5 of 5: complete", "rule F10", "rule F128", "rule FR", "ANSWER:",
                     "ANSWER against C's regional code"):
            self.assertIn(line, text)
        self.assertEqual(report["FR"]["burden"][1], "E's network reads more")  # .65 against R's .13-.47
        self.assertEqual(report["F10"]["burden"][1], "level")  # .65-.66 against E10's .58-.68
        self.assertIn("g09 (stage 293)", text)

    def test_a_failed_gate_stops_the_read(self):
        report, text = self.make((166,), early=True)
        (self.dir / "banks.log").write_text("")
        saved = RU.HERE
        RU.HERE = self.dir
        try:
            with redirect_stdout(io.StringIO()):
                _, lines = RU.rules(self.dir / "reads.json", True, banks_log=self.dir / "banks.log",
                                    submit_log=self.dir / "submit.log", logs=self.dir / "logs", runs=self.dir / "runs")
        finally:
            RU.HERE = saved
        self.assertIn("a gate fails: nothing it covers is read", "\n".join(lines))


if __name__ == "__main__":
    unittest.main()
