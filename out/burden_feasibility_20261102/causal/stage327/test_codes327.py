"""Stage 327: codes327.py on stage 319's made-up scans and its small test runs (32 voxels, 20 steps, on the CPU). Its codes must
be the ones stage 319's own export wrote for the same checkpoints.
  S319_STANDIN=standin319.py's folder  S319_RUNS=mock319.sh's folder a/adni   python test_codes327.py"""
import csv
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "stage319"), str(HERE.parent / "stage228"), str(ROOT),
                str(ROOT.parents[1] / "out/regional_pilot_20261028/shim"), str(ROOT.parents[1])]
import codes327 as C  # noqa: E402

STANDIN, ADNI = Path(os.environ["S319_STANDIN"]), Path(os.environ["S319_RUNS"])
C.SEEDS, C.STEPS = (42,), (10, 20)


class Codes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        shutil.copytree(STANDIN / "visits", root / "near")  # the same scans under other names stand for the new people
        rows = list(csv.DictReader(open(root / "near" / "people.csv")))
        with open(root / "near" / "people.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({**r, "subject": r["subject"].replace("998_", "997_")} for r in rows)
        self.root = root
        self.args = [str(root / "codes"), "--runs", str(ADNI / "runs"), "--bank", str(STANDIN / "bank"), "--far",
                     str(STANDIN / "visits"), "--near", str(root / "near"), "--workers", "2", "--threads", "1"]

    def tearDown(self):
        self.tmp.cleanup()

    def run_it(self):
        sys.argv = ["codes327.py", *self.args]
        return C.main()

    def test_the_codes_are_stage_319s(self):
        self.assertEqual(self.run_it(), 0)
        files = sorted(p.name for p in (self.root / "codes").glob("*.npz"))
        self.assertEqual(files, ["F_s42_00010.npz", "F_s42_00020.npz", "S_s42_00000.npz", "S_s42_00010.npz", "S_s42_00020.npz"])
        compared = 0
        for arm in "SF":
            stop = json.loads((ADNI / "stage319" / "curves" / f"{arm}_s42.json").read_text())["stop"]
            for step in {0, stop} if arm == "S" else {stop}:
                name = ADNI / "stage319" / "exports" / f"{C.NAME.format(arm=arm, seed=42)}_step{step:05d}"
                bank, both = np.load(f"{name}.npz"), np.load(f"{name}_visits.npz")
                z = np.load(C.file_of(self.root / "codes", arm, 42, step))
                for split in C.SPLITS:
                    np.testing.assert_allclose(z[f"code_{split}"], bank[f"code_{split}"], rtol=1e-4, atol=1e-5)
                for v in (1, 2):
                    np.testing.assert_allclose(z[f"code_far{v}"], both[f"code_visit{v}"], rtol=1e-4, atol=1e-5)
                    np.testing.assert_array_equal(z[f"code_near{v}"], z[f"code_far{v}"])
                compared += 1
        self.assertEqual(compared, 3)
        a, b = (np.load(C.file_of(self.root / "codes", arm, 42, 20))["code_far1"] for arm in "SF")
        self.assertGreater(np.abs(a - b).max(), 1e-3)  # the arms are different networks

    def test_a_damaged_file_is_made_again_and_a_wrong_run_refused(self):
        self.run_it()
        broken, kept = C.file_of(self.root / "codes", "S", 42, 10), C.file_of(self.root / "codes", "F", 42, 10)
        stamp = kept.stat().st_mtime_ns
        broken.write_bytes(broken.read_bytes()[:5000])
        self.run_it()
        self.assertTrue(C.good(broken))
        self.assertEqual(kept.stat().st_mtime_ns, stamp)
        runs = self.root / "runs"
        shutil.copytree(ADNI / "runs", runs)
        s, f = (runs / C.NAME.format(arm=x, seed=42) for x in "SF")
        shutil.copyfile(f / "report.json", s / "report.json")  # arm S's folder with arm F's report
        self.args[self.args.index("--runs") + 1] = str(runs)
        shutil.rmtree(self.root / "codes")
        with self.assertRaises(SystemExit):
            self.run_it()


if __name__ == "__main__":
    unittest.main()
