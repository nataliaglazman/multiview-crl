"""Tests for stage 131's score_codes.py, summary.py and job.sh (no ADNI data, no training).

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage131:out/burden_feasibility_20261102:. \
    /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover -s out/burden_feasibility_20261102/causal/stage131 -p 'test_*.py'
"""

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_codes as SC  # noqa: E402
import summary as S  # noqa: E402

SIZES = {"train": 150, "val": 50, "test": 50}
ANCHORS = ("icv", "brain", "ventricle", "hippocampus", "thickness", "wmh", "asymmetry")


def toy(tmp):
    """Anchors and six exports: at 2 mm thickness is in the code, at 3 mm only weakly; everything else alike."""
    rng = np.random.default_rng(3)
    ids = {}
    count = 0
    for split, n in SIZES.items():
        ids[split] = np.array([f"{100 + count + i:03d}_S_{3000 + count + i:04d}" for i in range(n)])
        count += n
    every = np.concatenate([ids[s] for s in SIZES])
    latent = {a: rng.normal(size=len(every)) for a in ANCHORS}
    rows = []
    for i, s in enumerate(every):
        icv = 1500 + 100 * latent["icv"][i]
        row = {"subject": s, "pair_gap_days": "5", "icv": f"{icv:.3f}"}
        for a in ANCHORS[1:]:
            row[a] = f"{0.002 * icv + latent[a][i]:.4f}"
        rows.append(row)
    with open(tmp / "anchors.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    codes = {}
    for res, thick in (("2mm", 1.0), ("3mm", 0.2)):
        for seed in S.SEEDS:
            noise = np.random.default_rng(seed + (0 if res == "2mm" else 100))
            base = np.stack([latent["icv"], latent["ventricle"], latent["hippocampus"], thick * latent["thickness"],
                             latent["brain"], latent["wmh"]], 1)
            code = np.stack([base + 0.3 * noise.normal(size=base.shape) for _ in range(2)]).astype(np.float32)
            arrays, start = {}, 0
            for split, n in SIZES.items():
                arrays[f"code_{split}"], arrays[f"ids_{split}"] = code[:, start : start + n], ids[split]
                start += n
            label = S.P2.format(seed) if res == "2mm" else S.P3.format(seed)
            np.savez(tmp / f"{label}.npz", **arrays)
            codes[label] = tmp / f"{label}.npz"
    return codes


class Scoring(unittest.TestCase):
    def test_stand_in_is_panel_check(self):
        import panel_check

        rng = np.random.default_rng(0)
        x_train, x_test = rng.normal(size=(120, 7)), rng.normal(size=(40, 7))
        y = np.tanh(x_train[:, :2]).sum(1, keepdims=True) + 0.1 * rng.normal(size=(120, 1))
        ours, setting = SC.LooKernel(x_train, x_test).predict(y)
        theirs, their_setting = panel_check.LooKernel(x_train, x_test).predict(y)
        np.testing.assert_allclose(ours, theirs, atol=1e-10)
        self.assertEqual(setting, their_setting)

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            codes = toy(tmp)
            env = dict(os.environ, PYTHONPATH=str(HERE))  # no panel_check on the path, as on the cluster
            out = subprocess.run(
                [sys.executable, str(HERE / "score_codes.py"), str(tmp / "score.json"), "--anchors",
                 str(tmp / "anchors.csv"), "--codes", *[f"{k}={v}" for k, v in codes.items()]],
                capture_output=True, text=True, env=env, cwd=tmp)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            self.assertIn("panel_check: stand-in", out.stdout)
            text = (tmp / "score.json").read_text()
            self.assertNotIn("_S_", text)
            report = json.loads(text)
            result, shown = S.read(tmp / "score.json", tmp / "score.json")
            self.assertEqual(result["seeds"], [42, 1, 2])
            self.assertEqual(result["replica"]["kernel"], 0.0)
            self.assertTrue(result["T"].startswith("gain (thickness)"), shown)
            self.assertTrue(result["K"].startswith("keeps"), shown)
            label = S.P3.format(1)
            report["r2"]["same_visit"][label]["T1"]["kernel"]["brain"]["r2"] += 0.01
            (tmp / "reference.json").write_text(json.dumps(report))
            result, shown = S.read(tmp / "score.json", tmp / "reference.json")
            self.assertEqual(result["T"], "not read")
            self.assertIn("do not reproduce stage 105", shown)


class Rules(unittest.TestCase):
    @staticmethod
    def cells(targets, two, three):
        out = {}
        for t in targets:
            out[t] = {}
            for v in S.VIEWS:
                c = {"2mm": two, "3mm": three}
                c["delta"] = float(np.median(two) - np.median(three))
                c["above"], c["below"] = min(two) > max(three), max(two) < min(three)
                out[t][v] = c
        return out

    def test_rule_t(self):
        self.assertTrue(S.rule_t(self.cells(S.FINE, [0.30, 0.31, 0.32], [0.20, 0.22, 0.24])).startswith("gain"))
        self.assertEqual(S.rule_t(self.cells(S.FINE, [0.30, 0.18, 0.32], [0.20, 0.22, 0.24])), "unresolved")
        self.assertTrue(S.rule_t(self.cells(S.FINE, [0.10, 0.11, 0.12], [0.20, 0.22, 0.24])).startswith("loss"))
        self.assertTrue(S.rule_t(self.cells(S.FINE, [0.21, 0.22, 0.23], [0.20, 0.22, 0.24])).startswith("no gain"))
        mixed = self.cells(S.FINE, [0.21, 0.22, 0.23], [0.20, 0.22, 0.24])
        mixed["thickness"] = self.cells(["thickness"], [0.30, 0.31, 0.32], [0.20, 0.22, 0.24])["thickness"]
        mixed["hippocampus"] = self.cells(["hippocampus"], [0.10, 0.11, 0.12], [0.20, 0.22, 0.24])["hippocampus"]
        self.assertTrue(S.rule_t(mixed).startswith("gain"))  # a loss counts only if neither target gains

    def test_rule_k(self):
        self.assertTrue(S.rule_k(self.cells(S.REST, [0.50, 0.52, 0.53], [0.52, 0.53, 0.55])).startswith("keeps"))
        self.assertTrue(S.rule_k(self.cells(S.REST, [0.30, 0.31, 0.32], [0.50, 0.52, 0.53])).startswith("loses"))
        self.assertEqual(S.rule_k(self.cells(S.REST, [0.44, 0.47, 0.60], [0.50, 0.52, 0.53])), "unresolved")


FAKE_WARM = """import sys
out, seed = sys.argv[2], sys.argv[sys.argv.index('--seed') + 1]
if seed == '1':
    raise SystemExit('Traceback (most recent call last): fake failure')
import os; os.makedirs(out, exist_ok=True); open(out + '/model.pt', 'w').close()
print('step 20000 readouts: recalibrated top-1 0.900 @32 0.990'); print('DONE')
"""
FAKE_EXPORT = """import sys, os
out = sys.argv[2]; os.makedirs(out, exist_ok=True)
for run in sys.argv[3:]:
    name = os.path.basename(run); open(f'{out}/{name}.npz', 'w').close(); print('EXPORT', name + '.npz')
"""
FAKE_SCORE = """import sys, json
codes = sys.argv[sys.argv.index('--codes') + 1:]
open(sys.argv[1], 'w').write(json.dumps({'codes': codes})); print('panel_check: stand-in'); print('SCORE', sys.argv[1])
"""


class Job(unittest.TestCase):
    def test_last_job_scores_after_a_failure(self):
        """Seed 42 ends first (seed 1 still running: no score), seed 1 fails, seed 2 ends last and scores 42 and 2."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            D = root / "out" / "burden_feasibility_20261102"
            (D / "stage131").mkdir(parents=True)
            (D / "stage90").mkdir()
            shutil.copy(HERE / "job.sh", D / "stage131" / "job.sh")
            (D / "warm.py").write_text(FAKE_WARM)
            (D / "stage90" / "adni_width.py").write_text(FAKE_EXPORT)
            (D / "stage131" / "score_codes.py").write_text(FAKE_SCORE)
            bin_dir = Path(tmp) / "bin"
            bin_dir.mkdir()
            (bin_dir / "python").symlink_to(sys.executable)
            env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")

            def run(seed):
                return subprocess.run(["bash", str(D / "stage131" / "job.sh"), seed], capture_output=True, text=True,
                                      env=env)

            first = run("42")
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertIn("seed 1 is still running", first.stdout)
            failed = run("1")
            self.assertEqual(failed.returncode, 1)
            self.assertIn("seed 2 is still running", failed.stdout)
            last = run("2")
            self.assertEqual(last.returncode, 0, last.stdout + last.stderr)
            self.assertIn("scoring 2 seeds", last.stdout)
            O = D / "adni" / "stage131"
            self.assertTrue((O / "DONE").exists())
            codes = json.loads((O / "score.json").read_text())["codes"]
            self.assertEqual([c.split("=")[0] for c in codes],
                             ["2mm_s42", "adni_codebatch_predict1_c20_20k_s42", "2mm_s2",
                              "adni_codebatch_predict1_c20_20k_s2"])
            again = run("score")
            self.assertIn("already scored", again.stdout)


if __name__ == "__main__":
    unittest.main()
