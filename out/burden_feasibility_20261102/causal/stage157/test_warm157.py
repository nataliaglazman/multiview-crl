"""Stage 157 step 3's gate (rules in HANDOFF section 6): warm157.py, the cluster's tracked warm.py (commit 1bf7c96,
sha256 69506dc92387) with --resume, on a stand-in bank on the CPU. A run stopped after an evaluation and resumed must
reach the same weights, to 1e-6, as the same run uninterrupted; without a stop it must train the same weights as the
tracked warm.py. Stage 131's flags, with fewer steps, evaluations and code batches so the stops fall between
neighbourhood rebuilds (the sampler's own state is then what carries the run on).

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage157/test_warm157.py
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
REPO = D.parents[1]
TRACKED = ("1bf7c96", "69506dc92387")
EDGE = 32
SIZES = {"train": 40, "val": 34}
STEPS, EVERY, CODE_BATCHES = 12, 4, 6
RECIPE = ["--pool", "tail", "--t1key", "t1", "--real", "--residual", "--jitter", "3", "--rotate", "3",
          "--patch-weight", "0", "--contrastive-loss-type", "infonce", "--predict-weight", "1",
          "--code-batches", str(CODE_BATCHES), "--code-neighbours", "31", "--content-units", "20",
          "--device", "cpu"]


def stand_in_bank(root):
    """Two views and their residuals, float16 as adni_bank.py writes them, zero outside a sphere."""
    rng = np.random.default_rng(0)
    grid = np.indices((EDGE,) * 3) - (EDGE - 1) / 2
    brain = (grid**2).sum(0) < (0.42 * EDGE) ** 2
    root.mkdir()
    for split, n in SIZES.items():
        shared = rng.normal(size=(n, 1, 1, 1)) * grid[0] / EDGE
        for key in ("t1", "flair"):
            x = (shared + 0.5 * rng.normal(size=(n,) + (EDGE,) * 3)) * brain
            np.save(root / f"{split}_{key}.npy", x.astype(np.float16))
            np.save(root / f"{split}_{key}_res.npy", (0.3 * rng.normal(size=x.shape) * brain).astype(np.float16))
        np.save(root / f"{split}_ids.npy", np.array([f"s{i}" for i in range(n)]))


class Resume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.code = cls.tmp / "code"
        (cls.code / "reference").mkdir(parents=True)
        shutil.copy(D / "reference" / "flags.txt", cls.code / "reference" / "flags.txt")
        shutil.copy(HERE / "warm157.py", cls.code / "warm157.py")
        tracked = subprocess.run(["git", "show", f"{TRACKED[0]}:out/burden_feasibility_20261102/warm.py"], cwd=REPO,
                                 capture_output=True, check=True).stdout
        assert hashlib.sha256(tracked).hexdigest().startswith(TRACKED[1])
        (cls.code / "warm.py").write_bytes(tracked)
        cls.bank = cls.tmp / "bank"
        stand_in_bank(cls.bank)
        cls.env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
                       PYTHONPATH=os.pathsep.join([str(D), str(REPO / "out/regional_pilot_20261028/shim"), str(REPO)]))
        cls.whole = cls.train("warm157.py", "whole", "--resume")
        cls.tracked = cls.train("warm.py", "tracked")
        first = cls.train("warm157.py", "stopped", "--resume", "--stop-at", "4")
        assert "STOPPED at step 4" in first, first[-2000:]
        cls.middle_files = {p.name for p in (cls.tmp / "stopped").iterdir()}
        second = cls.train("warm157.py", "stopped", "--resume", "--stop-at", "8")
        assert "resumed from step 4" in second and "STOPPED at step 8" in second, second[-2000:]
        cls.last = cls.train("warm157.py", "stopped", "--resume")
        assert "resumed from step 8" in cls.last, cls.last[-2000:]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    @classmethod
    def train(cls, script, out, *extra, check=True):
        cmd = [sys.executable, str(cls.code / script), str(cls.bank), str(cls.tmp / out), "cold", str(STEPS),
               str(EVERY), *RECIPE, "--seed", "42", *extra]
        done = subprocess.run(cmd, env=cls.env, capture_output=True, text=True)
        if check and done.returncode:
            raise AssertionError(f"{script} failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
        return done.stdout + done.stderr

    def assert_same_weights(self, a, b):
        left = torch.load(self.tmp / a / "model.pt", map_location="cpu", weights_only=False)
        right = torch.load(self.tmp / b / "model.pt", map_location="cpu", weights_only=False)
        self.assertEqual(left["step"], STEPS)
        self.assertEqual(right["step"], STEPS)

        def flat(state, prefix=""):
            for k, v in state.items():
                if isinstance(v, dict):
                    yield from flat(v, f"{prefix}{k}.")
                elif torch.is_tensor(v):
                    yield f"{prefix}{k}", v

        left, right = dict(flat(left)), dict(flat(right))
        self.assertEqual(set(left), set(right))
        self.assertTrue(any(k.startswith("model.") for k in left) and any(k.startswith("pool.") for k in left))
        self.assertTrue(any(k.startswith("predict.decoders.") for k in left))
        for k in left:
            if left[k].is_floating_point():
                torch.testing.assert_close(left[k], right[k], rtol=0, atol=1e-6, msg=k)
            else:
                self.assertTrue(torch.equal(left[k], right[k]), k)

    def history(self, out):
        return json.loads((self.tmp / out / "report.json").read_text())["history"]

    def test_resumed_equals_uninterrupted(self):
        self.assert_same_weights("stopped", "whole")
        self.assertEqual([r["step"] for r in self.history("stopped")], [0, 4, 8, 12])
        self.assertEqual(self.history("stopped"), self.history("whole"))

    def test_without_a_stop_equals_the_tracked_warm(self):
        self.assert_same_weights("whole", "tracked")
        self.assertEqual(self.history("whole"), self.history("tracked"))
        self.assertFalse((self.tmp / "tracked" / "resume.pt").exists())

    def test_neighbourhoods_were_rebuilt_and_the_stops_fell_between(self):
        self.assertIn("step     7 code neighbourhoods rebuilt", self.last + self.whole)
        self.assertNotIn(4 % CODE_BATCHES, (0,))
        self.assertNotIn(8 % CODE_BATCHES, (0,))

    def test_a_snapshot_is_whole(self):
        self.assertIn("resume.pt", self.middle_files)
        self.assertNotIn("resume.tmp", self.middle_files)
        saved = torch.load(self.tmp / "stopped" / "resume.pt", map_location="cpu", weights_only=False)
        self.assertEqual(saved["step"], STEPS)
        for key in ("model", "pool", "decoders", "target_model", "whitening", "optimizer", "generators", "torch",
                    "sampler", "report"):
            self.assertIsNotNone(saved[key], key)
        self.assertEqual(saved["whitening"]["cov"].dtype, torch.float64)

    def test_a_finished_run_does_not_train_again(self):
        out = self.train("warm157.py", "stopped", "--resume")
        self.assertIn("resumed from step 12", out)
        self.assertNotIn("s/step", out)
        self.assert_same_weights("stopped", "whole")

    def test_refusals(self):
        for extra in (["--stop-at", "4"], ["--resume", "--stop-at", "5"], ["--resume", "--queue", "64"]):
            out = self.train("warm157.py", f"refused{len(extra)}{extra[-1]}", *extra, check=False)
            self.assertIn("ValueError", out, extra)


if __name__ == "__main__":
    unittest.main()
