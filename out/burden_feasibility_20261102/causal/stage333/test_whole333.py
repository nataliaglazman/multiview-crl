"""Stage 333's training wrapper on made-up scans and reports: the scans it serves, and what it refuses. The training itself is
tested by mock333.sh train. PYTHONPATH: stage 301 (its warm.py first), stage 305, the stage root, the shim, the repository."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage301"), str(HERE.parent / "stage305"), str(HERE.parents[1])]
import region305 as R  # noqa: E402
import warm  # noqa: E402
import whole333 as W  # noqa: E402


def bank(root, edge=32):
    rng = np.random.default_rng(333)
    root.mkdir()
    for split, n in (("train", 40), ("val", 12)):
        for view in ("t1", "flair"):
            scan = rng.standard_normal((n, edge, edge, edge), dtype=np.float32).astype(np.float16)
            scan[:, :2] = 0  # outside the head
            np.save(root / f"{split}_{view}.npy", scan)
    return str(root)


def report(jitter="1.5", steps=60, every=20, losses=(3.0, 1.0, 0.5, 0.5), **other):
    args = {"content_units": "512", "cut_residual": "True", "backbone": "ae", "code_neighbours": "31", "seed": "42", "steps": str(steps), "t1key": "t1",
            "residual": "False", "real": "True", "jitter": jitter, "rotate": "3.0", "bank": "x/bank_n4_96", "out": "runs/a_c512_20k_j1p5_s42", **other}
    history = [{"step": k, "heldout": {"heldout_loss": v, "top1": {"mean": 0.5}, "train_top1": {"mean": 0.6}, "effective_rank": {"t1": 9.0, "flair": 8.0}}}
               for k, v in zip(range(0, steps + 1, every), losses)]
    return {"args": args, "history": history}


class Whole(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)

    def test_the_scans_are_the_trainers_own(self):
        root, everything = bank(self.tmp / "bank_n4_96"), np.ones((32, 32, 32), bool)
        ours, rng = R.region_bank(warm.Bank, everything), np.random.default_rng(0)
        self.assertEqual(R.check(ours, everything, root, "t1", "cpu"), 16)
        for split in ("train", "val"):
            a, b = (c(root, split, "t1", None, False, real=True) for c in (ours, warm.Bank))
            self.assertEqual(len(a), len(b))
            for rows in (rng.permutation(len(b))[:32], np.array([3, 3, 1]), np.arange(5)):
                self.assertTrue(torch.equal(a.images(rows, "cpu"), b.images(rows, "cpu")))
        seen = [c(root, "train", "t1", 12, False, True) for c in (ours, warm.Bank)]  # the trainer reads the first people like this
        self.assertEqual([len(x) for x in seen], [12, 12])
        ours(root, "val", "t1", None, False, real=True).boxes("cpu")[1][0, 20, 20, 20] += 1
        with self.assertRaises(SystemExit):
            R.check(ours, everything, root, "t1", "cpu")

    def test_the_wrapper_refuses_a_wrong_name_or_trainer_and_passes_the_command_on(self):
        root, seen = bank(self.tmp / "bank_n4_96"), {}
        def go(run, jitter):
            command = [root, str(self.tmp / run), "cold", "4", "4", "--t1key", "t1", "--jitter", jitter]
            def main():
                seen.update(argv=list(sys.argv), served=warm.Bank)
            out = io.StringIO()
            with mock.patch.object(warm, "main", main), mock.patch.object(warm, "Bank", warm.Bank), mock.patch.object(sys, "argv", ["x"]), \
                    mock.patch.object(warm, "pick_device", lambda: "cpu"), contextlib.redirect_stdout(out):
                W.train(command)
                self.assertTrue(issubclass(seen["served"], object) and seen["served"].__name__ == "RegionBank")
            self.assertEqual(seen["argv"][1:], command)
            return out.getvalue()
        self.assertIn("equal to the bank's on 16 people; shifts of up to 1.5 voxels", go("a_20k_j1p5_s42", "1.5"))
        self.assertIn("shifts of up to 3.0 voxels", go("a_500_j3_s42", "3"))
        for run, jitter in (("a_20k_j1p5_s42", "3"), ("a_20k_j3_s42", "1.5"), ("a_20k_s42", "3"), ("a_j3_j1p5_s42", "3")):
            with self.assertRaises(SystemExit):
                go(run, jitter)
        with mock.patch.object(W, "TRAINER_SHA", "0" * 12), self.assertRaises(SystemExit):
            go("a_20k_j1p5_s42", "1.5")

    def curve(self, loaded, steps="60", every="20"):
        (self.tmp / "r.json").write_text(json.dumps(loaded))
        (self.tmp / "log").write_text("step 50 global 2.500 .1s/step\nstep 60 global 0.250 .1s/step\n")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            W.curve(self.tmp / "r.json", self.tmp / "log", "42", steps, every, self.tmp / "c.json")
        return out.getvalue().strip(), json.loads((self.tmp / "c.json").read_text())

    def test_the_curve(self):
        printed, found = self.curve(report())
        self.assertEqual((printed, found["stop"], found["seed"], len(found["curve"])), ("40", 40, 42, 4))  # the earlier of a tie
        self.assertEqual(found["training_loss"], {"first": 2.5, "last": 0.25})
        for wrong in (report("3.0"), report(rotate="6.0"), report(bank="x/bank_n4_192"), report(seed="1"), report(content_units="32"), report(out="runs/a_j3_s42"),
                      report(steps=40), report(losses=(3.0, 1.0, float("nan"), 0.5)), report(losses=(3.0, 1.0, 0.5))):
            with self.assertRaises(SystemExit):
                self.curve(wrong)

    def test_the_repeat(self):
        lines = lambda add: "".join(f"step {k:>5} global {4 / k + add:.3f} 0.80s/step\n" for k in range(50, 501, 50))
        (self.tmp / "old").write_text("header\n" + lines(0) + "step   550 global 0.001 0.8s/step\n")
        (self.tmp / "new").write_text(lines(0.004))
        for name in ("r", "s"):
            (self.tmp / name).write_text(json.dumps(report()))
        go = lambda new: W.repeat(self.tmp / "old", self.tmp / "r", new, self.tmp / "s", self.tmp / "out.json")
        with contextlib.redirect_stdout(io.StringIO()):
            go(self.tmp / "new")
        found = json.loads((self.tmp / "out.json").read_text())
        self.assertEqual(found["losses"]["100"], [0.04, 0.044])
        self.assertEqual((len(found["losses"]), found["start"]["S"]["heldout_loss"]), (10, 3.0))
        (self.tmp / "short").write_text(lines(0).split("step   500")[0])
        with self.assertRaises(SystemExit):
            go(self.tmp / "short")


if __name__ == "__main__":
    unittest.main()
