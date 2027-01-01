"""Stage 334's training wrapper on made-up scans and reports: the sizes of shift it lets through, what the trainer does with them, and
what the wrapper refuses. The training itself is tested by mock334.sh train.
PYTHONPATH: stage 301 (its warm.py first), stage 305, stage 333, the stage root, the shim, the repository."""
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
sys.path[:0] = [str(HERE), *(str(HERE.parent / f"stage{s}") for s in (301, 305, 333)), str(HERE.parents[1])]
import test_whole333 as T3  # noqa: E402
import warm  # noqa: E402
import whole334 as W  # noqa: E402


def report(arm="Z", **other):
    name, shift = W.ARMS[arm]
    return T3.report(jitter=str(shift), out=f"runs/a_c512_20k{name}aeenc_s42", **other)


class Shifts(unittest.TestCase):
    def test_what_the_trainer_does_with_a_smaller_shift(self):
        grid = torch.stack(torch.meshgrid(*[torch.arange(33.0) - 16] * 3, indexing="ij"))
        ball = torch.exp(-(grid**2).sum(0) / 18)[None, None].repeat(40, 1, 1, 1, 1)  # round and in the middle: turns leave it where it is
        middle = lambda y: ((y[:, 0, None] * grid).sum((2, 3, 4)) / y[:, 0].sum((1, 2, 3))[:, None]).numpy()
        moved, states = {}, []
        for shift in (1.5, 0.75, 0.0):
            rng = np.random.default_rng(43)
            moved[shift] = middle(warm.jitter(ball, shift, 3.0, rng))
            states.append(rng.bit_generator.state["state"]["state"])
        self.assertEqual(len(set(states)), 1)  # every size of shift draws as many random numbers: the arms see the same batches and turns
        self.assertLess(np.abs(moved[0.0]).max(), 1e-3)
        np.testing.assert_allclose(moved[0.75], moved[1.5] / 2, atol=2e-3)  # H's shifts are half of S's, draw by draw
        self.assertGreater(np.abs(moved[0.75]).max(), 0.6)
        self.assertLess(np.abs(moved[0.75]).max(), 0.76)
        ramp = grid[:1][None]  # without shifts the turns are still there
        self.assertGreater((warm.jitter(ramp, 0.0, 3.0, np.random.default_rng(1)) - ramp).abs()[0, 0, 5:-5, 5:-5, 5:-5].max(), 0.2)

    def test_names_and_shifts(self):
        root, seen = T3.bank(Path(tempfile.mkdtemp(dir=self.tmp)) / "bank_n4_96"), {}

        def go(run, jitter):
            command = [root, str(Path(self.tmp) / run), "cold", "4", "4", "--t1key", "t1", "--jitter", jitter]
            out = io.StringIO()
            with mock.patch.object(warm, "main", lambda: seen.update(argv=list(sys.argv), served=warm.Bank)), mock.patch.object(warm, "Bank", warm.Bank), \
                    mock.patch.object(sys, "argv", ["x"]), mock.patch.object(warm, "pick_device", lambda: "cpu"), contextlib.redirect_stdout(out):
                W.train(*command)
            self.assertEqual((seen["argv"][1:], seen["served"].__name__), (command, "RegionBank"))
            return out.getvalue()

        for run, jitter, said in (("a_20k_j0p75_s42", "0.75", "0.75"), ("a_20k_j0_s42", "0", "0.0"), ("a_500_j1p5_s42", "1.5", "1.5")):  # `said` is what job_train.sh looks for
            self.assertIn(f"equal to the bank's on 16 people; shifts of up to {said} voxels", go(run, jitter))
        for run, jitter in (("a_20k_j0_s42", "0.75"), ("a_20k_j0p75_s42", "0"), ("a_20k_j1p5_s42", "0"), ("a_20k_j3_s42", "3"), ("a_20k_s42", "0"), ("a_j0_j0p75_s42", "0")):
            with self.assertRaises(SystemExit):
                go(run, jitter)
        with mock.patch.object(W, "WRAPPER_SHA", "0" * 12), self.assertRaises(SystemExit):
            go("a_20k_j0_s42", "0")

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = folder.name

    def curve(self, arm, loaded, seed="42"):
        tmp = Path(self.tmp)
        (tmp / "r.json").write_text(json.dumps(loaded))
        (tmp / "log").write_text("step 50 global 2.500 .1s/step\nstep 60 global 0.250 .1s/step\n")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            W.curve(arm, tmp / "r.json", tmp / "log", seed, "60", "20", tmp / "c.json")
        return out.getvalue().strip(), json.loads((tmp / "c.json").read_text())

    def test_the_curve(self):
        for arm in "HZ":
            printed, found = self.curve(arm, report(arm))
            self.assertEqual((printed, found["stop"], found["arm"], found["seed"], len(found["curve"])), ("40", 40, arm, 42, 4))  # the earlier of a tie
            self.assertEqual(found["training_loss"], {"first": 2.5, "last": 0.25})
        for arm, wrong in (("H", report("Z")), ("Z", report("H")), ("Z", T3.report()), ("Z", report(rotate="0.0")), ("Z", report(bank="x/bank_n4_192")), ("Z", report(seed="1")),
                           ("Z", report(content_units="32")), ("Z", report(steps=40)), ("Z", report(losses=(3.0, 1.0, float("nan"), 0.5))), ("Z", report(losses=(3.0, 1.0, 0.5)))):
            with self.assertRaises(SystemExit):
                self.curve(arm, wrong)
        renamed = report("Z")
        renamed["args"]["out"] = "runs_j0_/a_j0p75_s42"  # the folder above does not count
        with self.assertRaises(SystemExit):
            self.curve("Z", renamed)

    def test_the_repeat(self):
        tmp = Path(self.tmp)
        lines = lambda add: "".join(f"step {k:>5} global {4 / k + add:.3f} 0.80s/step\n" for k in range(50, 501, 50))
        for name, text in (("s", "header\n" + lines(0) + "step   550 global 0.001 0.8s/step\n"), ("again", lines(0.004)), ("own", lines(0.5)), ("short", lines(0).split("step   500")[0])):
            (tmp / name).write_text(text)
        for name, arm in (("s.json", "H"), ("own.json", "Z")):
            (tmp / name).write_text(json.dumps(report(arm)))
        go = lambda again: W.repeat(tmp / "s", tmp / "s.json", again, tmp / "own", tmp / "own.json", tmp / "out.json")
        with contextlib.redirect_stdout(io.StringIO()):
            go(tmp / "again")
        found = json.loads((tmp / "out.json").read_text())
        self.assertEqual(found["losses"]["100"], [0.04, 0.044, 0.54])
        self.assertEqual((len(found["losses"]), found["start"]["new"]["heldout_loss"]), (10, 3.0))
        with self.assertRaises(SystemExit):
            go(tmp / "short")


if __name__ == "__main__":
    unittest.main()
