"""Stage 341, step 2: tests, on a processor.   python -m unittest test2_341"""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import long341 as G
import step2_341 as Z
from test341 import A, S, T, few, small


class Longer(unittest.TestCase):
    def test_the_first_runs_go_on_as_if_never_cut(self):
        fast = dict(POOL=60, EVERY=10, READS=(0, 10, 20), KEEP=10, MEAN=10)
        for goal in ("rebuild", "match"):
            with tempfile.TemporaryDirectory() as d, mock.patch.multiple(T, **fast), mock.patch.object(S, "held_out", few), mock.patch.object(G, "READS", (0, 10, 20)), contextlib.redirect_stdout(io.StringIO()):
                go = (lambda seeds, steps, out: A.train("disc10", seeds, steps, out)) if goal == "rebuild" else (lambda seeds, steps, out: T.train("disc10", "match", "random", seeds, steps, out))
                go([1, 2, 3], 10, Path(d) / "a")
                G.go_on(Path(d) / "a", Path(d) / "cut", 2, 20, "cpu")
                go([1, 2, 3], 20, Path(d) / "a")
                whole, cut = np.load(Path(d) / "a/run.npz"), np.load(Path(d) / "cut/run.npz")
                self.assertEqual(cut["codes"].shape[1], 2)
                moved = np.abs(whole["codes"][-1] - whole["codes"][0]).max()
                flat = lambda c: T.level(torch.as_tensor(c)).numpy()
                self.assertLess(np.abs(flat(whole["codes"][:, :2]) - flat(cut["codes"])).max(), .02)
                self.assertGreater(moved, .001)
                np.testing.assert_allclose(whole["losses"][:2], cut["losses"], rtol=1e-3)


class Options(unittest.TestCase):
    def test_units_and_quarter(self):
        seen, forward = [], A.Autoencoders.forward
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(T, POOL=60, EVERY=10, READS=(0, 10), KEEP=10, MEAN=10), mock.patch.object(S, "held_out", few), \
                contextlib.redirect_stdout(io.StringIO()), mock.patch.object(A.Autoencoders, "forward", autospec=True, side_effect=lambda net, x: seen.append(x.detach().clone()) or forward(net, x)):
            A.train("disc10", [1], 10, Path(d) / "a", units=64, quarter=True)
            self.assertEqual(np.load(Path(d) / "a/run.npz")["codes"].shape, (2, 1, 2, 60, 64))
        for x in seen:
            self.assertEqual(float(x[..., 32:, :].abs().max()), 0); self.assertEqual(float(x[..., :32].abs().max()), 0); self.assertGreater(float(x[..., :32, 32:].abs().max()), 0)

    def test_without_them_nothing_changed_since_step_1(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("before", Path(A.__file__).parent / "step1/train341.py")
        before = importlib.util.module_from_spec(spec)
        with mock.patch.object(Path, "resolve", lambda self: Path(A.__file__).parent / "train341.py" if self.name == "train341.py" else self.absolute()):
            spec.loader.exec_module(before)
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(T, POOL=60, EVERY=10, READS=(0, 10, 20), KEEP=10, MEAN=10), mock.patch.object(S, "held_out", few), contextlib.redirect_stdout(io.StringIO()):
            before.train("disc10", [1], 20, Path(d) / "old")
            A.train("disc10", [1], 20, Path(d) / "new")
            np.testing.assert_array_equal(np.load(Path(d) / "old/run.npz")["codes"], np.load(Path(d) / "new/run.npz")["codes"])


class Rules(unittest.TestCase):
    def reads(self, good, n=5, low=.0):
        r = np.full((n, 2), .7); r[good:, 1] = low
        return r

    def test_five_runs(self):
        t = np.full((3, 2), .8)
        for good, want in ((5, "held"), (4, "held"), (3, "in part"), (2, "in part"), (1, "missed"), (0, "missed")):
            r = self.reads(good)
            self.assertEqual(Z.word({0: r, 20000: r, 40000: r, 50000: r}, t)[:2], (want, good))

    def test_late_or_lost(self):
        by = lambda a, b, c: {50000: self.reads(0), 300000: a, 500000: b, 600000: c}
        self.assertEqual(Z.late(by(self.reads(1), self.reads(4), self.reads(4)))[0], "late")
        self.assertEqual(Z.late(by(self.reads(4), self.reads(2), self.reads(2))), ("late", {300000: 4, 600000: 2}, 300000))
        self.assertEqual(Z.late(by(self.reads(0), self.reads(1), self.reads(1)))[0], "lost, as far as we can see")
        self.assertEqual(Z.late(by(self.reads(0), self.reads(1), self.reads(1, low=.1)))[0], "not settled")
        self.assertEqual(Z.late(by(self.reads(0), self.reads(3), self.reads(3)))[0], "not settled")


if __name__ == "__main__":
    unittest.main()
