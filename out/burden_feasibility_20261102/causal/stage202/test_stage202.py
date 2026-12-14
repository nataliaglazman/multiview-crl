"""Tests for stage 202's copy of warm.py (--tau-cycle), torch only on the parser. check_copy.py runs the trainer itself,
original against copy, on a synthetic stand-in bank. Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage202:\
out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage202/test_stage202.py
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import warm as W  # noqa: E402

assert Path(W.__file__).resolve().parent == HERE, W.__file__

RECIPE = ["--pool", "tail", "--t1key", "t1", "--real", "--residual", "--jitter", "3", "--rotate", "3", "--patch-weight",
          "0", "--contrastive-loss-type", "infonce", "--predict-weight", "1", "--content-units", "20", "--code-batches",
          "500", "--code-neighbours", "31", "--seed", "42"]


def run_main(extra):
    argv = ["warm.py", "/nonexistent/bank", "/nonexistent/out", "cold", "20000", "2000", *RECIPE, *extra]
    with mock.patch.object(sys, "argv", argv):
        return W.main()


class Schedule(unittest.TestCase):
    def test_paper_formula(self):
        # Kukleva et al.: (tau+ - tau-) (1 + cos(2 pi t / T)) / 2 + tau-, t from 0
        for step in (1, 7, 1000, 2001, 3999, 4000, 4001, 12345, 20000):
            t = step - 1
            want = (1.0 - 0.1) * (1 + np.cos(2 * np.pi * t / 4000)) / 2 + 0.1
            self.assertAlmostEqual(W.cycled_tau(step, 0.1, 4000), want, places=12)

    def test_landmarks(self):
        self.assertAlmostEqual(W.cycled_tau(1, 0.1, 4000), 1.0, places=12)  # starts high
        for low in (2001, 6001, 10001, 14001, 18001):  # the recipe's temperature half a period on
            self.assertAlmostEqual(W.cycled_tau(low, 0.1, 4000), 0.1, places=12)
        for high in (4001, 8001, 16001):
            self.assertAlmostEqual(W.cycled_tau(high, 0.1, 4000), 1.0, places=12)
        self.assertGreater(W.cycled_tau(20000, 0.1, 4000), 0.999)  # the read step is at the high end

    def test_bounds_and_cycles(self):
        taus = np.array([W.cycled_tau(s, 0.1, 4000) for s in range(1, 20001)])
        self.assertGreaterEqual(taus.min(), 0.1 - 1e-12)
        self.assertLessEqual(taus.max(), 1.0 + 1e-12)
        minima = np.sum((taus[1:-1] < taus[:-2]) & (taus[1:-1] <= taus[2:]))
        self.assertEqual(minima, 5)  # five cycles in 20,000 steps

    def test_upper_bound_is_the_papers(self):
        self.assertEqual(W.TAU_MAX, 1.0)


class Parser(unittest.TestCase):
    def assert_refused(self, extra):
        with self.assertRaises(ValueError) as e:
            run_main(extra)
        self.assertIn("--tau-cycle", str(e.exception))

    def test_refuses_with_tau(self):
        self.assert_refused(["--tau-cycle", "4000", "--tau", "0.3"])

    def test_refuses_with_imix(self):
        self.assert_refused(["--tau-cycle", "4000", "--imix"])

    def test_refuses_with_projector(self):
        self.assert_refused(["--tau-cycle", "4000", "--projector", "64"])

    def test_refuses_a_short_period(self):
        self.assert_refused(["--tau-cycle", "1"])

    def test_off_by_default(self):
        p = W.parser() if hasattr(W, "parser") else None
        if p is None:
            self.assertIn('"--tau-cycle",\n        type=int,\n        default=None', Path(W.__file__).read_text())
        else:
            self.assertIsNone(p.parse_args(["b", "o", "cold", "1", "1"]).tau_cycle)


if __name__ == "__main__":
    unittest.main()
