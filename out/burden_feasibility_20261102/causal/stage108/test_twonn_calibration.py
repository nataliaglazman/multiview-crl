"""Tests for stage 108's twonn_calibration.py.

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        python -m unittest discover -s out/burden_feasibility_20261102/causal/stage108 -p 'test_*.py'
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twonn_calibration as TC  # noqa: E402


class Generator(unittest.TestCase):
    def test_shape(self):
        x = TC.codes(300, [TC.SD] * 5, 32, "uniform", 1.5, 0.025, np.random.default_rng(0))
        self.assertEqual(x.shape, (2, 300, 32))

    def test_noise_ratio_before_standardizing(self):
        for ratio in (0.025, 0.06):
            x = TC.codes(20000, [TC.SD] * 12, 32, "gaussian", 1.5, ratio, np.random.default_rng(1))
            m, e = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2
            got = np.trace(np.cov(e.T)) / np.trace(np.cov(m.T))
            self.assertLess(abs(got - ratio) / ratio, 0.05)

    def test_phase_sd_whatever_the_width(self):
        rng = np.random.default_rng(2)
        for d in (7, 24):
            for law in TC.LAWS:
                sds = [TC.SD] * d
                c = TC.latents(20000, sds, law, rng)
                w = rng.normal(0, TC.phase_scale(sds, 1.5), (d, 256))
                self.assertLess(abs((c @ w).std() - 1.5) / 1.5, 0.1)

    def test_latent_laws(self):
        rng = np.random.default_rng(3)
        for law in TC.LAWS:
            c = TC.latents(50000, [TC.SD] * 4, law, rng)
            self.assertLess(np.abs(c.std(0) - TC.SD).max(), 0.01)
        self.assertLessEqual(np.abs(TC.latents(1000, [TC.SD] * 4, "uniform", rng)).max(), 1.0)

    def test_soft_edge_shrinks(self):
        sds = TC.SD * 0.8 ** np.arange(TC.SOFT_LATENTS)
        c = TC.latents(20000, sds, "gaussian", np.random.default_rng(4))
        self.assertLess(c[:, -1].std() / c[:, 0].std(), 0.01)


class Measure(unittest.TestCase):
    def test_flat_reads_its_latents(self):  # small phases make the sine features nearly linear
        x = TC.codes(1412, [TC.SD] * 3, 16, "gaussian", 0.2, 1e-4, np.random.default_rng(5))
        self.assertLess(abs(TC.measure(x, 1016, subsets=False)["twonn"] - 3), 0.3)

    def test_fields(self):
        x = TC.codes(400, [TC.SD] * 4, 32, "uniform", 0.75, 0.025, np.random.default_rng(6))
        self.assertEqual(
            set(TC.measure(x, 288)), {"twonn", "levina_bickel", "noise_ratio", "half", "quarter", "eighth"}
        )
        self.assertEqual(set(TC.measure(x, 288, subsets=False)), {"twonn", "levina_bickel", "noise_ratio"})


def fake_main(value, drop=None):
    """A main report whose every draw reads value(d, condition)."""
    main = {}
    for c in TC.conditions():
        k = TC.key(c)
        if k != drop:
            main[k] = {str(d): [{"twonn": value(d, c)}] * 2 for d in TC.DIMS}
    return main


class Rules(unittest.TestCase):
    def test_sees_and_clean(self):
        main = fake_main(lambda d, c: float(d))
        self.assertEqual(TC.rule_r1(main)[0], "sees")
        self.assertEqual(TC.rule_r2(main)[0], "clean")
        self.assertEqual(TC.decision("sees", "clean"), "worth proposing wider ADNI codes")

    def test_saturates(self):
        main = fake_main(lambda d, c: float(min(d, 12)))
        r1, deltas = TC.rule_r1(main)
        self.assertEqual(r1, "saturates")
        self.assertEqual(set(deltas.values()), {0.0})
        self.assertEqual(TC.decision(r1, "clean"), "wider ADNI codes not worth it")

    def test_unresolved(self):  # half the conditions see (4), half rise by 2: neither rule
        main = fake_main(lambda d, c: float(d) if c["law"] == "uniform" else 12 + (d - 12) / 2)
        self.assertEqual(TC.rule_r1(main)[0], "unresolved")
        self.assertEqual(TC.decision("unresolved", "clean"), "unresolved: the numbers go to the user")

    def test_width_confounds(self):
        main = fake_main(lambda d, c: d + 2.0 * (c["units"] == 64))
        r2, deltas = TC.rule_r2(main)
        self.assertEqual(r2, "confounded")
        self.assertEqual(len(deltas), 2 * len(TC.width_pairs()))
        self.assertEqual(TC.decision("sees", r2), "wider ADNI codes not worth it")
        self.assertEqual(TC.rule_r2(fake_main(lambda d, c: d + 1.0 * (c["units"] == 64)))[0], "unresolved")

    def test_incomplete(self):
        drop = TC.key(TC.conditions()[0])
        self.assertEqual(TC.rule_r1(fake_main(lambda d, c: float(d), drop=drop))[0], "incomplete")
        self.assertEqual(TC.rule_r2(fake_main(lambda d, c: float(d), drop=drop))[0], "incomplete")

    def test_inverse(self):
        readings = [6.5, 9.0, 10.5, 12.0, 13.5, 16.0, 18.5]  # at D = 7, 10, 12, 14, 16, 20, 24
        self.assertAlmostEqual(TC.inverse(readings, 10.5), 12.0)
        self.assertAlmostEqual(TC.inverse(readings, 11.25), 13.0)
        self.assertAlmostEqual(TC.inverse(readings, 6.5), 7.0)
        self.assertIsNone(TC.inverse(readings, 6.0))
        self.assertIsNone(TC.inverse(readings, 19.0))

    def test_bank_like_keeps_both_widths(self):
        main = fake_main(lambda d, c: 7.2 if (d == 7 and c["law"] == "gaussian") else float(d) - 1.5)
        keep = TC.bank_like(main)
        self.assertEqual(len(keep), len(TC.conditions()) // 2)
        self.assertTrue(all(k.startswith("gaussian") for k in keep))
        self.assertEqual(TC.judged(main), (keep, "bank-like"))
        none = fake_main(lambda d, c: float(d) + 3)
        self.assertEqual(TC.judged(none)[1], "all (none bank-like)")

    def test_judged_on_bank_like_only(self):  # bank-like conditions see; the rest saturate
        def value(d, c):
            if c["law"] == "gaussian":
                return 7.2 if d == 7 else float(d)
            return float(min(d, 12)) + 3

        main = fake_main(value)
        keys, _ = TC.judged(main)
        self.assertEqual(TC.rule_r1(main, keys)[0], "sees")
        self.assertEqual(TC.rule_r2(main, keys)[0], "clean")
        self.assertEqual(TC.rule_r1(main)[0], "saturates")


class EndToEnd(unittest.TestCase):
    def test_run_and_read(self):
        small = dict(
            LAWS=("gaussian",),
            SIGMAS=(0.75,),
            RATIOS=(0.025,),
            WIDTHS=(32, 64),
            DIMS=(7, 10, 12, 16),
            SOFT={"soft .8": 0.8},
            SIZES=(706,),
            SIZE_DIMS=(10,),
            SIZE_DRAWS=2,
            N=400,
            N_FIT=288,
        )
        with mock.patch.multiple(TC, **small), tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "calibration.json"
            TC.run(out, draws=2)
            TC.run(out, draws=2)  # resumes without redoing anything
            text = TC.read(out, Path(tmp) / "summary.txt")
            self.assertIn("Decision:", text)
            self.assertTrue((Path(tmp) / "summary.txt").exists())


if __name__ == "__main__":
    unittest.main()
