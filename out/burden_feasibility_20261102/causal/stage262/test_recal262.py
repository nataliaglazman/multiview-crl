"""Tests for stage 262's check R (recal262.py): it reproduces stage 244's stored worlds, W_0 values and post-hoc table.

    cd out/burden_feasibility_20261102/causal/stage262 && \
        PYTHONPATH=.:. ~/miniconda3/envs/monai_env/bin/python -m unittest test_recal262.py
"""

import json
import re
import unittest

import recal262 as R


class Reproduces244(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.held0 = json.loads(R.READ244.read_text())["calibrations"]["held0"]
        cls.old = R.old_worlds()

    def test_worlds_loop_gives_stage_244s_t_m(self):
        for kind in R.TYPES:
            mine = R.worlds(kind, (10,), n_worlds=2)
            for w in mine:
                stored = next(o for o in self.old if (o["type"], o["d"], o["world"]) == (kind, 10, w["world"]))
                for u in R.READABLE:  # equal up to summation order (the stored worlds ran on one thread)
                    for a, b in zip(w["t_m"][str(u)], stored["t_m"][str(u)]):
                        self.assertLess(abs(a - b), 1e-9 * abs(b), (kind, w["world"], u))

    def test_inverse_gives_stage_244s_w0(self):
        rd = json.loads(R.READ244.read_text())
        score = json.loads(R.SCORE244.read_text())["codes"]
        for u in R.READABLE:
            for s in R.SEEDS:
                t = score[f"2mm_c{u}_s{s}"]["held"]["t_m"]
                self.assertEqual(R.invert(self.held0[str(u)], t), rd["noise_free"][str(u)]["w0"][s])

    def test_table_gives_the_posthoc_table(self):
        tab = R.table(self.old, self.held0)
        text = (R.CAUSAL / "stage244" / "run" / "posthoc_w0_bias.txt").read_text()
        for (kind, d), v in tab.items():
            row = re.search(rf"^{kind}\s+{d} \|(.*)$", text, re.M).group(1).split("|")
            self.assertAlmostEqual(v["cited"], float(row[4]), places=2)
            self.assertEqual(v["out"], int(row[6]))

    def test_out_of_range_side(self):
        cal = self.held0["128"]
        self.assertEqual(R.invert(cal, 1e6), "above 40")
        self.assertEqual(R.invert(cal, 0.1), "below 7")

    def test_reading_d(self):
        tab = {("F", 10): {"cited": 15.0}, ("F", 16): {"cited": 22.0}, ("F", 20): {"cited": 26.0}}
        self.assertAlmostEqual(R.reading_d(tab, "F", 24.0), 18.0)
        self.assertEqual(R.reading_d(tab, "F", 12.0), "below 10")
        self.assertEqual(R.reading_d(tab, "F", 30.0), "above 20")


if __name__ == "__main__":
    unittest.main()
