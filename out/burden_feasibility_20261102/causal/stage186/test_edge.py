"""Tests for stage 186's edge.py and edge_map.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \\
    python -m unittest out/burden_feasibility_20261102/causal/stage186/test_edge.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import edge as E  # noqa: E402
import edge_map as M  # noqa: E402


class Maps(unittest.TestCase):
    def test_box_distance_and_reach(self):
        d = M.box_distance()
        self.assertEqual(d.shape, (96, 96, 96))
        self.assertEqual(d[0, 50, 50], 0.5)
        self.assertEqual(d[47, 47, 47], 47.5)
        r, centre = M.reach()
        self.assertAlmostEqual(r[47, 47, 47], 3 + np.sqrt(3 * 0.25) * np.sin(np.deg2rad(3)), places=6)

    def test_parse_and_structures(self):
        names = {"ST1": "LeftCerebellumCortex", "ST2": "Brainstem", "ST3": "RightFrontalPole thick", "ST4": "TotalGM"}
        atlas = {38: "Left Cerebellum Exterior", 35: "Brain Stem", 141: "Right FRP frontal pole"}
        placed, unplaced = M.structures(names, atlas)
        self.assertEqual(placed, {"ST1": [38], "ST2": [35], "ST3": [141]})
        self.assertEqual(unplaced, ["ST4"])


class Pooling(unittest.TestCase):
    def test_interior_and_exposure(self):
        x = np.zeros((5, 8, 8, 8), np.float32)
        x[:, :4] = 1  # the first half of the box is brain in every subject
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "train_flair.npy"
            np.save(p, x)
            interior, cells = E.interior_voxels(p, cell=4, sample=5)
        self.assertTrue(interior[:4].all() and not interior[4:].any())
        labels = np.zeros((8, 8, 8), np.int16)
        labels[2:6] = 7  # half inside, half outside
        exp = E.pooling_exposure({"measures": {"A": {"ids": [7]}, "B": {"ids": [9]}}}, labels, interior)
        self.assertAlmostEqual(exp["A"], 0.5)
        self.assertIsNone(exp["B"])

    def test_groups_and_verdict(self):
        names = [f"m{i}" for i in range(30)]
        readable = np.ones(30, bool)
        values = {n: i / 30 for i, n in enumerate(names)}
        g = E.groups_of(names, readable, values, "pool")
        self.assertEqual((g["top"].sum(), g["bottom"].sum()), (10, 10))
        cell = lambda p, n=12: {"n": n, "point": p, "lo": p - 0.01, "hi": p + 0.01}  # noqa: E731
        self.assertEqual(E.verdict({"top": cell(0.08), "bottom": cell(0.01), "difference": cell(0.07)}, "top", "bottom"),
                         "explains it")
        self.assertEqual(E.verdict({"top": cell(0.08), "bottom": cell(0.04), "difference": cell(0.04)}, "top", "bottom"),
                         "contributes")
        self.assertEqual(E.verdict({"top": cell(0.05), "bottom": cell(0.05), "difference": cell(0.0)}, "top", "bottom"),
                         "not it")
        self.assertTrue(E.verdict({"top": cell(0.08, 6), "bottom": cell(0.01), "difference": cell(0.07)}, "top",
                                  "bottom").startswith("not read"))


if __name__ == "__main__":
    unittest.main()
