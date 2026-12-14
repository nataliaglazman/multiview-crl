"""Stage 160: stand-in tests (no ADNI data, no synthetic bank).

    python -m unittest -q test_learned.py
"""

import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import learned as L  # noqa: E402

PINNED = ("region_adni.py", "slots.py", "crop_gate.py", "factor_map.py", "region_map.py", "read_map.py",
          "adni_anchors.py", "shared_measures.py", "name_content.py", "more_labels.py", "added_value.py",
          "biomarker_graph.py", "adni_audit.py", "code_to_code.py", "own_parts.py", "adni_confounding.py", "nuisance.py",
          "measure_names.json", "crops_anat.npz", "crops.json")


def toy(n=600, seed=0):
    """Factor a in crops A, B and C; b in A and B; c in C only. Each crop-view is a fixed random non-linear mixture of
    its factors plus a little view-specific noise."""
    rng = np.random.default_rng(seed)
    a, b, c = rng.standard_normal((3, n))
    has = {"A": (a, b), "B": (a, b), "C": (a, c)}
    feats = {}
    for crop, fs in has.items():
        x = np.column_stack(fs)
        w = rng.standard_normal((2, 16))
        for v in ("T1", "FLAIR"):
            feats[f"{crop}_{v}"] = np.tanh(x @ w) + 0.1 * rng.standard_normal((n, 16))
    return feats, {"a": a, "b": b, "c": c}


class Pinned(unittest.TestCase):
    def test_copies_match_stage156(self):
        for f in PINNED:
            here = hashlib.sha256((HERE / f).read_bytes()).hexdigest()
            there = hashlib.sha256((HERE.parent / "stage156" / f).read_bytes()).hexdigest()
            self.assertEqual(here, there, f)


class Pieces(unittest.TestCase):
    def test_blocks_group_units_by_signature(self):
        prob = np.array([[0.9, 0.9, 0.1, 0.2], [0.9, 0.2, 0.1, 0.8], [0.9, 0.95, 0.3, 0.1]])
        self.assertEqual(L.blocks(prob, ["A", "B", "C"]), {("A", "B", "C"): [0], ("A", "C"): [1], ("B",): [3]})

    def test_found_needs_signature_half_the_fixed_layout_and_the_floor_margin(self):
        row = {"present": True, "recovery": 0.40, "floor": 0.30}
        self.assertTrue(L.is_found(row, "brain"))  # .40 >= .385 and .10 above the floor
        self.assertFalse(L.is_found(dict(row, recovery=0.38), "brain"))
        self.assertFalse(L.is_found(dict(row, floor=0.37), "brain"))
        self.assertFalse(L.is_found({"present": False}, "brain"))

    def test_verdict(self):
        self.assertEqual(L.verdict_s160({"a": 5, "b": 4, "c": 4}), "learned sharing recovers the subset-shared pieces")
        self.assertEqual(L.verdict_s160({"a": 5, "b": 3, "c": 1}), "it does not")
        self.assertEqual(L.verdict_s160({"a": 5, "b": 4, "c": 2}), "unresolved")


class Toy(unittest.TestCase):
    def test_learns_the_sharing_on_a_toy(self):
        feats, z = toy()
        embed, prob, trace = L.train(feats, ["A", "B", "C"], ("T1", "FLAIR"), 6, 0, steps=1500)
        self.assertLess(trace[-1][1], trace[0][1])
        found = L.blocks(prob, ["A", "B", "C"])
        self.assertIn(("A", "B", "C"), found)
        emb = embed(feats)
        units = found[("A", "B", "C")]
        r2 = L.G.kernel_r2(emb["A_T1"][:, units], z["a"])
        self.assertGreater(r2, 0.5)
        self.assertTrue(any(set(sig) == {"A", "B"} for sig in found), found)


if __name__ == "__main__":
    unittest.main()
