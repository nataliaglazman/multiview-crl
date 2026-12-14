"""Stage 161: stand-in tests (no ADNI data, no synthetic bank).

    python -m unittest -q test_pair_share.py
"""

import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pair_share as P  # noqa: E402

PINNED = ("region_adni.py", "slots.py", "crop_gate.py", "factor_map.py", "region_map.py", "read_map.py",
          "adni_anchors.py", "shared_measures.py", "name_content.py", "more_labels.py", "added_value.py",
          "biomarker_graph.py", "adni_audit.py", "code_to_code.py", "own_parts.py", "adni_confounding.py", "nuisance.py",
          "measure_names.json", "crops_anat.npz", "crops.json")


def toy(n=500, seed=0, extra=3):
    """a (dominant) in every crop; b in A and B; c in C only; `extra` more crops hold a and their own factor. Each scan
    of each crop is a random non-linear mixture plus its own noise."""
    rng = np.random.default_rng(seed)
    a, b, c = rng.standard_normal((3, n))
    has = {"A": (2 * a, b), "B": (2 * a, b), "C": (2 * a, c)}
    for i in range(extra):
        has[f"D{i}"] = (2 * a, rng.standard_normal(n))
    feats = {}
    for crop, fs in has.items():
        x = np.column_stack(fs)
        w = rng.standard_normal((2, 12)) / np.sqrt(5)
        for v in ("T1", "FLAIR"):
            feats[f"{crop}_{v}"] = np.tanh(x @ w) + 0.2 * rng.standard_normal((n, 12))
    return feats, list(has)


class Pinned(unittest.TestCase):
    def test_copies_match_stage156(self):
        for f in PINNED:
            here = hashlib.sha256((HERE / f).read_bytes()).hexdigest()
            there = hashlib.sha256((HERE.parent / "stage156" / f).read_bytes()).hexdigest()
            self.assertEqual(here, there, f)


class Toy(unittest.TestCase):
    def test_sharing_pattern_after_the_global_removal(self):
        feats, crops = toy()
        rep = P.analyse(feats, crops, jobs=4)
        raw = rep["passes"]["raw"]["shared"]
        self.assertGreaterEqual(raw["A-B"]["counts"][0], 2)
        self.assertGreaterEqual(raw["A-C"]["counts"][0], 1)
        rem = rep["passes"]["global_removed"]["shared"]
        self.assertGreaterEqual(rem["A-B"]["counts"][0], 1)
        self.assertEqual(rem["A-C"]["counts"][0], 0)
        self.assertEqual(rem["B-C"]["counts"][0], 0)
        self.assertFalse(any(v["null"] for v in rem.values()))
        self.assertEqual(P.verdict_k161(rem, crops)[:9], "the crops")

    def test_the_pair_direction_holds_none_of_the_pair(self):
        feats, crops = toy(n=200, extra=1)
        fs = P.pair_removed(feats, crops, "A", "C")
        self.assertEqual(sorted(fs), ["A_FLAIR", "A_T1", "C_FLAIR", "C_T1"])
        feats2 = dict(feats, A_T1=feats["A_T1"] + 5.0 * np.random.default_rng(1).standard_normal(feats["A_T1"].shape))
        g1 = P.global_direction(feats, ["B", "D0"])
        g2 = P.global_direction(feats2, [c for c in crops if c not in ("A", "C")])
        self.assertTrue(np.allclose(g1, g2))

    def test_verdict(self):
        mk = lambda *c: {f"{i}-{j}": {"counts": [x, 0]} for (i, j), x in zip((("A", "B"), ("A", "C"), ("B", "C")), c)}
        self.assertEqual(P.verdict_k161(mk(0, 0, 0), None), "they do not")
        self.assertEqual(P.verdict_k161(mk(2, 2, 2), None), "unresolved (sharing that looks global)")
        self.assertEqual(P.verdict_k161(mk(2, 0, 1), None), "the crops hold subset-shared structure, found without labels")


if __name__ == "__main__":
    unittest.main()
