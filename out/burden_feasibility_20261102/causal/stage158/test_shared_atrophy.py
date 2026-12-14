"""Stage 158: stand-in tests (no ADNI data, no synthetic bank).

    python -m unittest -q test_shared_atrophy.py
"""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import shared_atrophy as SA  # noqa: E402

PINNED = ("region_adni.py", "slots.py", "crop_gate.py", "factor_map.py", "region_map.py", "read_map.py",
          "adni_anchors.py", "shared_measures.py", "name_content.py", "more_labels.py", "added_value.py",
          "biomarker_graph.py", "adni_audit.py", "code_to_code.py", "own_parts.py", "adni_confounding.py", "nuisance.py",
          "measure_names.json", "crops_anat.npz", "crops.json")


def toy(n=400, seed=0):
    """A shared atrophy factor a in every group, plus each group's own signal; group g1 has 6 columns, g2 and g3 one."""
    rng = np.random.default_rng(seed)
    a, o1, o2, o3 = rng.standard_normal((4, n))
    cols = [a + 0.6 * o1 + 0.2 * rng.standard_normal(n) for _ in range(6)]
    cols += [a + 0.6 * o2 + 0.2 * rng.standard_normal(n), a + 0.6 * o3 + 0.2 * rng.standard_normal(n)]
    groups = {"g1": list(range(6)), "g2": [6], "g3": [7]}
    return np.column_stack(cols), groups, a, (o1, o2, o3)


class Pinned(unittest.TestCase):
    def test_copies_match_stage156(self):
        for f in PINNED:
            here = hashlib.sha256((HERE / f).read_bytes()).hexdigest()
            there = hashlib.sha256((HERE.parent / "stage156" / f).read_bytes()).hexdigest()
            self.assertEqual(here, there, f)


class Scores(unittest.TestCase):
    def test_balancing_keeps_a_big_group_from_owning_the_first_score(self):
        rng = np.random.default_rng(1)
        n = 500
        big, small = rng.standard_normal((2, n))
        z = np.column_stack([big + 0.1 * rng.standard_normal(n) for _ in range(12)] + [small])
        s, share = SA.shared_scores(z, {"big": list(range(12)), "small": [12]}, 2)
        self.assertAlmostEqual(float(np.sum(share)), 1.0, places=10)
        # balanced: the big group counts as one column's worth, so the two groups' directions carry similar variance
        self.assertLess(share[0], 0.6)
        unbalanced = np.linalg.svd((z - z.mean(0)) / z.std(0), compute_uv=False) ** 2
        self.assertGreater(unbalanced[0] / unbalanced.sum(), 0.85)

    def test_first_score_is_the_shared_factor(self):
        z, groups, a, _ = toy()
        s, _ = SA.shared_scores(z, groups, 1)
        self.assertGreater(abs(np.corrcoef(s[:, 0], a)[0, 1]), 0.9)

    def test_own_parts_remove_the_shared_factor_and_keep_the_own_signal(self):
        z, groups, a, own = toy()
        u = SA.own_parts(z, groups, 1)
        self.assertEqual(u.shape, z.shape)
        for j, o in ((6, own[1]), (7, own[2])):
            self.assertLess(abs(np.corrcoef(u[:, j], a)[0, 1]), 0.35)
            self.assertGreater(abs(np.corrcoef(u[:, j], o)[0, 1]), 0.6)


class Rules(unittest.TestCase):
    def test_rules_on_stand_ins(self):
        step = {"groups": {"g1": [0], "g2": [1]}, "crops": ["A", "B"],
                "regions": {c: {v: {"unique": {"g1": 0.2, "g2": 0.05}, "raw": {"g1": 0.3, "g2": 0.2}}
                                for v in ("T1", "FLAIR")} for c in ("A", "B")},
                "signatures": {"g1": ["A", "B"], "g2": []}, "pieces": [{"factors": ["g1"], "signature": ["A", "B"]}],
                "above": [[]], "unseen": ["g2"]}
        self.assertEqual(SA.best_crops(step)["g1"][1], 0.2)
        rep = {"share": [0.4, 0.1, 0.05], "sets": {"ANAT": {"step_a": step, "ladder": {
            "2": {"pieces": [["g1"]], "best": {}}, "stage156": {"pieces": [], "best": {}}}}}}
        control = {"share": [0.3], "ladder": {"1": step}, "stage145_pieces": [["g1"]], "passes": False}
        with tempfile.TemporaryDirectory() as t:
            a, c, s = Path(t) / "a.json", Path(t) / "c.json", Path(t) / "s.txt"
            a.write_text(json.dumps(rep))
            c.write_text(json.dumps(control))
            SA.rules(a, c, s)
            text = s.read_text()
        self.assertIn("control: fails: A158 on ADNI is described only", text)
        self.assertIn("A158 (described) (ANAT): 1 pieces: they do not", text)
        self.assertIn("stage 156  0 pieces", text)


if __name__ == "__main__":
    unittest.main()
