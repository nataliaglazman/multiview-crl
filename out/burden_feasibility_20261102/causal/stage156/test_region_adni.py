"""Stage 156: stand-in tests (no ADNI data, no synthetic bank). Run before parity:

    python -m unittest -q test_region_adni.py
"""

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import region_adni as RA  # noqa: E402
import slots as SL  # noqa: E402

PINNED = {"crop_gate": "stage137", "factor_map": "stage145", "region_map": "stage145", "read_map": "stage149",
          "adni_anchors": "stage154", "shared_measures": "stage154", "name_content": "stage154",
          "more_labels": "stage154", "added_value": "stage154", "biomarker_graph": "stage154", "adni_audit": "stage154",
          "code_to_code": "stage154"}


def toy(n=400, seed=0):
    """Two crops (A sees x1, x2; B sees x1, x3), groups of two columns each (a signal and a noisy copy)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, 3))
    z = np.column_stack([x[:, 0], x[:, 0] + 0.3 * rng.standard_normal(n), x[:, 1], x[:, 1] + 0.3 * rng.standard_normal(n),
                         x[:, 2], x[:, 2] + 0.3 * rng.standard_normal(n)])
    groups = {"g1": [0, 1], "g2": [2, 3], "g3": [4, 5]}
    w = rng.standard_normal((6, 64)) / 3
    feats = {}
    for v in RA.VIEWS:
        for crop, cols in (("A", [0, 1]), ("B", [0, 2])):
            h = np.column_stack([np.tanh(x[:, cols]), x[:, cols] ** 2 - 1, x[:, cols] * 0.5])
            feats[f"{crop}_{v}"] = h @ w + 0.2 * rng.standard_normal((n, 64))
    return x, z, groups, feats


class Pinned(unittest.TestCase):
    def test_copies_match_their_sources(self):
        for m, stage in PINNED.items():
            here = hashlib.sha256((HERE / f"{m}.py").read_bytes()).hexdigest()
            there = hashlib.sha256((HERE.parent / stage / f"{m}.py").read_bytes()).hexdigest()
            self.assertEqual(here, there, m)


class Core(unittest.TestCase):
    def test_pieces_from_groups(self):
        sig = {"g1": ["A", "B"], "g2": ["A"], "g3": ["B"], "g4": []}
        pieces = RA.pieces_from(sig, ["g1", "g2", "g3", "g4"])
        self.assertEqual([p["factors"] for p in pieces], [["g1"], ["g2"], ["g3"]])
        self.assertEqual(RA.F.above(pieces), [[], ["g1"], ["g1"]])

    def test_step_a_on_toy(self):
        x, z, groups, feats = toy()
        step, unique = RA.step_a(feats, ["A", "B"], z, groups, {"A": 1, "B": 1}, jobs=1)
        self.assertEqual(step["signatures"]["g2"], ["A"])
        self.assertEqual(step["signatures"]["g3"], ["B"])
        self.assertIn("A", step["signatures"]["g1"])
        targets = RA.lattice_targets(z, groups, step["pieces"])
        self.assertEqual(len(targets), len(step["pieces"]))
        self.assertTrue(all(t.shape[1] == 2 for t in targets))

    def test_singleton_weights_are_exact(self):
        self.assertEqual(RA.weighted([0.3], [2.0]), 0.3)

    def test_gate_need(self):
        self.assertEqual([RA.gate_need(n) for n in (3, 4, 5, 7)], [3, 3, 4, 6])

    def test_partial_r2_matches_least_squares(self):
        rng = np.random.default_rng(1)
        base = rng.standard_normal((300, 4))
        x = rng.standard_normal((300, 2))
        y = base @ [1, 0, 2, 0] + x @ [0.5, -0.5] + rng.standard_normal(300)

        def sse(d):
            d = np.column_stack([np.ones(300), d])
            r = y - d @ np.linalg.lstsq(d, y, rcond=None)[0]
            return r @ r
        direct = 1 - sse(np.column_stack([base, x])) / sse(base)
        self.assertAlmostEqual(RA.partial_r2(y, base, x), direct, places=10)

    def test_bh(self):
        q = RA.benjamini_hochberg([0.01, 0.04, 0.03, 0.5])
        self.assertTrue(np.allclose(q, [0.04, 0.04 * 4 / 3 * 1, 0.04, 0.5], atol=0.02))

    def test_parity_verdict(self):
        good = ["step A regions: matches", "lattice targets: matches (largest difference 2.7e-11)"]
        self.assertTrue(RA.parity_passed(good))
        self.assertFalse(RA.parity_passed(good + ["stage 149 ceiling CEILING_A: 46 mismatches, first [x]"]))
        self.assertFalse(RA.parity_passed(good + ["lattice targets: differs (largest difference 1e-3)"]))

    def test_adni_part_d_verdicts(self):
        self.assertEqual(RA.verdict_d1_adni([0.08, 0.06, 0.1])[1], "the cross-region losses improve the shared blocks")
        self.assertEqual(RA.verdict_d1_adni([0.08, -0.01, 0.1])[1], "unresolved")
        self.assertEqual(RA.verdict_d1_adni([0.0, 0.01, 0.2])[1], "they do not")
        self.assertEqual(RA.verdict_d2_adni({"a": [0.2, 0.11, 0.0]}), "the local slots add information beyond the shared ones")
        self.assertEqual(RA.verdict_d2_adni({"a": [0.2] * 3, "b": [0.01, 0.02, 0.2]}), "they do not")
        self.assertEqual(RA.verdict_d2_adni({"a": [0.2] * 3, "b": [0.07, 0.08, 0.2]}), "unresolved")
        self.assertEqual(RA.verdict_d3([0.0, 0.01, 0.12], 2), "does not hold its own part")
        self.assertEqual(RA.verdict_d3([0.15, 0.11, 0.0], 2), "holds its own part")

    def test_subject_id_pattern(self):
        self.assertTrue(RA.SUBJECT_ID.search("x 123_S_4567 y"))
        self.assertFalse(RA.SUBJECT_ID.search("C20_s42 ST128SV"))


class Measures(unittest.TestCase):
    def test_columns_and_lobes(self):
        names = json.loads((HERE / "measure_names.json").read_text())
        lobes = RA.lobe_codes(names)
        self.assertEqual(sum(len(v) for v in lobes.values()), 2 * sum(len(r) for r in RA.LOBES.values()))
        groups = RA.column_groups()
        self.assertEqual(sum(len(c) for c in groups.values()), 37)
        values = {c: 2.5 for c in names}
        row = RA.measure_row(1500000.0, values, lobes)
        self.assertEqual(len(row), 37)
        self.assertTrue(np.isfinite(row).all())
        self.assertAlmostEqual(row[0], np.log(1500000.0))
        self.assertAlmostEqual(row[groups["ASYM"][0]], 0.0)
        values["ST128SV"] = np.nan
        self.assertTrue(np.isnan(RA.measure_row(1500000.0, values, lobes)[groups["WMH"][0]]))

    def test_families(self):
        self.assertEqual(RA.family_of("C20_s42"), "C20")
        self.assertEqual(RA.family_of("AE96_UNTRAINED"), "AE96_UNTRAINED")
        self.assertEqual(RA.family_of("image"), "IMAGE")
        self.assertEqual(RA.seed_of("FLOOR_s2"), 2)


class Slots(unittest.TestCase):
    def setUp(self):
        self.pieces = [{"signature": ["V", "L", "T", "C"], "factors": ["brain"]},
                       {"signature": ["V", "L"], "factors": ["ventricle"]},
                       {"signature": ["T", "C"], "factors": ["thickness", "lr", "sulcal"]},
                       {"signature": ["L"], "factors": ["burden"]}, {"signature": ["T"], "factors": ["temporal"]}]
        self.crops = ["V", "L", "T", "C"]

    def test_layout_and_pairs(self):
        lay, width = SL.layout(self.pieces, self.crops, [1, 1, 3, 1, 1])
        self.assertEqual(width, {"V": 2, "L": 3, "T": 5, "C": 4})
        self.assertEqual(len(SL.pairs(self.crops, "SAME")), 4)
        self.assertEqual(len(SL.pairs(self.crops, "ALL")), 10)
        ir, is_ = SL.shared_index(lay, "T", "C")
        self.assertEqual(list(ir), [0, 1, 2, 3])
        self.assertEqual(list(is_), [0, 1, 2, 3])
        ir, is_ = SL.shared_index(lay, "V", "T")
        self.assertEqual(list(ir), [0])

    def test_training_runs_and_scores(self):
        x, z, groups, feats = toy(n=300)
        pieces = [{"signature": ["A", "B"], "factors": ["g1"]}, {"signature": ["A"], "factors": ["g2"]},
                  {"signature": ["B"], "factors": ["g3"]}]
        above = RA.F.above(pieces)
        targets = RA.lattice_targets(z, groups, pieces)
        for arm in SL.ARMS:
            trained, init, lay, info = SL.train(feats, pieces, ["A", "B"], [1, 1, 1], RA.VIEWS, arm, 0, steps=200,
                                                batch=128, return_untrained=True)
            self.assertEqual(info["terms"], 2 if arm == "SAME" else 4)
            emb = trained(feats)
            rows = SL.score(emb, lay, pieces, above, targets, z, RA.cols_of(groups), RA.VIEWS, RA.G.kernel_r2)
            self.assertIn("gain", rows[1])
            self.assertNotIn("gain", rows[0])

    def test_verdicts(self):
        self.assertEqual(SL.verdict_d1([0.1, 0.06, 0.08, 0.02, 0.07])[1],
                         "the cross-region losses improve the shared blocks")
        self.assertEqual(SL.verdict_d1([0.0, 0.01, -0.02, 0.03, 0.0])[1], "they do not")
        self.assertEqual(SL.verdict_d2({"a": [0.2] * 5, "b": [0.11] * 4 + [0.0]}),
                         "the local slots add information beyond the shared ones")
        self.assertEqual(SL.verdict_d2({"a": [0.2] * 5, "b": [0.01] * 3 + [0.2] * 2}), "they do not")


if __name__ == "__main__":
    unittest.main()
