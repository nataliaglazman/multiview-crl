"""adni_purepy.py (standard library only, for the cluster's login node) against the numpy versions, on synthetic data
in ADNI's layout (fake IDs). Run on the PC:

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        python -m unittest discover -s out/burden_feasibility_20261102/causal/stage107 -p 'test_adni_purepy.py'
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "stage106"))
import adni_audit as AU  # noqa: E402
import adni_purepy as PP  # noqa: E402
import width_estimators as WE  # noqa: E402


class Agreement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        n = {"train": 150, "val": 40, "test": 50}
        cls.ids = {s: [f"{100 + i % 7:03d}_S_{4000 + i + 1000 * k}" for i in range(c)]
                   for k, (s, c) in enumerate(n.items())}
        z = {s: rng.standard_normal((c, 3)) for s, c in n.items()}
        mix = rng.standard_normal((3, 10))
        cls.codes = {s: np.stack([np.sin(z[s] @ mix) + 0.05 * rng.standard_normal((c, 10)) for _ in range(2)])
                     .astype(np.float32) for s, c in n.items()}
        cls.path = root / "export.npz"
        np.savez_compressed(cls.path, **{f"code_{s}": cls.codes[s] for s in n},
                            **{f"ids_{s}": np.asarray(cls.ids[s]).astype(str) for s in n}, meta=np.asarray("{}"))
        # manifest and table: every subject kept; a few in the table with other scans, a few far apart, one missing
        everyone = [sid for s in n for sid in cls.ids[s]]
        cls.manifest, cls.anchors = root / "manifest.csv", root / "anchors.csv"
        with open(cls.manifest, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["subject", "group", "excluded", "t1_file", "flair_file"])
            for sid in everyone:
                w.writerow([sid, "CN", "0", f"{sid}_MPRAGE_5_RAS_brain_stripped.nii.gz",
                            f"{sid}_Sagittal_3D_FLAIR_7_RAS_brain_stripped.nii.gz"])
        with open(cls.anchors, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["subject", "t1_file", "flair_file", "pair_gap_days", "field_strength", "phase"])
            for i, sid in enumerate(everyone):
                if i == 0:
                    continue
                t1 = f"{sid}_MPRAGE_5_RAS.nii.gz" if i % 11 else f"{sid}_MPRAGE_9_RAS.nii.gz"
                w.writerow([sid, t1, f"{sid}_Sagittal_3D_FLAIR_7_RAS.nii.gz", 400 if i % 13 == 0 else 0, "3T",
                            "ADNI3"])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_reader(self):
        d = PP.read_npz(self.path, ["code_train", "ids_val"])
        values, shape = d["code_train"]
        self.assertEqual(shape, self.codes["train"].shape)
        np.testing.assert_array_equal(np.asarray(values, dtype=np.float32).reshape(shape), self.codes["train"])
        self.assertEqual(d["ids_val"][0], self.ids["val"])

    def test_selection_matches_stage_106(self):
        info, _ = AU.subjects(self.manifest, self.anchors)
        expected = {s for s, r in info.items() if r["visit"] == "same"}
        self.assertEqual(PP.same_visit_subjects(self.manifest, self.anchors), expected)
        self.assertGreater(len(expected), 150)

    def test_estimates_match_numpy(self):
        keep = PP.same_visit_subjects(self.manifest, self.anchors)
        pure = PP.code(self.path, keep)
        fit = np.stack([self.codes["train"][v][[i for i, s in enumerate(self.ids["train"]) if s in keep]]
                        for v in range(2)]).astype(np.float64)
        read = np.concatenate([np.stack([self.codes[s][v][[i for i, x in enumerate(self.ids[s]) if x in keep]]
                                         for v in range(2)]) for s in ("val", "test")], axis=1).astype(np.float64)
        fit, read = WE.standardize(fit, read)
        both = np.concatenate([fit, read], axis=1)
        m, e = (both[0] + both[1]) / 2, (both[0] - both[1]) / 2
        self.assertAlmostEqual(pure["twonn"], WE.twonn(m), places=6)
        self.assertAlmostEqual(pure["levina_bickel"], WE.levina_bickel(m), places=6)
        self.assertAlmostEqual(pure["noise_ratio"], float(np.trace(np.cov(e.T)) / np.trace(np.cov(m.T))), places=6)
        self.assertEqual(pure["counts"]["fit"] + pure["counts"]["read"], len(m))
        self.assertTrue(all(f"twonn_{f}" in pure for f in PP.FRACTIONS))

    def test_r3(self):
        def rows(values):
            return {f"c{w}_s{i}": {"twonn": v} for w, vs in values.items() for i, v in enumerate(vs)}

        self.assertEqual(PP.r3(rows({16: [9, 10, 9.5], 20: [10, 10.5, 11], 24: [10, 11], 32: [10.5, 11, 11]}))["verdict"],
                         "stable")
        self.assertEqual(PP.r3(rows({16: [9, 9, 9], 20: [10, 11, 11], 24: [12, 12], 32: [13, 14, 13]}))["verdict"],
                         "climbs")
        self.assertEqual(PP.r3(rows({16: [9, 9, 9], 20: [10, 10, 10], 24: [11, 11], 32: [12, 12, 12]}))["verdict"],
                         "unresolved")


if __name__ == "__main__":
    unittest.main()
