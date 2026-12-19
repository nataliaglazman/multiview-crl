import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import score268 as S


class JoinTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(268)
        self.reps = {}
        for step in S.STEPS:
            for seed in S.P.SEEDS:
                self.reps[f"{step}_s{seed}"] = ("code", 4, None, rng.normal(size=(2, 90, 4)),
                                               rng.normal(size=(2, 50, 4)))

    def test_columns_and_splits(self):
        groups, contrasts = S.combine(self.reps, width=4)
        for step in S.STEPS:
            self.assertEqual(contrasts[step + "_joined"], (step + "_joined", step + "_single"))
            tr, he = self.reps[step + "_joined"][3:]
            self.assertEqual(tr.shape, (2, 90, 12))
            self.assertEqual(he.shape, (2, 50, 12))
            for i, label in enumerate(groups[step + "_single"]):
                a, b = self.reps[label][3:]
                for raw, scaled in ((a, tr), (b, he)):
                    np.testing.assert_allclose(scaled[:, :, i*4:i*4+4], (raw-a.mean(1, keepdims=True)) /
                                               (a.std(1, keepdims=True)+1e-12))
        self.assertEqual(contrasts["earlier"], ("10k_joined", "20k_joined"))

    def test_no_heldout_fit(self):
        S.combine(self.reps, width=4)
        before = self.reps["10k_reduced"][3].copy()
        self.reps["10k_s2"][4][:] += 1000
        S.combine(self.reps, width=4)
        np.testing.assert_allclose(self.reps["10k_reduced"][3], before)

    def test_paired_readout_and_report(self):
        groups, contrasts = S.combine(self.reps, width=4)
        self.reps["image"] = self.reps["10k_joined"]
        rng = np.random.default_rng(14)
        weights = rng.normal(size=(12, 9))
        x = [self.reps["image"][i][0] @ weights for i in (3, 4)]
        an = S.C.anatomy(self.reps, np.arange(90), np.arange(50), *x, groups, contrasts,
                         sets=("heldout",), log=lambda _: None)
        for table in S.COUNTS:
            scores = an[table]["M"]
            diff = an[table]["delta"]["10k_joined"]["heldout"]
            self.assertAlmostEqual(diff["point"], scores["10k_joined"]["heldout"]["point"] -
                                   scores["10k_single"]["heldout"]["point"])
            self.assertGreater(diff["point"], 0.1)
        with self.assertRaises(ValueError):
            S.check(an)
        an["subjects"] = {"train": 710, "heldout": 272}
        for table, n in S.COUNTS.items():
            an[table]["readable"] = n
            for step in S.STEPS:
                an[table]["M"][step+"_single"]["heldout"]["point"] = S.BASE[table][step]
        self.assertIn("All checks passed", S.report(json.loads(json.dumps(an, allow_nan=False))))
        an["own"]["M"]["10k_single"]["heldout"]["point"] += 0.001
        with self.assertRaisesRegex(ValueError, "baseline"):
            S.report(an)

    def test_reading(self):
        for p, lo, hi, expected in ((.01,.001,.02,"gain"), (-.01,-.02,-.001,"loss"),
                                    (.002,-.003,.008,"small change"), (.02,-.001,.03,"unresolved")):
            self.assertEqual(S.verdict(dict(point=p, lo=lo, hi=hi)), expected)

    def test_bad_rows_rejected(self):
        with tempfile.TemporaryDirectory() as d, patch.object(S, "SIZES", {"train": 2}):
            root = Path(d)
            bank = root / "bank_n4_96"
            bank.mkdir()
            np.save(bank / "train_ids.npy", ["a", "b"])
            path = root / S.P.RUNS["E512_10k"].format(42)
            path.parent.mkdir(parents=True)
            np.savez(path, meta=json.dumps(dict(run=path.stem, step=10000)),
                     code_train=np.zeros((2, 2, 512)), ids_train=["b", "a"])
            with self.assertRaisesRegex(ValueError, "row mismatch"):
                S.inputs(root)
