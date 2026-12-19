"""Tests for stage 262's check D (dupcheck262.py). Torch-free; stand-in data only (no ADNI data).

    cd out/burden_feasibility_20261102/causal/stage262 && \
        PYTHONPATH=.:../stage244:. ~/miniconda3/envs/monai_env/bin/python -m unittest test_dupcheck262.py
"""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import dupcheck262 as D
import score262 as X
import test_score262 as TS

S244 = X.S244


class Pieces(unittest.TestCase):
    def test_neighbours_give_twonn(self):
        m = np.random.default_rng(1).normal(size=(300, 7))
        nn, r1, r2 = D.neighbours(m)
        dist = S244.distance_matrix(m)
        self.assertAlmostEqual((len(m) - 1) / np.log(r2 / r1).sum(), S244.twonn_rows(dist, np.arange(300)), places=10)
        d = dist + np.diag(np.full(300, np.inf))
        np.testing.assert_array_equal(nn, d.argmin(1))

    def test_planted_copies_are_close_and_reduced_once(self):
        m = np.random.default_rng(2).normal(size=(200, 6))
        m[10] = m[11]  # a pair
        m[50] = m[51] = m[52]  # a triple
        labels = ["SABRE"] * 100 + ["EPAD"] * 100
        stats, nn, close = D.close_stats(m, labels)
        self.assertTrue(close[[10, 11]].all())
        self.assertFalse(close[[50, 51, 52]].any())  # both neighbours are copies: r2/r1 = 1, nothing added to TwoNN's sum
        self.assertGreaterEqual(stats["mutual"], 2)
        hashes = {"t1": [str(i) for i in range(200)], "flair": [str(i) for i in range(200)]}
        hashes["flair"][120] = hashes["flair"][121] = "same"  # a shared FLAIR hash
        with mock.patch.multiple(X, DRAWS=3, CURVE_N=(50, 100, 150), G_FROM=100):
            r = D.reduced(m, nn, close, hashes)
        self.assertGreaterEqual(r["removed"], 1 + 1)  # the pair and the shared FLAIR
        self.assertEqual(r["n"], 200 - r["removed"])

    def test_corr(self):
        a = np.random.default_rng(3).normal(size=(4, 4, 4))
        self.assertAlmostEqual(D.corr(a, a.copy()), 1.0, places=12)
        self.assertAlmostEqual(D.corr(a, -a), -1.0, places=12)


SABRE_PAIR = (40, 41)  # extra rows, both SABRE
CROSS = 60  # extra row 60 (SABRE) is a copy of the first kept validation subject


def plant(root):
    """Stand-in images for the pool, and two copies planted in images and codes alike."""
    rng = np.random.default_rng(4)
    n = TS.N_TR + TS.N_VA + TS.N_TE
    ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(n)])
    splits = {"val": slice(TS.N_TR, TS.N_TR + TS.N_VA), "test": slice(TS.N_TR + TS.N_VA, n)}
    (root / D.BANK).mkdir(parents=True, exist_ok=True)
    img = {}
    for s, sl in splits.items():
        np.save(root / D.BANK / f"{s}_ids.npy", ids[sl])
        for k in ("t1", "flair"):
            img[(s, k)] = rng.normal(size=(sl.stop - sl.start, 4, 4, 4)).astype(np.float32)
    n_extra = sum(k for _, k in TS.EXTRA)
    for k in ("t1", "flair"):
        img[("extra", k)] = rng.normal(size=(n_extra, 4, 4, 4)).astype(np.float32)
        img[("extra", k)][SABRE_PAIR[1]] = img[("extra", k)][SABRE_PAIR[0]]
        img[("extra", k)][CROSS] = img[("val", k)][0]
    for (s, k), a in img.items():
        np.save((root / X.EXTRA / "bank" / f"train_{k}.npy") if s == "extra" else (root / D.BANK / f"{s}_{k}.npy"), a)
    for s in X.SEEDS:
        p = root / X.CODES.format(s)
        with np.load(p) as z:
            arrays = {k: z[k].copy() for k in z.files}
        arrays["code_extra"][:, SABRE_PAIR[1]] = arrays["code_extra"][:, SABRE_PAIR[0]]
        arrays["code_extra"][:, CROSS] = arrays["code_val"][:, 0]
        np.savez(p, **arrays)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        TS.stand_in(root, np.random.default_rng(9))
        plant(root)
        cls.patch = mock.patch.multiple(X, **TS.SMALL)
        cls.patch.start()
        X.score(root / "stage262" / "score.json", root, jobs=1)
        cls.out = root / "dupcheck.json"
        D.check(cls.out, root)
        cls.root = root
        cls.text = cls.out.read_text()
        cls.res = json.loads(cls.text)

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()
        cls.tmp.cleanup()

    def test_copies_found(self):
        both = self.res["d1"]["both"]
        self.assertEqual((both["groups"], both["rows"]), (2, 4))
        self.assertEqual(both["by_cohorts"], {"ADNI+SABRE": 1, "SABRE": 1})
        for s in X.SEEDS:
            d2 = self.res["d2"][str(s)]
            self.assertGreaterEqual(d2["close"], 4)
            self.assertGreaterEqual(d2["per_cohort"]["SABRE"]["close"], 3)
            self.assertGreaterEqual(d2["mutual"], 4)
            self.assertGreaterEqual(self.res["d4"][str(s)]["removed"], 2)
        self.assertGreaterEqual(self.res["shared_pairs"], 2)
        self.assertGreaterEqual(self.res["d3"]["close_t1_at_least_.999"], 2)

    def test_reading_and_privacy(self):
        v = D.read(self.out, self.root / "dupcheck.txt")
        self.assertTrue(v["images"])
        self.assertIn(v["word"], ("near-duplicates explain the fall", "partly"))
        self.assertIsNone(re.search(r"[0-9]{3}_S_[0-9]{3,5}", self.text))
        with self.assertRaises(SystemExit):
            D.check(self.out, self.root)


if __name__ == "__main__":
    unittest.main()
