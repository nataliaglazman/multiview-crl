"""Tests for stage 262's check B (bank262.py). Torch-free; stand-in data only (no ADNI data).

    cd out/burden_feasibility_20261102/causal/stage262 && \
        PYTHONPATH=.:../stage244:. ~/miniconda3/envs/monai_env/bin/python -m unittest test_bank262.py
"""

import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import bank262 as B
import score262 as X
import test_score262 as TS

S244 = X.S244
PAIRS = {"train–train": (("train", 20), ("train", 21)), "train–held-out": (("train", 10), ("val", 3)),
         "held-out–held-out": (("val", 6), ("test", 4))}


def layout(root):
    """test_score262's stand-in, the bank's IDs and images, three planted near-twin pairs (codes and images) in
    every code, and a stage 244 score of the stand-in's own c512 codes."""
    TS.stand_in(root, np.random.default_rng(9))
    rng = np.random.default_rng(5)
    n = TS.N_TR + TS.N_VA + TS.N_TE
    ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(n)])
    splits = {"train": slice(0, TS.N_TR), "val": slice(TS.N_TR, TS.N_TR + TS.N_VA),
              "test": slice(TS.N_TR + TS.N_VA, n)}
    (root / B.D.BANK).mkdir(parents=True, exist_ok=True)
    for s, sl in splits.items():
        np.save(root / B.D.BANK / f"{s}_ids.npy", ids[sl])
        for k in ("t1", "flair"):
            a = rng.normal(size=(sl.stop - sl.start, 4, 4, 4)).astype(np.float32)
            np.save(root / B.D.BANK / f"{s}_{k}.npy", a)
    for (sa, ia), (sb, ib) in PAIRS.values():
        for k in ("t1", "flair"):
            a, b = np.load(root / B.D.BANK / f"{sa}_{k}.npy"), np.load(root / B.D.BANK / f"{sb}_{k}.npy")
            b[ib] = a[ia]
            np.save(root / B.D.BANK / f"{sb}_{k}.npy", b)
    keep = X.AP.same_visit_subjects(root / X.MANIFEST, root / X.ANCHORS)
    score = {"codes": {}}
    for net, s, rel in B.codes():
        p = root / rel
        with np.load(p) as z:
            arrays = {k: z[k].copy() for k in z.files}
        for (sa, ia), (sb, ib) in PAIRS.values():
            arrays[f"code_{sb}"][:, ib] = arrays[f"code_{sa}"][:, ia]
        np.savez(p, **arrays)
        if net.startswith("c"):
            _, _, m, _, _ = S244.load(p, keep)
            score["codes"][B.STAGE244.format(u=net[1:], s=s)] = {"held": {"t_m": S244.twonn_rows(
                S244.distance_matrix(m[TS.N_TR - TS.N_TR // 10:]), np.arange(len(m) - (TS.N_TR - TS.N_TR // 10)))}}
    (root / "stage244").mkdir(exist_ok=True)
    (root / "stage244" / "score.json").write_text(json.dumps(score))


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patch = mock.patch.multiple(B, C_WIDTHS=(512,), CITED=(512,))
        cls.patch.start()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        layout(cls.root)
        cls.out = cls.root / "bank.json"
        B.check(cls.out, cls.root)
        cls.text = cls.out.read_text()
        cls.res = json.loads(cls.text)

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()
        cls.tmp.cleanup()

    def test_gate_and_pairs(self):
        self.assertTrue(all(g["passes"] for g in self.res["gate"].values()))
        for net in ("c512", "E512"):
            self.assertEqual(self.res["shared"][net], {k: 1 for k in sorted(PAIRS)})
        self.assertEqual(self.res["shared_c512_and_E512"], 3)
        self.assertEqual(self.res["images"]["pairs_t1_at_least_.999"], 3)
        for s in X.SEEDS:
            h = self.res["codes"][f"c512_s{s}"]["held_out"]
            self.assertEqual(h["n"], (TS.N_VA + TS.N_TE) - (TS.N_VA + TS.N_TE) // 10)
            self.assertGreaterEqual(h["removed"], 1)

    def test_reading_and_privacy(self):
        v = B.read(self.out, self.root / "bank.txt")
        self.assertTrue(v["gate"])
        self.assertEqual(v["leak"], "training and held-out people share near-twins (1 pairs)")
        self.assertIn(v["width"], ("the pairs moved stage 244's width", "not moved", "mixed"))
        self.assertIsNone(re.search(r"[0-9]{3}_S_[0-9]{3,5}", self.text))
        with self.assertRaises(SystemExit):
            B.check(self.out, self.root)
        bad = json.loads(self.text)
        bad["gate"]["c512_s1"]["passes"] = False
        self.assertEqual(B.reading(bad)["width"], "not read (the gate fails)")


if __name__ == "__main__":
    unittest.main()
