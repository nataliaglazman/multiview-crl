"""Tests of prep276.py (stage 276) on made-up arrays: the groups and kept list, the near-duplicate scan end to end with
planted copies and a planted bank twin, and gate O's block alignment against adni_bank's own block_mean and
centre_box on a made-up 1 mm volume.
  PYTHONPATH=.:../..:../../../.. python -m unittest -q test_prep276
"""

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import adni_bank as AB
import prep276 as P


def smooth(rng, shape, passes=3):
    x = rng.standard_normal(shape).astype(np.float32)
    for _ in range(passes):
        for ax in range(3):
            x = (x + np.roll(x, 1, ax) + np.roll(x, -1, ax)) / 3
    return x


class Groups(unittest.TestCase):
    def test_chains_and_bank_hits(self):
        # 0-3-5 one group (kept 0), 1-2 (kept 1), 4 alone (kept 4) but it has a bank twin, 6 alone
        keep, roots = P.kept_list(7, np.asarray([[3, 5], [0, 3], [1, 2]]), [4])
        self.assertEqual(keep.tolist(), [0, 1, 6])
        self.assertEqual(roots.tolist(), [0, 1, 1, 0, 4, 0, 6])

    def test_first_dropped_by_bank_drops_group(self):
        keep, _ = P.kept_list(4, np.asarray([[0, 1]]), [0])
        self.assertEqual(keep.tolist(), [2, 3])


class Dups(unittest.TestCase):
    def test_planted(self):
        rng = np.random.default_rng(0)
        edge = 16
        brain = np.zeros((edge,) * 3, bool)
        brain[3:13, 3:13, 3:13] = True

        def scans(n):
            x = np.stack([smooth(rng, (edge,) * 3) for _ in range(n)]) * brain
            return x.astype(np.float16)

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            extra, bank, out = tmp / "extra", tmp / "bank", tmp / "out"
            for d in (extra, bank, out):
                d.mkdir()
            t1, fl = scans(20), scans(20)
            t1[7], fl[7] = t1[2], fl[2]  # a byte copy
            t1[9] = (t1[4].astype(np.float32) + 0.05 * scans(1)[0]).astype(np.float16)  # a near copy
            b = {s: scans(n) for s, n in (("train", 30), ("val", 8), ("test", 6))}
            b["val"][3] = t1[12]  # a bank twin of extra row 12
            np.save(extra / "train_t1.npy", t1)
            np.save(extra / "train_flair.npy", fl)
            for s, x in b.items():
                np.save(bank / f"{s}_t1.npy", x)
            with open(extra / "manifest.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["key", "folder", "row"])
                w.writeheader()
                for i in range(20):
                    w.writerow({"key": f"k{i}", "folder": "SABRE" if i < 10 else "EPAD", "row": i})
                w.writerow({"key": "gone", "folder": "POPPY", "row": -1})
            P.dups(out, extra, bank)
            keep = np.load(out / "extra_keep.npy")
            report = json.loads((out / "prep.json").read_text())["dups"]
        self.assertEqual(sorted(set(range(20)) - set(keep.tolist())), [7, 9, 12])
        self.assertEqual(report["extra_pairs"], 2)
        self.assertEqual(report["byte_copy_pairs"], 1)
        self.assertEqual(report["bank_pairs"], 1)
        self.assertTrue(report["gate_n"])
        self.assertEqual(report["dropped_by_cohort"], {"SABRE": 2, "EPAD": 1})


class GateO(unittest.TestCase):
    def test_alignment_matches_adni_bank(self):
        rng = np.random.default_rng(1)
        shape = (181, 217, 181)
        vol = smooth(rng, shape, 2) + 3.0
        mask = np.zeros(shape, bool)
        mask[30:150, 40:180, 30:150] = True
        two, brain2 = AB.block_mean(vol, mask, 2)
        x2 = AB.standardize(AB.centre_box(two, 96), AB.centre_box(brain2, 96))
        one, brain1 = AB.block_mean(vol, mask, 1)
        x1 = AB.standardize(AB.centre_box(one, 192), AB.centre_box(brain1, 192))
        pairs = P.block_pairs(shape)
        a, m, v = P.block_view(x1, x2, pairs)
        self.assertGreater(np.corrcoef(a[v], m[v])[0, 1], 0.9999)
        # one 1 mm voxel off on the first axis reads clearly lower
        shifted = [(pairs[0][0], pairs[0][1] - 1, pairs[0][2] + 1)] + pairs[1:]
        a, m, v = P.block_view(x1, x2, shifted)
        self.assertLess(np.corrcoef(a[v], m[v])[0, 1], 0.99)
        self.assertEqual([p[2] for p in pairs], [1, 0, 1])


if __name__ == "__main__":
    unittest.main()
