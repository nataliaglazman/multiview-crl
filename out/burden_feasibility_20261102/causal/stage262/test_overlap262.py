"""Tests for stage 262's check O (overlap262.py). Torch-free; stand-in data only (no ADNI data).

    cd out/burden_feasibility_20261102/causal/stage262 && \
        PYTHONPATH=.:../stage244:. ~/miniconda3/envs/monai_env/bin/python -m unittest test_overlap262.py
"""

import csv
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np

import overlap262 as O
import score262 as X
import test_score262 as TS

IN_TRAINING = (2, 7)  # AMIGO ADNI row 2 is bank training person 7 (same roster number and code)
IN_HELD_OUT = (5, 1)  # AMIGO ADNI row 5 has validation person 1's code (another roster number)


def layout(root):
    TS.stand_in(root, np.random.default_rng(9))
    n = TS.N_TR + TS.N_VA + TS.N_TE
    ids = np.array([f"{i:03d}_S_{i:04d}" for i in range(n)])
    splits = {"train": slice(0, TS.N_TR), "val": slice(TS.N_TR, TS.N_TR + TS.N_VA),
              "test": slice(TS.N_TR + TS.N_VA, n)}
    (root / O.D.BANK).mkdir(parents=True, exist_ok=True)
    for s, sl in splits.items():
        np.save(root / O.D.BANK / f"{s}_ids.npy", ids[sl])
    path = root / X.EXTRA / "bank" / "manifest.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["rid"] = ""
        if r["folder"] in X.ADNI_FOLDERS and int(r["row"]) >= 0:
            r["rid"] = str(7000 + int(r["row"]))
    rows[IN_TRAINING[0]]["rid"] = str(O.roster(ids[IN_TRAINING[1]]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row", "folder", "rid"])
        w.writeheader()
        w.writerows(rows)
    for s in X.SEEDS:
        p = root / X.CODES.format(s)
        with np.load(p) as z:
            arrays = {k: z[k].copy() for k in z.files}
        arrays["code_extra"][:, IN_TRAINING[0]] = arrays["code_train"][:, IN_TRAINING[1]]
        arrays["code_extra"][:, IN_HELD_OUT[0]] = arrays["code_val"][:, IN_HELD_OUT[1]]
        np.savez(p, **arrays)


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        layout(cls.root)
        cls.out = cls.root / "overlap.json"
        O.check(cls.out, cls.root)
        cls.text = cls.out.read_text()
        cls.res = json.loads(cls.text)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_found(self):
        o1 = self.res["o1"]
        self.assertEqual((o1["amigo_adni_rows"], o1["distinct"], o1["train"], o1["val"], o1["test"]), (20, 20, 1, 0, 0))
        for s in X.SEEDS:
            self.assertEqual(self.res["o2"][str(s)].get("AMIGO+held-out"), 1)
            o3 = self.res["o3"][str(s)]
            self.assertEqual(o3["rows"], 20)
            self.assertGreaterEqual(o3["by_neighbour"].get("train", 0), 1)
            self.assertGreaterEqual(o3["by_neighbour"].get("val", 0), 1)
        self.assertEqual(self.res["o3_shared"], {"train": 1, "val": 1})

    def test_reading_and_privacy(self):
        self.assertEqual(O.read(self.out, self.root / "overlap.txt"), "AMIGO's ADNI rows overlap ADNI's people, in training")
        self.assertIsNone(re.search(r"[0-9]{3}_S_[0-9]{3,5}", self.text))
        self.assertNotIn("7002", self.text)
        with self.assertRaises(SystemExit):
            O.check(self.out, self.root)
        res = json.loads(self.text)
        res["o1"].update(train=0)
        res["o3_shared"] = {}
        self.assertEqual(O.reading(res), "no overlap found")


if __name__ == "__main__":
    unittest.main()
