"""Tests for stage 122's confounding_ae.py and summary.py on toy subjects in ADNI's layout (no ADNI data), built as
adni_confounding.smoke builds them, with two toy autoencoders added.

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage122:out/burden_feasibility_20261102:. \
    /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover -s out/burden_feasibility_20261102/causal/stage122 -p 'test_*.py'
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned adni_anchors.py and adni_confounding.py come first
import adni_anchors as A  # noqa: E402
import confounding_ae as CA  # noqa: E402
import summary as S  # noqa: E402


def toy(tmp):
    """adni_confounding.smoke's toy subjects, picks, twins and charts, plus a toy 64^3 autoencoder that holds the
    anatomy and a 16^3 one that holds only head size and the brain."""
    rng = np.random.default_rng(5)
    n = {"train": 400, "val": 100, "test": 100}
    ids, codes, floor, ae64, ae16, noise, rows, merge = {}, {}, {}, {}, {}, {}, [], []
    start = 0
    for split, k in n.items():
        ids[split] = [f"{(start + i) % 9:03d}_S_{start + i:04d}" for i in range(k)]
        start += k
        age = rng.normal(73, 7, k)
        male = rng.integers(0, 2, k)
        apoe = rng.choice([0, 1, 2], k, p=[0.54, 0.36, 0.10])
        educ = rng.normal(16, 3, k)
        icv = 0.8 * male + rng.normal(size=k)
        own = rng.normal(size=(k, 5))
        brain = 0.6 * icv - 0.04 * (age - 73) + own[:, 0]
        ventricle = 0.4 * icv + 0.05 * (age - 73) - 0.3 * brain + own[:, 1]
        hippocampus = 0.3 * icv - 0.05 * (age - 73) - 0.4 * apoe + 0.5 * brain + own[:, 2]
        thickness = -0.03 * (age - 73) + 0.3 * hippocampus + own[:, 3]
        wmh = 0.04 * (age - 73) + 0.3 * ventricle + own[:, 4]
        anchors = np.column_stack([icv, brain, ventricle, hippocampus, thickness, wmh, rng.normal(size=k)])
        latent = np.column_stack([icv, brain, ventricle, hippocampus, thickness, wmh, rng.normal(size=(k, 6))])
        mix = np.random.default_rng(9).normal(size=(12, 12))
        codes[split] = np.stack([np.tanh(latent @ mix / 3) + 0.05 * rng.normal(size=(k, 12)) for _ in range(2)])
        floor[split] = np.stack([np.column_stack([icv + rng.normal(size=k), rng.normal(size=(k, 11))])
                                 for _ in range(2)])
        ae64[split] = np.stack([np.column_stack([latent[:, :6] @ np.random.default_rng(3).normal(size=(6, 6)),
                                                 rng.normal(size=(k, 8))]) for _ in range(2)])
        ae16[split] = np.stack([np.column_stack([icv, brain, rng.normal(size=(k, 12))]) for _ in range(2)])
        noise[split] = np.stack([rng.normal(size=(k, 14)) for _ in range(2)])
        for s, a, ag, m, e, ap in zip(ids[split], anchors, age, male, educ, apoe):
            rows.append({"subject": s, "t1_date": "2010-06-01", "pair_gap_days": 5,
                         **{t: repr(float(v)) for t, v in zip(A.ANCHORS, a)}})
            merge.append({"PTID": s, "VISCODE": "bl", "EXAMDATE": "2009-06-01", "AGE": f"{ag - 1:.1f}",
                          "PTGENDER": "Male" if m else "Female", "PTEDUCAT": f"{e:.0f}", "APOE4": str(int(ap))})
    with open(tmp / "anchors.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "t1_date", "pair_gap_days", *A.ANCHORS])
        writer.writeheader()
        writer.writerows(rows)
    with open(tmp / "adnimerge.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(merge[0]))
        writer.writeheader()
        writer.writerows(merge)
    for name, c in (("toy16", codes), ("toy16_floor", floor), ("toy20", codes), ("toy20_floor", floor),
                    ("ae64", ae64), ("ae64_floor", noise), ("ae16", ae16), ("ae16_floor", noise)):
        arrays = {f"code_{sp}": c[sp].astype(np.float32) for sp in A.SPLITS}
        arrays.update({f"ids_{sp}": np.asarray(ids[sp]) for sp in A.SPLITS})
        np.savez(tmp / f"{name}.npz", **arrays, meta=json.dumps({}))
    (tmp / "charts").mkdir()
    held = np.concatenate([codes["val"], codes["test"]], axis=1)
    for pick, k in (("toy16", 7), ("toy20", 9)):
        np.savez(tmp / "charts" / f"{pick}_u{k + 1}.npz", code_train=codes["train"][:, :, : k + 1],
                 code_heldout=held[:, :, : k + 1], meta=json.dumps({"parent": pick, "units": k + 1}))


class Stage122(unittest.TestCase):
    def test_score_and_read(self):
        picks = A.PICKS
        A.PICKS = {16: ("toy16", 7), 20: ("toy20", 9)}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                toy(tmp)
                CA.score(tmp / "score.json", tmp / "anchors.csv", None, None,
                         {"toy16": tmp / "toy16.npz", "toy20": tmp / "toy20.npz"},
                         {"toy16": tmp / "toy16_floor.npz", "toy20": tmp / "toy20_floor.npz"}, [tmp / "charts"], None,
                         {"ae64": (tmp / "ae64.npz", tmp / "ae64_floor.npz"),
                          "ae16": (tmp / "ae16.npz", tmp / "ae16_floor.npz")},
                         seeds=3, jobs=2, adnimerge=tmp / "adnimerge.csv")
                report = json.loads((tmp / "score.json").read_text())
                keys = set(report["effects"]["heldout"]["rbf"]["G"])
                for key in ("W", "anchors", "20/code/T1", "20/twin/FLAIR", "20/chart/T1", "ae64/code/T1",
                            "ae64/twin/FLAIR", "ae16/code/FLAIR", "ae16/twin/T1"):
                    self.assertIn(key, keys)
                self.assertEqual(report["describe"]["heldout"]["sets"]["ae64/code/T1"], 14)
                result, text = S.read(tmp / "score.json", reference=None)
                self.assertIn("rule A:", text)
                self.assertIn("rule B:", text)
                self.assertIn("64³ autoencoder", text)
                # the toy autoencoder holds every anchor, the untrained one none: it should remove more
                g = report["effects"]["heldout"]["rbf"]["G"]
                self.assertGreater(g["ae64/code/T1"]["removed"], g["ae64/twin/T1"]["removed"])
        finally:
            A.PICKS = picks

    def test_refuses_a_clashing_name(self):
        with self.assertRaises(SystemExit):
            CA.score(Path("x.json"), None, None, None, {"ae64": Path("a")}, {}, [], None,
                     {"ae64": (Path("b"), Path("c"))})

    def test_rules(self):
        self.assertEqual(S.rule_a([0.12, 0.30]), "the chart is the better adjustment set for general anatomy")
        self.assertTrue(S.rule_a([-0.05, 0.0]).startswith("no advantage"))
        self.assertEqual(S.rule_a([0.12, -0.02]), "unresolved")
        self.assertTrue(S.rule_b(8, 10).startswith("works"))
        self.assertEqual(S.rule_b(5, 10), "fails")
        self.assertEqual(S.rule_b(6, 10), "unresolved")
        self.assertTrue(S.rule_b(0, 0).startswith("unreadable"))


if __name__ == "__main__":
    unittest.main()
