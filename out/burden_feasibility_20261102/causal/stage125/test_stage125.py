"""Tests for stage 125's nuisance.py and summary.py on toy subjects (no ADNI data). adni_audit.subjects reads ADNI's
file names, so the test hands audit() toy subject records with the same fields, and fewer shuffles and draws.

cd /home/ng24/projects/multiview-crl && /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover \
    -s out/burden_feasibility_20261102/causal/stage125 -p 'test_*.py'
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adni_audit as AU  # noqa: E402  (the pinned copy)
import nuisance as N  # noqa: E402
import summary as S  # noqa: E402


def toy(tmp, n=(90, 30, 30)):
    """A toy bank (16^3 scans whose noise follows the site), subject records, two codes (one reads the scans' noise,
    one does not) and a chart of the first."""
    rng = np.random.default_rng(3)
    sites = ("011", "022", "033")
    info, ids, noise = {}, {}, {}
    count = 0
    bank = tmp / "bank"
    bank.mkdir()
    for split, k in zip(("train", "val", "test"), n):
        ids[split] = []
        vols = {v: np.zeros((k, 16, 16, 16), dtype=np.float16) for v in N.BANK_VIEWS}
        for i in range(k):
            site = sites[count % 3]
            s = f"{site}_S_{1000 + count:04d}"
            count += 1
            ids[split].append(s)
            info[s] = {"visit": "same", "site": site, "t1_protocol": f"p{count % 2}", "flair_protocol": f"f{count % 2}",
                       "adni4_protocol": str(count % 2), "phase": f"ADNI{count % 2 + 2}", "field_strength": "3",
                       "diagnosis": ("CN", "MCI", "AD")[count % 3]}
            level = 0.1 + 0.3 * sites.index(site) + 0.05 * rng.random()
            noise[s] = level
            g = np.mgrid[0:16, 0:16, 0:16] - 7.5
            radius = (g ** 2).sum(0)
            brain = radius < 36
            tissue = np.where(radius < 12, 2.0, 1.0)  # two tissues: z-scoring keeps noise relative to their contrast
            for v in N.BANK_VIEWS:
                x = np.where(brain, tissue + level * rng.normal(size=(16, 16, 16)), 0.0)
                x[brain] = (x[brain] - x[brain].mean()) / x[brain].std()
                vols[v][i] = x
        np.save(bank / f"{split}_ids.npy", np.array(ids[split]))
        for v in N.BANK_VIEWS:
            np.save(bank / f"{split}_{v}.npy", vols[v])

    def export(name, reads):
        arrays = {}
        for split in ("train", "val", "test"):
            k = len(ids[split])
            signal = np.array([noise[s] for s in ids[split]]) if reads else rng.normal(size=k)
            arrays[f"code_{split}"] = np.stack([np.column_stack([signal + 0.01 * rng.normal(size=k),
                                                                 rng.normal(size=(k, 13))]) for _ in range(2)])
            arrays[f"ids_{split}"] = np.array(ids[split])
        np.savez(tmp / f"{name}.npz", **arrays)
        return arrays

    parent = export("parent", reads=False)
    export("ae", reads=True)
    held = np.concatenate([parent["code_val"], parent["code_test"]], axis=1)
    np.savez(tmp / "chart.npz", code_train=parent["code_train"][:, :, :14], code_heldout=held[:, :, :14],
             meta=json.dumps({"parent": "parent", "units": 14}))
    return info, bank


class Audit(unittest.TestCase):
    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            info, bank = toy(tmp)
            counts = {"toy": len(info)}
            with mock.patch.object(AU, "subjects", lambda *a: (info, counts)), mock.patch.object(AU, "SHUFFLES", 5), \
                    mock.patch.object(AU, "BOOT", 50), mock.patch.object(AU, "NULL", 20), \
                    mock.patch.object(AU, "MIN_CLASS", 10):
                N.audit(tmp / "out" / "audit.json", None, None, bank, {"ae64": tmp / "ae.npz"},
                        {"chart14": (tmp / "chart.npz", tmp / "parent.npz")}, jobs=2)
            report = json.loads((tmp / "out" / "audit.json").read_text())
            self.assertEqual(sorted(report["codes"]), ["ae64", "chart14"])
            text = json.dumps(report)
            self.assertNotIn("_S_1", text)  # no subject IDs in the report
            a, c = report["codes"]["ae64"], report["codes"]["chart14"]
            for row in (a, c):
                self.assertEqual(row["units"], 14)
                self.assertEqual(sorted(row["B"]["T1"]), sorted(AU.AUDITED))
                self.assertEqual(row["S"]["subjects"], 150)
            # the toy autoencoder's first unit is each scan's noise level: it reads its own view's noise
            self.assertGreater(a["S"]["T1"]["own"]["noise"], 0.5)
            self.assertLess(c["S"]["T1"]["own"]["noise"], 0.3)
            result, out = S.read(tmp / "out" / "audit.json", reference=None)
            self.assertIn("rule N:", out)
            self.assertIn("rule S:", out)

    def test_chart_export_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            toy(tmp, n=(30, 12, 12))
            path = N.chart_export(tmp / "chart.npz", tmp / "parent.npz", tmp / "chart_export.npz")
            d, p = np.load(path), np.load(tmp / "parent.npz")
            for split in ("train", "val", "test"):
                np.testing.assert_array_equal(d[f"ids_{split}"], p[f"ids_{split}"])
                np.testing.assert_allclose(d[f"code_{split}"], p[f"code_{split}"][:, :, :14])

    def test_scan_stats(self):
        x = np.zeros((16, 16, 16), dtype=np.float32)
        x[2:14, 2:14, 2:14] = np.random.default_rng(0).normal(size=(12, 12, 12))
        noise, spread, skew = N.scan_stats(x)
        self.assertGreater(noise, 0.5)
        self.assertGreater(spread, 2.5)
        self.assertLess(abs(skew), 0.3)


class Rules(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(S.rule_n({"site": (0.12, 0.15), "t1_protocol": (0.11, 0.10), "adni4_protocol": (0.0, 0.0)}),
                         "the reconstruction code reads the scanner more")
        self.assertEqual(S.rule_n({"site": (0.01, -0.02), "t1_protocol": (0.04, 0.0), "adni4_protocol": (0.0, 0.03)}),
                         "no difference")
        self.assertEqual(S.rule_n({"site": (0.12, 0.15), "t1_protocol": (0.04, 0.0), "adni4_protocol": (0.0, 0.0)}),
                         "unresolved")
        self.assertEqual(S.rule_s([0.12, 0.30]), "the reconstruction code keeps more of each view's own style")
        self.assertEqual(S.rule_s([0.02, -0.03]), "no difference")
        self.assertEqual(S.rule_s([0.12, 0.02]), "unresolved")


if __name__ == "__main__":
    unittest.main()
