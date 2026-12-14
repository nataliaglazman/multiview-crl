"""Tests for stage 157 step 1's resolution_check.py and summary.py on toy banks (no ADNI data).

The toy subjects have a fine cortical stripe pattern, period 2 voxels on a 48^3 grid, whose mix is their "thickness"
anchor. Block means of 2 (the "2 mm" bank, 24^3) cancel the stripes exactly; the "1 mm" bank (48^3, no averaging) keeps
them. So the check must find a thickness gain at 1 mm, and none for an anchor with no image signal.

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage157:out/burden_feasibility_20261102:. \
    /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover -s out/burden_feasibility_20261102/causal/stage157 -p 'test_*.py'
"""

import copy
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adni_anchors as A  # noqa: E402
import resolution_check as RC  # noqa: E402
import summary as S  # noqa: E402

SIZES = {"train": 80, "val": 30, "test": 30}


def blocks(x, k):
    n = x.shape[0] // k
    return x.reshape(n, k, n, k, n, k).mean((1, 3, 5))


def finish(x):
    brain = x != 0
    x[brain] = (x[brain] - x[brain].mean()) / x[brain].std()
    return x.astype(np.float16)


def toy(tmp):
    rng = np.random.default_rng(2)
    # the brain and its shell are drawn on the 24^3 grid and repeated, so every 2-block is wholly in or out of them and
    # the 2 mm bank keeps nothing of the stripes, even at the shell's edge
    g = np.mgrid[0:24, 0:24, 0:24].astype(np.float32) * 2 - 23
    radius = np.sqrt((g ** 2).sum(0)).repeat(2, 0).repeat(2, 1).repeat(2, 2)
    # two stripe patterns of period 2, along the first and the second axis: equal variance, orthogonal, each zero over
    # every 2-block. Thickness sets their mix, so it never moves a scan's SD, and block means of 2 cancel both.
    sign = np.where(np.arange(48) % 2, -1.0, 1.0).astype(np.float32)
    first = np.broadcast_to(sign[:, None, None], (48, 48, 48))
    second = np.broadcast_to(sign[None, :, None], (48, 48, 48))
    rows, ids = [], {}
    banks = {label: tmp / label for label in ("2mm", "1mm")}
    for path in banks.values():
        path.mkdir()
    count = 0
    for split, n in SIZES.items():
        ids[split] = [f"{100 + count + i:03d}_S_{2000 + count + i:04d}" for i in range(n)]
        count += n
        volumes = {label: {key: [] for key in RC.KEYS} for label in banks}
        for s in ids[split]:
            size, thickness = rng.normal(), rng.normal()
            r = 18 + 1.5 * size
            brain = radius < r
            shell = brain & (radius > r - 6)
            for key, (inner, cortex) in zip(RC.KEYS, ((1.0, 0.6), (0.7, 1.0))):
                x = np.where(brain, inner, 0.0).astype(np.float32)
                angle = 0.5 * thickness
                x[shell] = cortex + 0.5 * (np.cos(angle) * first[shell] + np.sin(angle) * second[shell])
                x[brain] += 0.02 * rng.normal(size=int(brain.sum()))
                volumes["2mm"][key].append(finish(blocks(x, 2)))
                volumes["1mm"][key].append(finish(x.copy()))
            rows.append({"subject": s, "pair_gap_days": "5", "icv": f"{1500 + 100 * size:.3f}",
                         "brain": f"{1000 + 70 * size + 5 * rng.normal():.3f}", "ventricle": f"{rng.normal():.3f}",
                         "hippocampus": f"{rng.normal():.3f}", "thickness": f"{2.5 + 0.1 * thickness:.4f}",
                         "wmh": f"{rng.normal():.3f}", "asymmetry": f"{rng.normal():.3f}"})
        for label, path in banks.items():
            np.save(path / f"{split}_ids.npy", np.array(ids[split]))
            for key in RC.KEYS:
                np.save(path / f"{split}_{key}.npy", np.stack(volumes[label][key]))
    with open(tmp / "anchors.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return banks


def as_stage130(report):
    """A stage 130-shaped reference (3mm and 2mm keys) whose 2 mm side is this report's 2 mm side."""
    ref = copy.deepcopy(report)
    for view in ref["results"]["voxels_linear"].values():
        for cell in view.values():
            cell["3mm"] = cell.pop("1mm")
    return ref


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls.tmp.name)
        cls.banks = toy(tmp)
        cls.path = tmp / "out" / "check.json"
        with mock.patch.object(A, "BOOT", 200):
            cls.report = RC.check(cls.path, tmp / "anchors.csv", None, cls.banks, pca=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_finds_the_fine_anatomy(self):
        voxels = self.report["results"]["voxels_linear"]
        for view in A.VIEWS:
            self.assertEqual(sorted(voxels[view]["thickness"]), ["1mm", "2mm", "diff", "hi", "lo"])
            self.assertGreater(voxels[view]["thickness"]["diff"], 0.3)
            self.assertGreater(voxels[view]["thickness"]["lo"], 0.0)
            self.assertLess(abs(voxels[view]["hippocampus"]["diff"]), 0.3)  # no image signal at either size
            self.assertGreater(voxels[view]["icv"]["2mm"], 0.5)  # head size reads at both
        self.assertEqual(self.report["banks"]["2mm"]["shape"], [24, 24, 24])
        self.assertEqual(self.report["banks"]["1mm"]["shape"], [48, 48, 48])
        self.assertNotIn("_S_", self.path.read_text())

    def test_summary_reads_the_gate_after_the_replica(self):
        tmp = Path(self.tmp.name)
        reference = tmp / "stage130.json"
        reference.write_text(json.dumps(as_stage130(self.report)))
        result, out = S.read(self.path, reference)
        self.assertEqual(result["replica"]["off"], 0)
        self.assertGreater(result["replica"]["compared"], 10)
        self.assertTrue(result["R1"].startswith("gain"), result["R1"])
        self.assertIn("rule R1:", out)
        self.assertNotIn("_S_", out)

    def test_summary_refuses_a_reference_off_by_01(self):
        tmp = Path(self.tmp.name)
        ref = as_stage130(self.report)
        ref["results"]["voxels_linear"]["FLAIR"]["icv"]["2mm"] += 0.01
        reference = tmp / "stage130_off.json"
        reference.write_text(json.dumps(ref))
        result, out = S.read(self.path, reference)
        self.assertEqual(result["replica"]["off"], 1)
        self.assertTrue(result["R1"].startswith("not read"))
        self.assertIn("FAILS", out)

    def test_refuses_other_subjects(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            banks = toy(tmp)
            ids = np.load(banks["1mm"] / "val_ids.npy")
            np.save(banks["1mm"] / "val_ids.npy", ids[::-1])
            with self.assertRaises(SystemExit):
                RC.check(tmp / "check.json", tmp / "anchors.csv", None, banks, pca=False)

    def test_stage130_labels_unchanged(self):
        """With 3mm and 2mm labels the paired cells are stage 130's, key for key and value for value."""
        rng = np.random.default_rng(3)
        y = rng.normal(size=(40, 2))
        low, high = y + rng.normal(size=y.shape), y + 0.5 * rng.normal(size=y.shape)
        idx = A.boot_indices(40, seed=0)
        cells = RC.paired(y, low, high, idx)
        self.assertEqual(sorted(cells), ["2mm", "3mm", "diff", "hi", "lo"])
        np.testing.assert_allclose(cells["diff"], A.r2(y, high) - A.r2(y, low))

    def test_dual_ridge_is_ridge(self):
        from sklearn.linear_model import Ridge

        rng = np.random.default_rng(0)
        x_train, x_held = rng.normal(size=(60, 200)), rng.normal(size=(20, 200))
        y = np.column_stack([x_train[:, :3].sum(1), rng.normal(size=60)])
        k_train, k_held = RC.kernels(x_train, x_held)
        with mock.patch.object(RC, "SCALES", np.array([0.5])):
            pred, best = RC.dual_ridge(k_train, k_held, y)
        primal = Ridge(alpha=float(best[0])).fit(x_train, y).predict(x_held)
        np.testing.assert_allclose(pred, primal, atol=1e-6)

    def test_rule(self):
        cell = lambda d, lo: {"diff": d, "lo": lo}  # noqa: E731
        both = lambda d, lo: {v: cell(d, lo) for v in S.VIEWS}  # noqa: E731
        self.assertTrue(S.rule_r1({"thickness": both(0.08, 0.01), "hippocampus": both(0.0, -0.05)}).startswith("gain"))
        self.assertTrue(S.rule_r1({"thickness": both(0.01, -0.02), "hippocampus": both(0.015, -0.01)})
                        .startswith("no gain"))
        self.assertTrue(S.rule_r1({"thickness": both(0.08, -0.01), "hippocampus": both(0.0, -0.05)})
                        .startswith("unresolved"))
        one_view = {"thickness": {"T1": cell(0.08, 0.01), "FLAIR": cell(0.04, 0.01)}, "hippocampus": both(0.0, -0.05)}
        self.assertTrue(S.rule_r1(one_view).startswith("unresolved"))

    def test_stage130_reference_replicates_its_own_2mm_side(self):
        """The real stage 130 check.json has the shape summary.replica reads (no ADNI data: aggregates only)."""
        ref = json.loads((HERE.parent / "stage130" / "out" / "check.json").read_text())
        self.assertIn("2mm", ref["results"]["voxels_linear"]["T1"]["thickness"])
        ours = copy.deepcopy(ref)
        for view in ours["results"]["voxels_linear"].values():
            for cell in view.values():
                cell["1mm"] = cell.pop("3mm")
        compared, off, largest = S.replica(ours, ref)
        self.assertEqual((off, largest), (0, 0.0))
        self.assertGreaterEqual(compared, 26)


if __name__ == "__main__":
    unittest.main()
