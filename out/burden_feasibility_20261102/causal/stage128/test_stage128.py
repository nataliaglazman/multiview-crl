"""Tests for stage 128's protocol_path.py and summary.py on toy subjects in ADNI's layout (no ADNI data): stage 122's
toy, with protocol labels and a toy autoencoder that carries the protocol.

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102/causal/stage128:out/burden_feasibility_20261102:. \
    /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover -s out/burden_feasibility_20261102/causal/stage128 -p 'test_*.py'
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned modules first
sys.path.insert(1, str(HERE.parent / "stage122"))  # stage 122's toy
import adni_anchors as A  # noqa: E402
import protocol_path as PP  # noqa: E402
import summary as S  # noqa: E402
import test_stage122 as T122  # noqa: E402


def toy(tmp):
    """Stage 122's toy, plus a T1 protocol per subject and a 64³ autoencoder whose first unit reads it."""
    T122.toy(tmp)
    rng = np.random.default_rng(11)
    protocols = ("mprage", "ir-fspgr", "mprage_grappa", "accelerated")
    ae = dict(np.load(tmp / "ae64.npz"))
    info = {}
    for split in A.SPLITS:
        ids = ae[f"ids_{split}"]
        index = rng.integers(0, len(protocols), len(ids))
        for s, i in zip(ids, index):
            info[str(s)] = {"t1_protocol": protocols[i]}
        ae[f"code_{split}"][:, :, 0] = index + 0.1 * rng.normal(size=(2, len(ids)))
    np.savez(tmp / "ae64.npz", **ae)
    return info


class Stage128(unittest.TestCase):
    def test_score_and_read(self):
        picks = A.PICKS
        A.PICKS = {16: ("toy16", 7), 20: ("toy20", 9)}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                info = toy(tmp)
                PP.score(tmp / "score.json", tmp / "anchors.csv", None, None,
                         {"toy16": tmp / "toy16.npz", "toy20": tmp / "toy20.npz"},
                         {"toy16": tmp / "toy16_floor.npz", "toy20": tmp / "toy20_floor.npz"}, [tmp / "charts"], None,
                         {"ae64": (tmp / "ae64.npz", tmp / "ae64_floor.npz"),
                          "ae16": (tmp / "ae16.npz", tmp / "ae16_floor.npz")},
                         seeds=3, jobs=2, adnimerge=tmp / "adnimerge.csv", info=info)
                report = json.loads((tmp / "score.json").read_text())
                held = report["effects"]["heldout"]["rbf"]
                self.assertIn("P", held)
                for key in ("W", "W+P", "anchors+P", "20/chart/T1", "ae64/code/FLAIR", "ae16/twin/T1"):
                    self.assertIn(key, held["P"])
                    self.assertIn(key, held["G"])
                self.assertEqual(report["protocol_task"]["classes"], sorted(("mprage", "ir-fspgr", "mprage_grappa",
                                                                             "accelerated")))
                self.assertNotIn("_S_", json.dumps(report["protocol_task"]))
                result, text = S.read(tmp / "score.json")
                self.assertIn("Calibration:", text)
                self.assertIn("rule P:", text)
                self.assertEqual(len(result["deltas"]), 2)
        finally:
            A.PICKS = picks

    def test_paired_with_g(self):
        """With Q at zero, task P's treatment and outcome are G's, draw for draw."""
        rng = np.random.default_rng(0)
        image, cov = rng.normal(size=200), rng.normal(size=200)
        t_p, y_p = PP.simulate(image, cov, np.zeros(200), seed=4)
        t_g, y_g = PP.C.simulate(image, cov, seed=4)
        np.testing.assert_array_equal(t_p, t_g)
        np.testing.assert_allclose(y_p, y_g)
        t_q, y_q = PP.simulate(image, cov, 3 * rng.normal(size=200), seed=4)
        self.assertFalse(np.array_equal(t_q, t_g))
        # Q moves treatment only: the outcome differs from G's only through the treatment
        np.testing.assert_allclose(y_q - PP.C.EFFECT * t_q, y_g - PP.C.EFFECT * t_g)

    def test_protocol_score(self):
        block = PP.onehot(["a", "b", "a", None, "c", "b"], ["a", "b"])
        self.assertEqual(block.shape, (6, 3))
        self.assertEqual(block[3, 2], 1.0)  # unlabelled: pooled
        q = PP.protocol_score(block, seed=1)
        self.assertAlmostEqual(float(q.mean()), 0.0, places=9)
        self.assertAlmostEqual(float(q.std()), 1.0, places=9)

    def test_rule(self):
        self.assertEqual(S.rule_p([0.12, 0.20]), "the protocol path costs the reconstruction code")
        self.assertEqual(S.rule_p([0.02, -0.05]), "no cost")
        self.assertEqual(S.rule_p([0.12, 0.02]), "unresolved")


if __name__ == "__main__":
    unittest.main()
