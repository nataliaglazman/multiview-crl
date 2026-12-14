"""Stage 157 step 2: train_ae.py (1 mm, 20 units) against stage 144's (2 mm, 14 units), on toy float16 banks on the
CPU. With both set to the same edge and width, the two must train the same weights and export the same codes: holding
the scans as float16 and turning each batch into float32 changes nothing. At 192 the network ends at 12^3 cells, at
96 at 6^3, and the code has 20 units; the command line sets the width and edge.

cd /home/ng24/projects/multiview-crl && /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest \
    out/burden_feasibility_20261102/causal/stage157/test_train_ae.py
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


OURS = load(HERE / "train_ae.py", "train_ae_157")
THEIRS = load(HERE.parent / "stage144" / "train_ae.py", "train_ae_144")
EDGE = 32


def toy_bank(root):
    rng = np.random.default_rng(0)
    grid = np.indices((EDGE,) * 3) - (EDGE - 1) / 2
    brain = (grid**2).sum(0) < (0.4 * EDGE) ** 2
    root.mkdir()
    for split, n in (("train", 40), ("val", 12), ("test", 8)):
        for view in ("t1", "flair"):
            shared = rng.normal(size=(n, 1, 1, 1)) * grid[1] / EDGE
            x = (shared + 0.5 * rng.normal(size=(n,) + (EDGE,) * 3)) * brain
            np.save(root / f"{split}_{view}.npy", x.astype(np.float16))
        np.save(root / f"{split}_ids.npy", np.array([f"s{i}" for i in range(n)]))


class SameAsStage144(unittest.TestCase):
    def setUp(self):
        self.saved = [(m, m.EDGE, m.CELLS, m.UNITS) for m in (OURS, THEIRS)]
        for m in (OURS, THEIRS):
            m.EDGE, m.CELLS, m.UNITS = EDGE, EDGE // 16, 14

    def tearDown(self):
        for m, edge, cells, units in self.saved:
            m.EDGE, m.CELLS, m.UNITS = edge, cells, units

    def test_same_weights_and_codes(self):
        torch.set_num_threads(4)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            toy_bank(tmp / "bank")
            OURS.train(tmp / "bank", tmp / "ours", 42, 4, 2, "cpu")
            THEIRS.train(tmp / "bank", tmp / "theirs", 42, 4, 2, "cpu")
            ours, theirs = (json.loads((tmp / d / "training.json").read_text()) for d in ("ours", "theirs"))
            self.assertEqual(ours, theirs)
            for name in ("trained", "untrained"):
                a, b = np.load(tmp / "ours" / f"{name}.npz"), np.load(tmp / "theirs" / f"{name}.npz")
                self.assertEqual(sorted(a.files), sorted(b.files))
                for k in a.files:
                    if a[k].dtype.kind == "f":
                        np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-6, err_msg=k)
                    else:
                        np.testing.assert_array_equal(a[k], b[k])
            a, b = (torch.load(tmp / d / "models.pt", map_location="cpu") for d in ("ours", "theirs"))
            for view in ("t1", "flair"):
                for k in a[view]:
                    torch.testing.assert_close(a[view][k], b[view][k], rtol=0, atol=1e-6)
            self.assertEqual(np.load(tmp / "ours" / "trained.npz")["code_train"].shape, (2, 40, 14))

    def test_holds_the_scans_as_float16(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            toy_bank(tmp / "bank")
            self.assertEqual(OURS.images(tmp / "bank" / "val_t1.npy").dtype, torch.float16)
            np.save(tmp / "bank" / "val_t1.npy", np.load(tmp / "bank" / "val_t1.npy").astype(np.float32))
            with self.assertRaises(ValueError):
                OURS.images(tmp / "bank" / "val_t1.npy")


class TwentyUnits(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual((OURS.EDGE, OURS.CELLS, OURS.UNITS), (192, 12, 20))

    def test_shapes_at_both_edges(self):
        saved = OURS.EDGE, OURS.CELLS
        try:
            for edge in (192, 96):
                OURS.EDGE, OURS.CELLS = edge, edge // 16
                net = OURS.Autoencoder()
                self.assertEqual(net.encoder[-1].in_features, 64 * (edge // 16) ** 3)
                with torch.no_grad():
                    x = torch.zeros(1, 1, edge, edge, edge)
                    self.assertEqual(net.encoder(x).shape, (1, 20))
                    self.assertEqual(net(x).shape, x.shape)
        finally:
            OURS.EDGE, OURS.CELLS = saved

    def test_command_line(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            toy_bank(tmp / "bank")  # edge 32: refused at the default edges
            done = subprocess.run([sys.executable, str(HERE / "train_ae.py"), str(tmp / "bank"), str(tmp / "out"),
                                   "--device", "cpu"], capture_output=True, text=True)
            self.assertNotEqual(done.returncode, 0)
            self.assertIn("expected (subject, 192, 192, 192) float16", done.stderr)
            done = subprocess.run([sys.executable, str(HERE / "train_ae.py"), str(tmp / "bank"), str(tmp / "out"),
                                   "--edge", "64"], capture_output=True, text=True)
            self.assertIn("invalid choice", done.stderr)


if __name__ == "__main__":
    unittest.main()
