"""Tests for render.py and plot.py on stand-in volumes (no ADNI data), for both baselines: the stage 115b follow-up's
16^3 autoencoder and stage 120's 64^3 one.

/home/ng24/miniconda3/envs/monai_env/bin/python -m unittest discover -s out/burden_feasibility_20261102/causal/stage115b_autoencoder_images -p 'test_render.py'
"""

import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot  # noqa: E402
import render  # noqa: E402

FOLLOW_UP = HERE.parent / "stage115b_autoencoder"  # 16^3 input
STAGE120 = HERE.parent / "stage120"  # 64^3 input


def stand_in(rng, view, n):
    """Ellipsoid brains, z-scored inside and 0 outside as in adni_bank.py, with a bright spot at the subject's front
    left (low first index, high second index) so orientation can be checked by eye."""
    g = np.mgrid[0:64, 0:64, 0:64].astype(np.float32) - 31.5
    out = np.zeros((n, 64, 64, 64), dtype=np.float16)
    for i in range(n):
        a, b, c = 22 + rng.normal(0, 2), 27 + rng.normal(0, 2), 21 + rng.normal(0, 2)
        shell = (g[0] / a) ** 2 + (g[1] / b) ** 2 + (g[2] / c) ** 2
        inside = shell <= 1
        ventricle = (g[0] / (4 + abs(rng.normal(0, 1.5)))) ** 2 + ((g[1] - 2) / 10) ** 2 + ((g[2] - 3) / 6) ** 2 <= 1
        spot = (g[0] + 12) ** 2 + (g[1] - 15) ** 2 + (g[2] - 3) ** 2 <= 16
        image = inside.astype(np.float32)
        image[inside & (shell > 0.7)] = 0.6 if view == "t1" else 0.9
        image[ventricle & inside] = 0.2 if view == "t1" else 0.1
        image[spot & inside] = 1.6
        image += rng.normal(0, 0.05, image.shape).astype(np.float32) * inside
        values = image[inside]
        image[inside] = (values - values.mean()) / values.std()
        image[~inside] = 0
        out[i] = image
    return out


def make(tmp, n=9, trained_epochs=0, train_dir=FOLLOW_UP):
    """A stand-in bank (test split, and train/val when the model is to be trained) and a baseline's outputs."""
    rng = np.random.default_rng(0)
    bank, ae = tmp / "bank", tmp / "ae"
    bank.mkdir()
    ae.mkdir()
    splits = ("test",) if not trained_epochs else ("train", "val", "test")
    for split in splits:
        np.save(bank / f"{split}_ids.npy", np.array([f"123_S_{4000 + i:04d}" for i in range(n)]))
        for view in render.VIEWS:
            np.save(bank / f"{split}_{view}.npy", stand_in(rng, view, n))
    train = render.load_train(train_dir)
    weights, metrics = {}, {}
    for view in render.VIEWS:
        if trained_epochs:
            data = {split: train.images(bank / f"{split}_{view}.npy") for split in ("train", "val", "test")}
            if "patience" in inspect.signature(train.fit).parameters:
                _, metrics[view], weights[view] = train.fit(data, 42, trained_epochs, trained_epochs, "cpu")
            else:
                _, metrics[view], weights[view] = train.fit(data, 42, trained_epochs, "cpu")
        else:
            torch.manual_seed(42)
            weights[view] = train.Autoencoder().state_dict()
            metrics[view] = {"epoch": 0, "validation_loss": None}
    torch.save(weights, ae / "models.pt")
    (ae / "training.json").write_text(json.dumps({"seed": 42, "units": 14, "views": metrics}) + "\n")
    return bank, ae


class Render(unittest.TestCase):
    def check(self, train_dir, grid, extra=None):
        """Render and plot a baseline on stand-in data; ``extra(bank, data)`` runs while the files still exist."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            bank, ae = make(tmp, train_dir=train_dir)
            out = tmp / "out"
            summary = render.render(bank, ae, out, train_dir)
            data = np.load(out / "images.npz")
            self.assertEqual(summary["grid"], grid)
            self.assertEqual(data["scan"].shape, (3, 2, 3, 64, 64))
            for key in ("input", "rebuilt", "brain"):
                self.assertEqual(data[key].shape, (3, 2, 3, grid, grid))
            self.assertEqual(data["error"].shape, (3, 2))
            self.assertTrue(np.isfinite(data["r2"]).all())
            mean = data["error"].mean(1)
            self.assertTrue(mean[0] <= mean[1] <= mean[2])
            self.assertEqual(summary["subjects_in_test"], 9)
            self.assertIn("test_r2_at_16", summary)
            text = (out / "summary.json").read_text()
            self.assertNotIn("_S_", text)  # no subject IDs
            scan = np.load(bank / "test_t1.npy")[0].astype(np.float32)
            np.testing.assert_allclose(render.middle(scan, "axial"), scan[:, :, 33])
            paths = plot.plot(out, prefix=f"g{grid}")
            self.assertEqual([p.name for p in paths], [f"g{grid}_axial.png", f"g{grid}_coronal.png",
                                                      f"g{grid}_sagittal.png"])
            self.assertTrue(all(p.stat().st_size > 10_000 for p in paths))
            if extra:
                extra(bank, data)

    def test_follow_up_16(self):
        def block_means(bank, data):
            # the 16^3 slice is the scan's 4-slice block mean through the same place (slices 32-35)
            scan = np.load(bank / "test_t1.npy").astype(np.float32)
            grid = render.load_train(FOLLOW_UP).images(bank / "test_t1.npy")[:, 0].numpy()
            for i in range(len(scan)):
                block = scan[i, :, :, 32:36].mean(2).reshape(16, 4, 16, 4).mean((1, 3))
                np.testing.assert_allclose(render.middle(grid[i], "axial"), block, atol=1e-5)

        self.check(FOLLOW_UP, 16, block_means)

    def test_stage120_64(self):
        def same_as_scan(bank, data):
            np.testing.assert_allclose(data["input"], data["scan"], atol=1e-6)  # at 64^3 the input is the scan

        self.check(STAGE120, 64, same_as_scan)


if __name__ == "__main__":
    unittest.main()
