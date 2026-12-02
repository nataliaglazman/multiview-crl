"""Stage 88's InfoNCE parts (out/burden_feasibility_20261102/entropy_alignment.py) against the trainer's loss.

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import unittest

import numpy as np
import torch

import entropy_alignment as EA
import training.losses as losses
import training.main_conv_synthetic as T


def trainer_loss(t1, flair, tau=0.1):
    """The training's InfoNCE on one batch: --standardize-code, cosine, --cross-view-negs-only, both directions."""
    hz = T.standardize_contrastive_code(torch.from_numpy(np.stack([t1, flair])).double())
    loss = losses.infonce_loss(
        hz,
        sim_metric=torch.nn.CosineSimilarity(dim=-1),
        criterion=torch.nn.CrossEntropyLoss(),
        tau=tau,
        estimated_content_indices=[list(range(hz.shape[-1]))],
        subsets=[(0, 1)],
        cross_view_negs_only=True,
    )
    return float(loss.squeeze())


class TestParts(unittest.TestCase):
    def test_parts_sum_to_the_trainers_loss(self):
        rng = np.random.default_rng(0)
        for batch, units, noise in ((32, 8, 0.3), (17, 3, 1.0), (32, 10, 0.05)):
            t1 = rng.normal(size=(batch, units)) * rng.uniform(0.5, 3, size=units)
            flair = t1 + noise * rng.normal(size=(batch, units))
            align, entropy = EA.parts(t1, flair)
            self.assertAlmostEqual(align + entropy, trainer_loss(t1, flair), places=6)

    def test_alignment_part_is_the_mean_cosine(self):
        rng = np.random.default_rng(1)
        t1 = rng.normal(size=(32, 8))
        flair = t1 + 0.2 * rng.normal(size=(32, 8))
        align, _ = EA.parts(t1, flair)
        a = EA.on_unit_sphere(EA.standardized_batches(t1))
        b = EA.on_unit_sphere(EA.standardized_batches(flair))
        self.assertAlmostEqual(align, -2 * np.mean((a * b).sum(1)) / 0.1, places=9)

    def test_batched_parts_are_the_mean_over_batches(self):
        rng = np.random.default_rng(2)
        t1 = rng.normal(size=(200, 8))
        flair = t1 + 0.5 * rng.normal(size=(200, 8))
        index = EA.uniform_batches(200, 7, seed=3)
        align, entropy = EA.parts(t1[index], flair[index])
        loop = np.array([EA.parts(t1[i], flair[i]) for i in index])
        self.assertAlmostEqual(align, loop[:, 0].mean(), places=9)
        self.assertAlmostEqual(entropy, loop[:, 1].mean(), places=9)

    def test_code_batches_are_each_subject_and_its_nearest_neighbours(self):
        rng = np.random.default_rng(4)
        code = rng.normal(size=(2, 300, 8))
        index = EA.code_batches(code)
        self.assertEqual(index.shape, (300, 32))
        np.testing.assert_array_equal(index[:, 0], np.arange(300))
        self.assertTrue(all(len(set(row)) == 32 for row in index))

    def test_an_unshared_direction_costs_alignment(self):
        """Signs: one of eight directions replaced by noise the views do not share raises the alignment part."""
        rng = np.random.default_rng(5)
        content = rng.normal(size=(1000, 8))
        full = [content + 0.1 * rng.normal(size=content.shape) for _ in range(2)]
        lost = [v.copy() for v in full]
        for v in lost:
            v[:, 7] = rng.normal(size=1000)
        self.assertGreater(EA.parts(*lost)[0], EA.parts(*full)[0] + 1.0)

    def test_canonical_correlations_of_shared_and_private_directions(self):
        rng = np.random.default_rng(6)
        shared = rng.normal(size=(3000, 3))
        views = [np.c_[shared + 0.1 * rng.normal(size=(3000, 3)), rng.normal(size=(3000, 1))] for _ in range(2)]
        cc = EA.canonical([v[:2000] for v in views], [v[2000:] for v in views])
        self.assertGreater(min(cc["test"][:3]), 0.95)
        self.assertLess(abs(cc["test"][3]), 0.1)

    def test_logged_reads_the_last_training_averages(self):
        import tempfile
        from pathlib import Path

        lines = ["step     0 code volume R2 T1 +0.845 | {}", "step     1 code neighbourhoods rebuilt"]
        lines += [f"step {50 * k:5d} global {1.0 + k:.3f} predict {0.5:.3f} 0.36s/step" for k in range(1, 51)]
        lines.insert(30, "step  2000 code volume R2 T1 +0.9 | global 9.0 predict 9.0")
        with tempfile.TemporaryDirectory() as folder:
            old = EA.LOGS
            try:
                EA.LOGS = Path(folder)
                (EA.LOGS / "run.log").write_text("\n".join(lines))
                out = EA.logged("run", last=40)
            finally:
                EA.LOGS = old
        self.assertEqual(out["steps"], [550, 2500])
        self.assertAlmostEqual(out["global"], np.mean(np.arange(11, 51) + 1.0))
        self.assertAlmostEqual(out["predict"], 0.5)


if __name__ == "__main__":
    unittest.main()
