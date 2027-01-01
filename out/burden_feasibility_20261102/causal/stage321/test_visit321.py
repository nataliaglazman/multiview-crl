"""Tests of visit321.py. From the repo root:
PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. python -m unittest discover -s causal/stage321 -p test_visit321.py
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
os.chdir(HERE.parents[3])
sys.path.insert(0, str(HERE))
import visit321 as V  # noqa: E402


class Latents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import own_variation

        cls.settings = own_variation.scm_settings()
        cls.first = np.load(f"{V.MAIN}/train_zc.npy").astype(np.float64)
        cls.n = len(cls.first)

    def visits(self, r):
        return np.stack([V.second_visit(z, V.new_parts(i, 0), r, self.settings) for i, z in enumerate(self.first)])

    def test_a_correlation_of_one_changes_nothing(self):
        np.testing.assert_allclose(self.visits(1.0), self.first, atol=1e-12)

    def test_only_the_two_factors_change_and_by_the_wanted_amount(self):
        for r in V.SIZES.values():
            second = self.visits(r)
            self.assertTrue(np.array_equal(second[:, V.UNCHANGED], self.first[:, V.UNCHANGED]))
            for name, column in V.CHANGED.items():
                caused, unit, own1 = V.split_parts(self.first, column, *self.settings)
                own2 = V.split_parts(second, column, *self.settings)[2]
                self.assertLess(abs(np.corrcoef(own1, own2)[0, 1] - r), 0.05, name)
                self.assertLess(abs(own2.std() - 1), 0.05, name)
                self.assertLess(abs(own2.mean()), 0.08, name)
                # what temporal gives sulcal width is still there
                np.testing.assert_allclose(second[:, column], caused + unit * own2, atol=1e-12)

    def test_own_parts_are_the_studys(self):
        import own_variation

        scm, scale, nonlinearity = self.settings
        target = own_variation.targets(self.first, scm, scale, nonlinearity, [V.LR, V.SULCAL])["own"]
        for j, column in enumerate((V.LR, V.SULCAL)):
            np.testing.assert_allclose(V.split_parts(self.first, column, *self.settings)[2], target[:, j], atol=1e-6)

    def test_draws_are_fixed_per_person_and_new_between_people_and_tries(self):
        self.assertTrue(np.array_equal(V.new_parts(5, 0), V.new_parts(5, 0)))
        self.assertFalse(np.array_equal(V.new_parts(5, 0), V.new_parts(6, 0)))
        self.assertFalse(np.array_equal(V.new_parts(5, 0), V.new_parts(5, 1)))
        self.assertFalse(np.array_equal(V.new_styles(5, 2)[0], V.new_styles(5, 2)[1]))

    def test_nothing_is_caused_by_a_changed_factor(self):
        for parents in self.settings[0]["parents"].values():
            self.assertFalse({V.LR, V.SULCAL} & set(parents))


class Scans(unittest.TestCase):
    """Eight people rendered end to end, then gate 1 on good and on spoiled files."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.out = Path(cls.folder.name)
        V.render(str(cls.out), 2, 8)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def scans(self, size, key):
        return np.load(self.out / size / f"train_{key}.npy")

    def test_first_visits_match_the_bank(self):
        self.assertTrue(np.load(self.out / "replay.npy").all())

    def test_every_size_has_other_scans_than_the_first_visit(self):
        for key in (V.T1KEY, "flair"):
            bank = np.load(f"{V.MAIN}/train_{key}.npy", mmap_mode="r")[:8]
            for size in V.SIZES:
                now = self.scans(size, key)
                self.assertEqual(now.shape, bank.shape)
                self.assertTrue(np.isfinite(now).all())
                self.assertFalse(any(np.array_equal(a, b) for a, b in zip(now, bank)))

    def test_a_larger_change_moves_the_scan_further(self):
        """Contrast and noise are the same at every size, so scans of two sizes differ only by the anatomy."""
        near = np.abs(self.scans("r90", "flair").astype(np.float32) - self.scans("r60", "flair")).mean()
        far = np.abs(self.scans("r90", "flair").astype(np.float32) - self.scans("r00", "flair")).mean()
        self.assertGreater(far, near)
        self.assertGreater(near, 0)

    def test_the_check_refuses_an_unfinished_bank(self):
        self.assertTrue(V.check(str(self.out)))  # eight people, no residuals
        self.assertFalse((self.out / "READY321.json").exists())
        text = (self.out / "scans.txt").read_text()
        self.assertIn("GATE 1 FAILS", text)
        self.assertIn("missing", text)


class Reading(unittest.TestCase):
    def test_the_line_reads_a_planted_value_and_not_a_foreign_one(self):
        rng = np.random.default_rng(0)
        value = rng.standard_normal((400, 2))
        scans = value @ rng.standard_normal((2, 60)) + 0.3 * rng.standard_normal((400, 60))
        good = V.linear_read(scans[:300], value[:300], scans[300:], value[300:])
        bad = V.linear_read(scans[:300], value[:300], scans[300:], rng.standard_normal((100, 2)))
        self.assertTrue((good > 0.9).all())
        self.assertTrue((bad < 0.1).all())

    def test_a_file_is_read_whole_in_one_pass(self):
        import hashlib

        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as folder:
            scans = rng.standard_normal((130, 8, 8, 8)).astype(np.float16)
            path = f"{folder}/train_flair.npy"
            np.save(path, scans)
            name, shape, finite, sha, small = V.read_file(path)
            self.assertEqual((name, shape, finite), (path, scans.shape, True))
            self.assertEqual(sha, hashlib.sha256(Path(path).read_bytes()).hexdigest())
            want = scans.astype(np.float32).reshape(130, 2, 4, 2, 4, 2, 4).mean((2, 4, 6)).reshape(130, 8)
            np.testing.assert_allclose(small, want, atol=1e-6)
            scans[129, 7, 7, 7] = np.nan  # the last voxel of the last person
            np.save(path, scans)
            self.assertFalse(V.read_file(path)[2])
            values = f"{folder}/train_vox.npy"
            np.save(values, np.arange(7, dtype=np.float32))
            self.assertEqual(V.read_file(values)[1:3] + V.read_file(values)[4:], ((7,), True, None))

    def test_ready_is_written_only_on_a_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(V.report(Path(folder), [], ["x"]))
            self.assertFalse(Path(folder, "READY321.json").exists())
            self.assertFalse(V.report(Path(folder), [], [], {"a": "b"}))
            self.assertEqual(json.loads(Path(folder, "READY321.json").read_text())["sha256"], {"a": "b"})


if __name__ == "__main__":
    unittest.main()
