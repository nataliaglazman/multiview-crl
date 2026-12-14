"""Tests for stage 167's additions to stage 166's parcel trainer (rules in HANDOFF section 6, written 9 Dec about
10:40): each parcel's neighbourhoods come from its own block alone (both views), exactly as the recipe's
nearest_neighbours would give on that block; each parcel's sampler draws an anchor and distinct members of that
anchor's pool, replays from its seed and differs between parcels; the spread is stage 166's formula; the flags refuse
what they do not support. Stage 166's own tests run against this copy as well (see run_tests.sh).
"""

import unittest

import numpy as np

import data.cluster_batches as cb
import parcel_warm as P

UNITS, PARCELS, N = 8, 3, 120


def toy_code(seed=0):
    """Two views' codes (N, PARCELS * UNITS): parcel 1's block holds a strong cluster structure, the others noise."""
    rng = np.random.default_rng(seed)
    code = [rng.normal(size=(N, PARCELS * UNITS)) for _ in range(2)]
    groups = np.repeat(np.arange(4), N // 4)
    for v in range(2):
        code[v][:, UNITS : 2 * UNITS] += 6.0 * groups[:, None]
    return code, groups


class Neighbours(unittest.TestCase):
    def test_each_parcel_uses_its_own_block(self):
        code, groups = toy_code()
        names = [f"g{i:02d}" for i in range(PARCELS)]
        got = P.parcel_neighbours(code, names, UNITS, 9)
        self.assertEqual(len(got), PARCELS)
        for i in range(PARCELS):
            block = np.concatenate([code[v][:, i * UNITS : (i + 1) * UNITS] for v in range(2)], 1)
            np.testing.assert_array_equal(got[i], cb.nearest_neighbours(block, 9))
        # parcel 1's neighbours share its cluster; the noise parcels' mostly do not
        same = lambda nb: float((groups[nb] == groups[:, None]).mean())  # noqa: E731
        self.assertEqual(same(got[1]), 1.0)
        self.assertLess(same(got[0]), 0.6)
        self.assertLess(same(got[2]), 0.6)

    def test_whole_code_is_not_what_a_parcel_uses(self):
        code, _ = toy_code(1)
        names = [f"g{i:02d}" for i in range(PARCELS)]
        whole = cb.nearest_neighbours(np.concatenate(code, 1), 9)
        got = P.parcel_neighbours(code, names, UNITS, 9)
        self.assertFalse(np.array_equal(got[0], whole))


class Samplers(unittest.TestCase):
    def setUp(self):
        code, _ = toy_code(2)
        self.names = [f"g{i:02d}" for i in range(PARCELS)]
        self.nb = P.parcel_neighbours(code, self.names, UNITS, 31)

    def test_batches_come_from_the_parcels_own_pools(self):
        samplers = P.parcel_samplers(self.nb, 32, 10166, 1)
        for i, s in enumerate(samplers):
            for k, batch in zip(range(10), s):
                self.assertEqual(len(batch), 32)
                self.assertEqual(len(set(batch)), 32)
                anchor = batch[0]
                self.assertTrue(set(batch[1:]) <= set(self.nb[i][anchor].tolist()))

    def test_replay_and_distinct_parcels(self):
        first = [list(zip(range(5), s)) for s in P.parcel_samplers(self.nb, 32, 10166, 501)]
        again = [list(zip(range(5), s)) for s in P.parcel_samplers(self.nb, 32, 10166, 501)]
        self.assertEqual(first, again)
        later = [list(zip(range(5), s)) for s in P.parcel_samplers(self.nb, 32, 10166, 1001)]
        self.assertNotEqual(first, later)
        # the same pools under different parcel indices draw different anchors
        same_pool = P.parcel_samplers([self.nb[0], self.nb[0]], 32, 10166, 1)
        a, b = (next(iter(s)) for s in same_pool)
        self.assertNotEqual(a, b)


class Spread(unittest.TestCase):
    def test_spread_is_stage_166s_formula(self):
        rng = np.random.default_rng(3)
        values = rng.normal(size=(N, 2))
        nb = cb.nearest_neighbours(values, 9)
        self.assertEqual(P.spread(values, nb), round(float((values[nb].std(1) / values.std(0)).mean()), 3))
        self.assertLess(P.spread(values, nb), 0.5)


class DeviceImages(unittest.TestCase):
    def test_device_bank_reads_what_the_bank_reads(self):
        import tempfile

        warm = P.C.load_warm()
        rng = np.random.default_rng(4)
        with tempfile.TemporaryDirectory() as root:
            n = 70  # more than one chunk of 64, and not a multiple of it
            for key in ("t1_04", "flair"):
                np.save(f"{root}/train_{key}.npy", rng.normal(size=(n, 6, 6, 6)).astype(np.float32))
                np.save(f"{root}/train_{key}_res.npy", rng.normal(size=(n, 6, 6, 6)).astype(np.float16))
            np.save(f"{root}/train_vox.npy", rng.normal(size=n))
            np.save(f"{root}/train_zc.npy", rng.normal(size=(n, 9)))
            bank = warm.Bank(root, "train", "t1_04", residual=True)
            held = P.DeviceBank(bank, "cpu")
            self.assertEqual(len(held), n)
            for idx in (rng.choice(n, 32, replace=False), np.arange(5), np.array([69, 0, 64, 63, 3])):
                expected = bank.images(idx, "cpu")
                got = held.images(idx, "cpu")
                self.assertEqual(got.dtype, expected.dtype)
                self.assertTrue(P.torch.equal(got, expected))


class Flags(unittest.TestCase):
    def test_parcel_batches_refuse_real_banks(self):
        with self.assertRaises(SystemExit):
            P.main(["bank", "out", "cold", "10", "5", "--seed", "1", "--parcels", "x", "--real", "--parcel-batches",
                    "--device", "cpu"])

    def test_checkpoint_is_for_trained_exports(self):
        with self.assertRaises(SystemExit):
            P.export("run", "out.npz", untrained=True, device="cpu", checkpoint="model_20000.pt")


if __name__ == "__main__":
    unittest.main()
