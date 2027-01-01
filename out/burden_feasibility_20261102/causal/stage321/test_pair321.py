"""Tests of pair321.py on small made-up banks. From the repo root:
PYTHONPATH=out/burden_feasibility_20261102/causal/stage301:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python out/burden_feasibility_20261102/causal/stage321/test_pair321.py
The end-to-end checks against the real trainer are in mock321.sh.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
os.chdir(HERE.parents[3])
sys.path[:0] = [str(HERE.parent / "stage301"), str(HERE)]
import pair321 as P  # noqa: E402
import warm  # noqa: E402

N, EDGE = 80, 6
KEYS = ("t1_04", "t1_04_res", "flair", "flair_res")
MAIN = "out/burden_feasibility_20261102/bank_causal_nofield_fixedpos"
VISITS = Path(os.environ.get("S321_VISITS", "/data/natalia/synthetic_banks/stage321"))


def write_bank(root, seed, zc, splits=("train",)):
    rng = np.random.default_rng(seed)
    Path(root).mkdir(parents=True, exist_ok=True)
    for split in splits:
        for key in KEYS:
            np.save(f"{root}/{split}_{key}.npy", rng.standard_normal((N, EDGE, EDGE, EDGE)).astype(np.float16))
        np.save(f"{root}/{split}_zc.npy", zc.astype(np.float32))
        np.save(f"{root}/{split}_vox.npy", np.arange(N, dtype=np.float32))


class Feeder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.first, cls.second = f"{cls.folder.name}/first", f"{cls.folder.name}/visits/r60"
        rng = np.random.default_rng(1)
        a = rng.standard_normal(N)
        a = (a - a.mean()) / a.std()
        b = rng.standard_normal(N)
        b -= b.mean() + a * (a @ b) / (a @ a)  # exactly uncorrelated with a, so .6 is .6
        cls.z1 = rng.standard_normal((N, 9))
        cls.z1[:, P.LR] = a
        cls.z2 = cls.z1.copy()
        cls.z2[:, P.LR], cls.z2[:, 8] = 0.6 * a + 0.8 * b / b.std(), rng.standard_normal(N)
        write_bank(cls.first, 2, cls.z1, ("train", "test"))
        write_bank(cls.second, 3, cls.z2)
        cls.files = {(v, k): np.load(f"{r}/train_{k}.npy").astype(np.float32)
                     for v, r in enumerate((cls.first, cls.second)) for k in KEYS}
        cls.lists = np.stack([np.delete(rng.permutation(N), 0)[:40] for _ in range(N)])
        for i, row in enumerate(cls.lists):  # nobody is their own neighbour
            row[row == i] = next(p for p in range(N) if p != i and p not in row)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def bank(self, arm, split="train"):
        return P.visit_bank(warm.Bank, self.second, arm)(self.first, split, "t1_04", residual=True)

    def batches(self, count, seed=7, sampler=None):
        sampler = sampler or P.visit_sampler(warm.cb.NeighbourhoodBatchSampler)(self.lists, 32, seed, 0.0)
        out = []
        while len(out) < count:  # as the trainer does: a new pass whenever one ends
            for batch in sampler:
                out.append(np.asarray(batch))
                if len(out) == count:
                    break
        return out

    def test_each_arm_pairs_the_visits_it_should(self):
        for arm in P.ARMS:
            bank = self.bank(arm)
            for batch in self.batches(12):
                person, visit = (batch - N) % N, (batch - N) // N
                x = bank.images(batch, "cpu").numpy()
                self.assertEqual(x.shape, (64, 2, EDGE, EDGE, EDGE))
                for j in range(32):
                    other = visit[j] if arm == "S" else 1 - visit[j]
                    for row, v, key in ((j, visit[j], "t1_04"), (32 + j, other, "flair")):
                        self.assertTrue(np.array_equal(x[row, 0], self.files[v, key][person[j]]))
                        self.assertTrue(np.array_equal(x[row, 1], self.files[v, key + "_res"][person[j]]))

    def test_plain_indices_are_first_visits_in_both_arms(self):
        base = warm.Bank(self.first, "train", "t1_04", residual=True)
        rows = np.random.default_rng(4).permutation(N)[:20]
        for arm in P.ARMS:
            self.assertTrue(np.array_equal(self.bank(arm).images(rows, "cpu"), base.images(rows, "cpu")))

    def test_test_people_are_untouched(self):
        base = warm.Bank(self.first, "test", "t1_04", residual=True)
        bank = self.bank("F", "test")
        self.assertIsNone(bank.visits)
        self.assertTrue(np.array_equal(bank.images(np.arange(9), "cpu"), base.images(np.arange(9), "cpu")))

    def test_batches_are_the_trainers_own(self):
        plain = self.batches(10, sampler=warm.cb.NeighbourhoodBatchSampler(self.lists, 32, 7, 0.0))
        ours = self.batches(10)
        for a, b in zip(plain, ours):
            self.assertTrue(np.array_equal(a, (b - N) % N))
        visits = np.concatenate([(b - N) // N for b in ours])
        self.assertTrue(0.4 < visits.mean() < 0.6)

    def test_a_resume_replays_the_same_visits(self):
        for a, b in zip(self.batches(9), self.batches(9)):
            self.assertTrue(np.array_equal(a, b))
        self.assertFalse(all(np.array_equal(a, b) for a, b in zip(self.batches(9), self.batches(9, seed=8))))

    def test_a_second_visit_equal_to_the_first_gives_the_plain_scans(self):
        base = warm.Bank(self.first, "train", "t1_04", residual=True)
        for arm in P.ARMS:
            bank = P.visit_bank(warm.Bank, self.first, arm)(self.first, "train", "t1_04", residual=True)
            for batch in self.batches(3):
                self.assertTrue(np.array_equal(bank.images(batch, "cpu"), base.images((batch - N) % N, "cpu")))

    def refused(self, text, call, *args, **kwargs):
        with self.assertRaises(SystemExit) as caught:
            call(*args, **kwargs)
        self.assertIn(text, str(caught.exception))

    def test_bad_batches_are_refused(self):
        bank = self.bank("F")
        self.refused("twice", bank.images, np.array([N + 3, 2 * N + 3]), "cpu")
        self.refused("mixes", bank.images, np.array([3, N + 4]), "cpu")
        self.refused("mixes", bank.images, np.array([3 * N + 1, N + 4]), "cpu")
        self.refused("not S or F", P.visit_bank, warm.Bank, self.second, "R")

    def gate(self, arm="F", size="r60", second=None, bank=None, sampler=None):
        second = second or self.second
        bank = bank or P.visit_bank(warm.Bank, second, arm)
        sampler = sampler or P.visit_sampler(warm.cb.NeighbourhoodBatchSampler)
        return P.check(bank, sampler, arm, size, self.first, second, "t1_04")

    def test_gate_2_passes_and_leaves_the_count_at_zero(self):
        for arm in P.ARMS:
            bank = P.visit_bank(warm.Bank, self.second, arm)
            self.assertAlmostEqual(self.gate(arm, bank=bank), 0.6, places=5)
            self.assertEqual(bank.tally["batches"], 0)

    def test_gate_2_refuses_the_other_arm_size_or_people(self):
        self.refused("row", self.gate, "F", bank=P.visit_bank(warm.Bank, self.second, "S"))
        self.refused("row", self.gate, "S", bank=P.visit_bank(warm.Bank, self.second, "F"))
        self.refused("lr correlates", self.gate, size="r90")
        self.refused("two", self.gate, sampler=self.one_visit())
        moved = f"{self.folder.name}/visits/moved"
        z = self.z2.copy()
        z[0, 2] += 0.01
        write_bank(moved, 3, z)
        self.refused("lasting", self.gate, second=moved)

    def one_visit(self):
        class Always(warm.cb.NeighbourhoodBatchSampler):
            def __iter__(self):
                for batch in super().__iter__():
                    yield [N + p for p in batch]

        P_refuse = P.refuse  # the message says both visits; the test looks for one word of it
        self.addCleanup(setattr, P, "refuse", P_refuse)
        P.refuse = lambda why: P_refuse(why.replace("both visits", "two visits"))
        return Always

    def command(self, name="x_visits_F_r60_s1", flags=("--residual", "--code-batches", "20"), arm="F", size="r60"):
        return arm, size, f"{self.folder.name}/visits", [self.first, name, "cold", "4", "4", "--t1key", "t1_04", *flags]

    def test_a_wrong_command_is_refused_before_training(self):
        with mock.patch.object(warm, "main", side_effect=AssertionError("trained")):
            self.refused("not named", P.train, *self.command("x_visits_S_r60_s1"))
            self.refused("not named", P.train, *self.command("x_visits_F_r30_s1"))
            self.refused("needs --residual", P.train, *self.command(flags=("--code-batches", "20")))
            self.refused("needs --code-batches", P.train, *self.command(flags=("--residual",)))
            for flag in P.OTHER_BATCHES:
                self.refused(flag, P.train, *self.command(flags=("--residual", "--code-batches", "20", flag)))
            self.refused("not an arm", P.train, *self.command(arm="R"))
            with mock.patch.object(P, "TRAINER_SHA", "0" * 12):
                self.refused("not stage 301's", P.train, *self.command())


@unittest.skipUnless((VISITS / "READY321.json").exists(), "the second visits are not made yet")
class RealScans(unittest.TestCase):
    """Gate 2 on the bank and the second visits themselves, for the five cells the job trains."""

    def gate(self, arm, size, folder):
        second = f"{VISITS}/{folder}"
        return P.check(P.visit_bank(warm.Bank, second, arm), P.visit_sampler(warm.cb.NeighbourhoodBatchSampler), arm, size,
                       MAIN, second, "t1_04")

    def test_every_cell_passes(self):
        for arm, size in (("S", "r00"), ("F", "r90"), ("F", "r60"), ("F", "r30"), ("F", "r00")):
            self.assertLess(abs(self.gate(arm, size, size) - P.SIZES[size]), P.OFF_TARGET)

    def test_another_sizes_folder_is_refused(self):
        with self.assertRaises(SystemExit) as caught:
            self.gate("F", "r60", "r30")
        self.assertIn("lr correlates", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
