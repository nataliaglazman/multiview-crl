"""Stage 319: the wrapper's pairs on made-up scans (S319_STANDIN, from standin319.py), and what it refuses."""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage301"), str(HERE.parents[1])]
import pair319 as P  # noqa: E402
import warm  # noqa: E402

ROOT = Path(os.environ["S319_STANDIN"])
BANK, TWO = str(ROOT / "bank"), ROOT / "visits"
TRAIN = set(np.load(ROOT / "bank" / "train_ids.npy").astype(str))


def make(arm):
    visits = P.Visits(TWO, BANK)
    return visits, P.visit_bank(warm.Bank, visits, arm)


def main(bank, indices):  # the wrapper recognises the trainer's step by its caller's name
    return bank.images(indices, "cpu")


class Pairs(unittest.TestCase):
    def raw(self, visits, bank, person, visit, view):
        return np.asarray(visits.arrays[visit, view][bank.people[person]], np.float32)

    def test_a_training_batch_pairs_the_right_visits(self):
        for arm in P.ARMS:
            visits, cls = make(arm)
            bank = cls(BANK, "train", "t1", None, False, real=True)
            kept = int(visits.keep[[p in TRAIN for p in visits.subjects]].sum())
            self.assertEqual((len(bank), kept), (45, 45))  # 50 training people have two visits; five do not line up
            self.assertTrue(visits.keep[bank.people].all())
            np.random.seed(5)
            rows = np.random.default_rng(1).permutation(45)[:32]
            state = np.random.get_state()
            x = main(bank, rows).numpy()
            np.random.set_state(state)
            first = np.random.randint(0, 2, 32)
            self.assertEqual(set(first), {0, 1})
            for j, k in enumerate(rows):
                a, b = first[j], first[j] if arm == "S" else 1 - first[j]
                np.testing.assert_array_equal(x[j, 0], self.raw(visits, bank, k, a, "t1"))
                np.testing.assert_array_equal(x[32 + j, 0], self.raw(visits, bank, k, b, "flair"))

    def test_both_arms_draw_the_same_visits(self):
        t1 = []
        for arm in P.ARMS:
            _, cls = make(arm)
            np.random.seed(7)
            t1.append(main(cls(BANK, "train", "t1", None, False, real=True), np.arange(32))[:32])
        self.assertTrue(torch.equal(*t1))

    def test_readings_are_fixed_and_draw_nothing(self):
        for arm in P.ARMS:
            visits, cls = make(arm)
            state = np.random.get_state()[1].copy()
            train = cls(BANK, "train", "t1", None, False, real=True)
            x = train.images(np.arange(45), "cpu").numpy()  # neighbour lists: both scans of the first visit
            for k in range(45):
                np.testing.assert_array_equal(x[k, 0], self.raw(visits, train, k, 0, "t1"))
                np.testing.assert_array_equal(x[45 + k, 0], self.raw(visits, train, k, 0, "flair"))
            seen = cls(BANK, "train", "t1", 40, False, real=True)
            val = cls(BANK, "val", "t1", 1000, False, real=True)
            self.assertEqual((len(seen), len(val)), (40, 2 * len(visits.split["val"])))
            self.assertTrue(visits.keep[val.people].all() and 64 <= len(val) < 80)
            for bank, orders in ((seen, (0,)), (val, (0, 1))):
                x = bank.images(np.arange(len(bank)), "cpu").numpy()
                for j, (k, first) in enumerate(bank.table):
                    self.assertIn(first, orders)
                    b = first if arm == "S" else 1 - first
                    np.testing.assert_array_equal(x[j, 0], self.raw(visits, bank, k, first, "t1"))
                    np.testing.assert_array_equal(x[len(bank) + j, 0], self.raw(visits, bank, k, b, "flair"))
            np.testing.assert_array_equal(np.random.get_state()[1], state)

    def test_no_held_out_batch_repeats_a_person(self):
        _, cls = make("F")
        val = cls(BANK, "val", "t1", None, False, real=True)
        for start in range(0, len(val) - 31, 32):
            self.assertEqual(len(set(val.visit_pairs(np.arange(start, start + 32))[0])), 32)

    def test_the_gate_passes_and_sees_a_swapped_arm(self):
        for arm, other in (("S", "F"), ("F", "S")):
            visits, cls = make(arm)
            self.assertGreater(P.check(cls, visits, arm, BANK, "cpu"), 0)
            with self.assertRaises(SystemExit):
                P.check(cls, visits, other, BANK, "cpu")

    def test_refusals(self):
        visits, cls = make("S")
        bank = cls(BANK, "train", "t1", None, False, real=True)
        with self.assertRaises(SystemExit):  # a person twice in a training batch
            main(bank, np.array([3, 4, 3]))
        with self.assertRaises(SystemExit):
            cls(BANK, "train", "t1", None, True, real=True)
        with self.assertRaises(SystemExit):
            P.visit_bank(warm.Bank, visits, "X")
        with self.assertRaises(SystemExit):  # a run named for the other arm
            P.train("F", TWO, [BANK, "runs/adni_visits_S_x_s42", "cold", "1", "1", "--real", "--cut-residual", "--seed", "42"])
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(TWO, f"{tmp}/visits")
            done = np.load(f"{tmp}/visits/done.npy")
            done[2, 1, 0] = False
            np.save(f"{tmp}/visits/done.npy", done)
            with self.assertRaises(SystemExit):  # an unfinished bank
                P.Visits(f"{tmp}/visits", BANK)


if __name__ == "__main__":
    unittest.main()
