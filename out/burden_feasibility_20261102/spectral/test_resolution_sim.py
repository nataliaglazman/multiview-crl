"""Check S16's tests (HANDOFF section 5, written before any run). From spectral/:

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest test_resolution_sim
"""

import unittest

import torch

import bank_like_sim as B
import resolution_sim as R
import spectral_sim as S


class TestS16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_fresh_draws_differ_between_steps_and_repeat_under_one_seed(self):
        R.set_scale(0.4)
        gs = [S.mixing(len(B.NAMES) + B.STYLE, s) for s in B.MIX_SEEDS]
        gen = torch.Generator().manual_seed(R.FRESH_SEED)
        first, second = R.fresh(32, gen, gs), R.fresh(32, gen, gs)
        self.assertFalse(any(torch.allclose(a, b) for a, b in zip(first, second)))
        again = R.fresh(32, torch.Generator().manual_seed(R.FRESH_SEED), gs)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, again)))
        other = R.fresh(32, torch.Generator().manual_seed(R.FRESH_SEED + 1), gs)
        self.assertFalse(torch.allclose(first[0], other[0]))

    def test_runs_repeat_under_one_seed(self):
        a, b = [], []
        R.run("batch32", 0.4, 3, steps=5, evaluate=False, record=a)
        R.run("batch32", 0.4, 3, steps=5, evaluate=False, record=b)
        self.assertEqual(a, b)

    def test_queue_with_m0_and_an_empty_queue_gives_batch32s_loss(self):
        queue, plain = [], []
        R.run("queue", 0.4, 0, steps=1, momentum=0.0, queue_size=0, evaluate=False, record=queue)
        R.run("batch32", 0.4, 0, steps=1, evaluate=False, record=plain)
        self.assertAlmostEqual(queue[0], plain[0], places=6)
        # with the default momentum the copy equals the encoder at the first step, up to float32 rounding of the blend
        default = []
        R.run("queue", 0.4, 0, steps=1, evaluate=False, record=default)
        self.assertAlmostEqual(default[0], plain[0], delta=1e-5)

    def test_no_queue_holds_the_current_batchs_keys_and_the_queue_fills_to_2047_negatives(self):
        sizes = []

        def watch(step, k, queues):
            for v in range(2):
                if len(queues[v]):
                    self.assertGreater(float(torch.cdist(k[v], queues[v]).min()), 0.0)
            sizes.append((step, len(queues[0]), len(queues[1]), len(k[0]) + len(queues[1]) - 1))

        R.run("queue", 0.4, 0, steps=66, evaluate=False, watch=watch)
        self.assertEqual(sizes[0][1:3], (0, 0))
        self.assertEqual(sizes[1][1:3], (32, 32))
        self.assertEqual(sizes[62][1:3], (1984, 1984))
        self.assertEqual(sizes[63][1:3], (2016, 2016))
        self.assertEqual(sizes[65][1:3], (2016, 2016))
        self.assertEqual(sizes[65][3], 2047)
        self.assertEqual(R.negatives("queue"), 2047)
        self.assertEqual(R.negatives("batch2048"), 2047)
        self.assertEqual(R.negatives("batch32"), 31)

    def test_the_queue_holds_the_newest_keys_in_order(self):
        seen = []

        def watch(step, k, queues):
            seen.append((k[1].clone(), queues[1].clone()))

        R.run("queue", 0.4, 0, steps=4, queue_size=64, evaluate=False, watch=watch)
        k1, k2, q4 = seen[1][0], seen[2][0], seen[3][1]
        self.assertTrue(torch.equal(q4, torch.cat([k1, k2])))

    def test_the_floor_is_every_arms_untrained_network(self):
        untrained = R.run("queue", 0.8, 2, steps=0)
        base = R.floor(0.8, 2)
        self.assertEqual(untrained["kernel_r2_code"], base["kernel_r2_code"])
        self.assertEqual(untrained["test_top1"], base["test_top1"])
        self.assertEqual(R.run("batch2048", 0.8, 2, steps=0)["test_loss_b32"], base["test_loss_b32"])

    def test_s16b_verdicts(self):
        self.assertEqual(R.s16b(1, 5, 5), "negatives decide (works)")
        self.assertEqual(R.s16b(1, 2, 6), "they do not (fails)")
        self.assertTrue(R.s16b(0, 4, 1).startswith("samples or stale keys"))
        self.assertEqual(R.s16b(2, 4, 4), "unresolved")
        self.assertEqual(R.s16b(0, 3, 3), "unresolved")
        self.assertTrue(R.s16b(0, 5, None).startswith("unresolved: the queue failed"))
        self.assertEqual(R.s16b(1, 2, None), "they do not (fails)")


if __name__ == "__main__":
    unittest.main()
