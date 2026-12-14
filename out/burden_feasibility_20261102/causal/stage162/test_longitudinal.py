"""Tests for stage 162's longitudinal step 0 (causal/stage162/longitudinal.py). No bank, model or GPU is needed.

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        python -m unittest out/burden_feasibility_20261102/causal/stage162/test_longitudinal.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import longitudinal as L  # noqa: E402

SD = np.array([1.0, 0.77, 0.76, 0.75, 0.49, 1.0, 0.49])


def scm():
    import own_variation

    return own_variation.scm_settings()


def sample(scm_, scale, nonlinearity, rng):
    """The SCM's own sampler (eval.synthetic.synthetic_dataset.sample_content_from_scm) in numpy."""
    z = np.zeros(9)
    noise = rng.standard_normal(9)
    for d in range(9):
        pa = scm_["parents"][d]
        if not pa:
            z[d] = noise[d]
        else:
            w = np.asarray(scm_["weights"][d], dtype=np.float64)
            z[d] = L.mechanism(float(z[pa] @ w), nonlinearity) + scale * noise[d]
    return z


class Draws(unittest.TestCase):
    def test_draws_repeat_and_deltas_do_not_depend_on_the_style_length(self):
        a = L.subject_draws(7, 3, SD)
        b = L.subject_draws(7, 5, SD)
        np.testing.assert_array_equal(a[2], b[2])
        np.testing.assert_array_equal(a[3], b[3])
        np.testing.assert_array_equal(a[0], L.subject_draws(7, 3, SD)[0])
        self.assertEqual(a[1], L.NOISE_BASE + 7)
        self.assertFalse(np.array_equal(a[3], L.subject_draws(8, 3, SD)[3]))

    def test_deltas_are_truncated_scaled_and_zero_off_the_factors(self):
        eps = np.stack([L.subject_draws(i, 3, SD)[2] for i in range(2000)])
        delta = np.stack([L.subject_draws(i, 3, SD)[3] for i in range(2000)])
        self.assertLessEqual(np.abs(eps).max(), L.TRUNCATE)
        np.testing.assert_allclose(delta[:, L.COLUMNS], L.DELTA_SD * SD * eps)
        np.testing.assert_array_equal(delta[:, [3, 4]], 0)
        np.testing.assert_allclose(eps.std(0), 0.88, atol=0.05)  # N(0, 1) truncated at 2: SD .88
        self.assertLess(np.abs(np.corrcoef(eps.T) - np.eye(7)).max(), 0.08)


class Arms(unittest.TestCase):
    def setUp(self):
        self.scm, self.scale, self.nonlinearity = scm()
        self.z = sample(self.scm, self.scale, self.nonlinearity, np.random.default_rng(0))
        self.delta = L.subject_draws(3, 3, SD)[3]

    def test_rescan_keeps_and_own_part_arm_adds(self):
        np.testing.assert_array_equal(L.arm_latents(self.z, self.delta, "R", self.scm, self.nonlinearity), self.z)
        np.testing.assert_allclose(L.arm_latents(self.z, self.delta, "I", self.scm, self.nonlinearity),
                                   self.z + self.delta)

    def test_propagated_arm_without_a_move_is_the_subject(self):
        out = L.arm_latents(self.z, np.zeros(9), "P", self.scm, self.nonlinearity)
        np.testing.assert_allclose(out, self.z, atol=1e-12)

    def test_propagated_arm_keeps_every_own_term_plus_its_delta(self):
        out = L.arm_latents(self.z, self.delta, "P", self.scm, self.nonlinearity)
        for d in range(9):
            pa = self.scm["parents"][d]
            if not pa:
                self.assertAlmostEqual(out[d], self.z[d] + self.delta[d])
                continue
            w = np.asarray(self.scm["weights"][d], dtype=np.float64)
            old = self.z[d] - L.mechanism(float(self.z[pa] @ w), self.nonlinearity)
            new = out[d] - L.mechanism(float(out[pa] @ w), self.nonlinearity)
            self.assertAlmostEqual(new, old + self.delta[d])

    def test_moving_a_root_moves_its_children_only_in_the_propagated_arm(self):
        delta = np.zeros(9)
        delta[0] = 0.5  # brain
        i = L.arm_latents(self.z, delta, "I", self.scm, self.nonlinearity)
        p = L.arm_latents(self.z, delta, "P", self.scm, self.nonlinearity)
        self.assertEqual(i[1], self.z[1])
        self.assertNotEqual(p[1], self.z[1])  # ventricle, brain's child
        self.assertEqual(p[7], self.z[7])  # lr has no parent


class Checks(unittest.TestCase):
    def test_float16_tolerance(self):
        stored = np.array([0.3, 1.7, -2.2, 0.0], dtype=np.float16)
        step = np.spacing(np.abs(stored)).astype(np.float32)
        self.assertTrue(L.within_f16(stored.astype(np.float32), stored))
        self.assertTrue(L.within_f16(stored.astype(np.float32) + step, stored))
        self.assertFalse(L.within_f16(stored.astype(np.float32) + 3 * step, stored))

    def test_seed_collisions(self):
        self.assertFalse(L.seeds_collide([L.NOISE_BASE + i for i in range(5)], [42 * 1000003 + i for i in range(5)]))
        self.assertTrue(L.seeds_collide([10], [10]))


def changes_of(rows):
    return {k: {"T1": v, "FLAIR": v} for k, v in rows.items()}


def labels_of(rows):
    out = {}
    for label, (complete, own, raw) in rows.items():
        silent = [[view, L.NAMES[k]] for view in ("T1", "FLAIR") for k in L.CHILDREN
                  if own[k] < L.OWN_LOST and raw[k] >= L.RAW_READ]
        out[label] = {"complete": complete, "silent": silent, "T1": {"own_r2": own, "raw_r2": raw},
                      "FLAIR": {"own_r2": own, "raw_r2": raw}}
    return out


class Rules(unittest.TestCase):
    def test_l0(self):
        renders = {"R": {"subjects": 10, "replay_ok": 10, "dropped_share": 0.0},
                   "I": {"subjects": 10, "dropped_share": 0.02}, "P": {"subjects": 10, "dropped_share": 0.0}}
        top1 = {f"c{i}": {"same_visit": 0.5, "t1_rescan_vs_flair1": 0.5 + 0.004 * (i % 3 - 1),
                          "flair_rescan_vs_t11": 0.5} for i in range(9)}
        self.assertTrue(L.rule_l0(renders, top1)["passes"])
        renders["R"]["replay_ok"] = 9
        self.assertFalse(L.rule_l0(renders, top1)["passes"])
        renders["R"]["replay_ok"] = 10
        renders["I"]["dropped_share"] = 0.04
        self.assertFalse(L.rule_l0(renders, top1)["passes"])
        renders["I"]["dropped_share"] = 0.0
        for i in range(4):
            top1[f"c{i}"]["flair_rescan_vs_t11"] = 0.6
        self.assertFalse(L.rule_l0(renders, top1)["c_retrieval"])

    def test_l1_l2_l3(self):
        full = [0.9] * 7
        lost = [0.9, 0.9, 0.1, 0.9, 0.9, 0.9, 0.9]  # burden's own part lost
        raw = [0.95] * 7
        rows, change = {}, {}
        rng = np.random.default_rng(1)
        for s in range(5):
            rows[f"c10_s{s}"] = (True, full, list(0.8 + 0.15 * rng.random(7)))  # raw R2 unrelated to the change
            change[f"c10_s{s}"] = [0.7] * 7
            rows[f"m8_s{s}"] = (False, lost, list(0.8 + 0.15 * rng.random(7)))
            change[f"m8_s{s}"] = [0.7, 0.7, 0.05, 0.7, 0.7, 0.7, 0.7]
        rows["twin_c10_s66"] = (False, [0.1] * 7, [0.2] * 7)
        change["twin_c10_s66"] = [0.0] * 7
        labels_, changes = labels_of(rows), changes_of(change)
        l1 = L.rule_l1(labels_, changes)
        self.assertEqual(l1["verdict"], "works")
        l2 = L.rule_l2(labels_, changes)
        self.assertEqual(len(l2["cases"]), 10)  # five codes, two views, burden
        self.assertEqual(l2["verdict"], "works")
        l3 = L.rule_l3(labels_, changes, draws=200)
        self.assertEqual(l3["verdict"], "works")
        change.update({f"m8_s{s}": [0.7] * 7 for s in range(5)})
        self.assertEqual(L.rule_l2(labels_, changes_of(change))["verdict"], "fails")

    def test_l2_needs_five_silent_losses(self):
        rows = {"c10_s1": (True, [0.9] * 7, [0.95] * 7), "m8_s1": (False, [0.9, 0.9, 0.1, 0.9, 0.9, 0.9, 0.9],
                                                                   [0.95] * 7)}
        self.assertTrue(L.rule_l2(labels_of(rows), changes_of({"c10_s1": [0.7] * 7, "m8_s1": [0.0] * 7}))
                        ["verdict"].startswith("unresolved"))


class ToyReadout(unittest.TestCase):
    """The readout the rules use, on a toy: a code without burden's own part reads burden at one time point from its
    cause, and misses burden's own change between visits."""

    def test_a_code_without_the_own_part_misses_the_change(self):
        rng = np.random.default_rng(0)
        n = 400

        def factors(n_):
            v = rng.standard_normal(n_)
            own = rng.standard_normal(n_)
            return v, 0.8 * v + 0.6 * own, own

        v_tr, b_tr, _ = factors(n)
        v1, b1, _ = factors(n)
        dv, db = 0.5 * rng.standard_normal(n), 0.5 * rng.standard_normal(n)
        v2, b2 = v1 + dv, b1 + db
        target_tr = np.column_stack([v_tr, b_tr])

        def codes(v, b, complete):
            extra = b if complete else np.tanh(v)
            return np.column_stack([v, extra]) + 0.05 * rng.standard_normal((len(v), 2))

        out = {}
        for complete in (True, False):
            f = L.kernel_search().fit(codes(v_tr, b_tr, complete), target_tr).best_estimator_
            change = f.predict(codes(v2, b2, complete)) - f.predict(codes(v1, b1, complete))
            out[complete] = L.change_r2(change, np.column_stack([dv, db]))
            out[(complete, "false")] = L.ols_r2(change[:, 1], dv)
        self.assertGreater(out[True][1], 0.8)
        self.assertLess(out[False][1], 0.1)
        self.assertGreater(out[False][0], 0.8)
        self.assertGreater(out[(False, "false")], 0.5)  # the lost code reports a burden change when v moves


if __name__ == "__main__":
    unittest.main()
