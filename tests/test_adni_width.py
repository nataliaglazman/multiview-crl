"""adni_width.py (stage 90): readings, rules, the subsample, and the cross-seed score and charts on toy codes.

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
    python -m unittest tests.test_adni_width
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import adni_width as AW
import chart_check
import numpy as np


def toy(z_train, z_held, seed, keep, units=5, noise=0.02, curved=True):
    """Both views of a code built from the first `keep` latents: (2, n, units) for training and held-out subjects."""
    rng = np.random.default_rng(seed)
    w1, w2 = rng.normal(size=(keep, units)), rng.normal(size=(units, units)) / np.sqrt(units)
    out = []
    for z in (z_train, z_held):
        h = z[:, :keep] @ w1
        h = np.tanh(h) @ w2 if curved else h
        out.append(np.stack([h + noise * rng.normal(size=h.shape) for _ in range(2)]))
    return out[0], out[1]


class Readings(unittest.TestCase):
    def test_stage89_bounds(self):
        b = {5: 0.275, 6: 0.172, 7: 0.033, 8: 0.017}  # fixed c10 s3
        self.assertEqual(AW.band(b), (7, (0.033, 0.172)))
        self.assertTrue(AW.band_contains(AW.band(b)[1]))
        self.assertEqual(AW.knee(b), 7)
        b = {6: 0.273, 7: 0.141, 8: 0.076, 9: 0.022}  # fixed c16 s4: the .10 rule reads 8, the knee 7
        self.assertEqual(AW.rule_width(b), 8)
        self.assertEqual(AW.knee(b), 7)
        self.assertFalse(AW.band_contains(AW.band(b)[1]))
        b = {6: 0.264, 7: 0.077, 8: 0.031, 9: 0.005}  # fixed c12 s4: reads 7, its band misses .05
        self.assertEqual(AW.band(b), (7, (0.077, 0.264)))
        self.assertFalse(AW.band_contains(AW.band(b)[1]))

    def test_no_width_meets_the_bound(self):
        b = {2: 0.5, 3: 0.3, 4: 0.2}
        self.assertEqual(AW.band(b), (4, None))
        self.assertFalse(AW.reading(b, 24)["met"])
        self.assertFalse(AW.reading(b, 24)["sharp"])

    def test_band_edges(self):
        self.assertFalse(AW.band_contains((0.03, 0.15)))  # a threshold of .15 would give the narrower width
        self.assertTrue(AW.band_contains((0.05, 0.151)))
        self.assertTrue(AW.band_contains((0.02, None)))
        self.assertFalse(AW.band_contains((0.051, None)))
        self.assertFalse(AW.band_contains(None))

    def test_knee(self):
        self.assertEqual(AW.knee({2: 0.75, 3: 0.5, 4: 0.25}), 3)  # equal drops: the narrower
        self.assertIsNone(AW.knee({2: 0.5, 4: 0.1}))  # no consecutive widths
        self.assertEqual(AW.knee({2: 0.5, 4: 0.4, 5: 0.1}), 5)

    def test_too_narrow(self):
        self.assertTrue(AW.reading({u: 0.5 if u < 22 else 0.05 for u in range(2, 24)}, 24)["too_narrow"])
        self.assertFalse(AW.reading({u: 0.5 if u < 21 else 0.05 for u in range(2, 24)}, 24)["too_narrow"])


class Rules(unittest.TestCase):
    def test_rule1(self):
        self.assertEqual(AW.rule1(12, 13, False), "works")
        self.assertEqual(AW.rule1(10, 13, False), "run C once more at 13 units")
        self.assertEqual(AW.rule1(12, 11, True), "works after the repeat")
        self.assertEqual(AW.rule1(14, 11, True), "fails")

    def test_rule3(self):
        self.assertEqual(AW.rule3(0.80, 0.84), "works")
        self.assertEqual(AW.rule3(0.76, 0.84), "unresolved")
        self.assertEqual(AW.rule3(0.70, 0.84), "fails")

    def test_rule_a(self):
        self.assertEqual(AW.rule_a([[7, 7, 7, 7]] * 3), "works")
        self.assertEqual(AW.rule_a([[7, 7, 7, 7], [7, 7, 7, 8], [7, 7, 7, 7]]), "unresolved")
        self.assertEqual(AW.rule_a([[7, 7, 7, 7], [7, 8, 8, 7], [7, 7, 7, 7]]), "fails")


class Subjects(unittest.TestCase):
    def test_subsample(self):
        train, test = AW.subsample_rows(0)
        self.assertEqual((len(train), len(test)), (1121, 431))
        self.assertTrue((np.diff(train) > 0).all() and (np.diff(test) > 0).all())
        self.assertTrue(train.max() < 2000 and test.max() < 1000)
        np.testing.assert_array_equal(train, AW.subsample_rows(0)[0])
        self.assertFalse(np.array_equal(train, AW.subsample_rows(1)[0]))

    def test_held_share(self):
        kept = chart_check.HELD
        try:
            AW.set_held(2000)
            self.assertEqual(chart_check.HELD, 400)  # chart_check's own count at full size
            AW.set_held(1121)
            self.assertEqual(chart_check.HELD, 224)
        finally:
            chart_check.HELD = kept

    def test_heldout_is_validation_then_test(self):
        class Export(dict):
            files = ("code_train", "code_val", "code_test")

        d = Export(code_train=np.zeros((2, 4, 3)), code_val=np.ones((2, 2, 3)), code_test=2 * np.ones((2, 3, 3)))
        h = AW.heldout_of(d)
        self.assertEqual(h.shape, (2, 5, 3))
        np.testing.assert_array_equal(h[0, :, 0], [1, 1, 2, 2, 2])


class ChartFiles(unittest.TestCase):
    def write(self, folder, name, charts, kept=20):
        path = Path(folder) / name
        rows = {str(u): {"certificate": {"worst_upper95": b}} for u, b in charts.items()}
        path.write_text(json.dumps({"run": {"shared": {"kept": kept}, "charts": rows}}))
        return path

    def test_widths_from_two_files_merge(self):
        with tempfile.TemporaryDirectory() as folder:
            even = self.write(folder, "even.json", {2: 0.5, 4: 0.08})
            odd = self.write(folder, "odd.json", {3: 0.2, 5: 0.05})
            r = AW.merged([even, odd])
            self.assertEqual(AW.bounds_of(r["run"]["charts"]), {2: 0.5, 3: 0.2, 4: 0.08, 5: 0.05})
            self.assertEqual(AW.rule_width(AW.bounds_of(r["run"]["charts"])), 4)

    def test_overlap_or_disagreement_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            a = self.write(folder, "a.json", {2: 0.5, 4: 0.08})
            with self.assertRaises(SystemExit):
                AW.merged([a, self.write(folder, "b.json", {4: 0.07})])
            with self.assertRaises(SystemExit):
                AW.merged([a, self.write(folder, "c.json", {3: 0.2}, kept=19)])


class ChartCommand(unittest.TestCase):
    """chart(): its report and chart files (code audit, 3 Dec)."""

    def setUp(self):
        self.kept = chart_check.HELD
        rng = np.random.default_rng(0)
        train, held = toy(rng.uniform(-1, 1, (500, 3)), rng.uniform(-1, 1, (200, 3)), 1, 3)
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.ids = {
            "train": [f"t{i:03d}" for i in range(500)],
            "val": [f"v{i:03d}" for i in range(80)],
            "test": [f"s{i:03d}" for i in range(120)],
        }
        self.export = self.folder / "run.npz"
        np.savez(
            self.export,
            code_train=train,
            code_val=held[:, :80],
            code_test=held[:, 80:],
            **{f"ids_{split}": np.asarray(ids) for split, ids in self.ids.items()},
            meta=json.dumps({"step": 20000}),
        )

    def tearDown(self):
        chart_check.HELD = self.kept
        chart_check.UNITS = 8
        self.tmp.cleanup()

    def test_nothing_charted_when_every_width_is_too_wide(self):
        out = self.folder / "fit.json"
        AW.chart(out, self.export, [9, 12], 1, [9, 12])  # stopped at the reading before the audit's fix
        r = json.loads(out.read_text())["run"]
        self.assertEqual((r["charts"], r["unavailable"]), ({}, [9, 12]))
        self.assertFalse((self.folder / "charts").exists())
        self.assertEqual(AW.read([out], None, None, False), {})

    def test_chart_files_carry_their_subjects_and_parent_step(self):
        codes = {2: (np.ones((2, 500, 2)), np.zeros((2, 200, 2)))}
        rows = {2: {"certificate": {"worst_upper95": 0.05, "worst": 0.04, "mean": 0.02}}}
        with mock.patch.object(AW, "chart_widths", return_value=({"kept": 3}, rows, codes)):
            AW.chart(self.folder / "fit.json", self.export, [2, 3], 1, [2])
        c = np.load(self.folder / "charts" / "run_u2.npz")
        np.testing.assert_array_equal(c["ids_train"], self.ids["train"])
        np.testing.assert_array_equal(c["ids_heldout"], self.ids["val"] + self.ids["test"])  # heldout_of's order
        self.assertEqual(json.loads(str(c["meta"])), {"parent": "run", "units": 2, "parent_step": 20000})
        self.assertEqual(json.loads((self.folder / "fit.json").read_text())["run"]["unavailable"], [3])


class ToyCodes(unittest.TestCase):
    def setUp(self):
        self.kept = chart_check.HELD
        rng = np.random.default_rng(0)
        self.z_train, self.z_held = rng.uniform(-1, 1, (500, 3)), rng.uniform(-1, 1, (200, 3))

    def tearDown(self):
        chart_check.HELD = self.kept
        chart_check.UNITS = 8

    def memorized(self):
        """3 latents shared everywhere, plus a fourth unit both views share on training subjects only (independent per
        view on held-out subjects), as a code that memorized its training pairs would. The latents mix orthogonally and
        the memorized unit agrees less in training (r about .92 against .999), so CCA does not rotate it into them."""
        rng = np.random.default_rng(7)
        w = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        shared_train = rng.normal(size=(500, 1))
        noise = np.array([0.02, 0.02, 0.02, 0.3])
        views_train = [
            np.hstack([self.z_train @ w, shared_train]) + noise * rng.normal(size=(500, 4)) for _ in range(2)
        ]
        views_held = [
            np.hstack([self.z_held @ w, rng.normal(size=(200, 1))]) + noise * rng.normal(size=(200, 4))
            for _ in range(2)
        ]
        return np.stack(views_train), np.stack(views_held)

    def test_unseen_keep_test_drops_memorized_directions(self):
        train, held = self.memorized()
        AW.set_held(train.shape[1])
        *_, seen = chart_check.shared_variates(train, held, np.random.default_rng(0))
        u_train, u_test, fit, held_rows, unseen = AW.unseen_variates(train, held, np.random.default_rng(0))
        self.assertEqual(seen["kept"], 4)  # chart_check's test, on held-out training rows, keeps the memorized unit
        self.assertEqual(unseen["kept"], 3)  # judged on unseen subjects it goes
        self.assertEqual(
            sorted(unseen["held_agreement"], reverse=True)[:4], sorted(seen["held_agreement"], reverse=True)
        )
        self.assertEqual((u_train.shape, u_test.shape), ((2, 500, 3), (2, 200, 3)))
        _, _, fit_c, held_c, _ = chart_check.shared_variates(train, held, np.random.default_rng(0))
        np.testing.assert_array_equal(fit, fit_c)  # the same split of the training subjects as chart_check's
        np.testing.assert_array_equal(held_rows, held_c)

    def test_unseen_keep_test_reaches_charts_and_scores(self):
        train, held = self.memorized()
        shared, rows, _ = AW.chart_widths(train, held, [2], 1, "cpu", agree_on="unseen", epochs=50, patience=5)
        self.assertEqual(shared["kept"], 3)
        r = AW.cross_seed({"a": (train, held), "b": toy(self.z_train, self.z_held, 2, 3)}, agree_on="unseen")
        self.assertEqual(r["kept"]["a"], 3)
        import panel_check

        self.assertIs(panel_check.targets_of.__name__, "targets_of")  # restored after the score

    def test_final_scores_the_picks_chart_at_k_plus_one(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "charts").mkdir()
            report = {}
            for label, seed in (("a", 1), ("b", 2), ("c", 3)):
                train, held = toy(self.z_train, self.z_held, seed, 3)
                np.savez(folder / f"{label}.npz", code_train=train, code_val=held[:, :100], code_test=held[:, 100:])
                charts = {str(u): {"certificate": {"worst_upper95": b}} for u, b in ((2, 0.05), (3, 0.02), (4, 0.01))}
                report[label] = {"export": str(folder / f"{label}.npz"), "shared": {"kept": 5}, "charts": charts}
            (folder / "charts.json").write_text(json.dumps(report))
            (folder / "scores.json").write_text(json.dumps({"scores": {"a": 0.7, "b": 0.9, "c": 0.8}}))
            chart_train, chart_held = toy(self.z_train, self.z_held, 2, 3, units=3)  # stands in for b's 3-unit chart
            np.savez(folder / "charts" / "b_u3.npz", code_train=chart_train, code_heldout=chart_held)
            AW.final(folder / "final.json", [folder / "charts.json"], folder / "scores.json")
            r = json.loads((folder / "final.json").read_text())
            self.assertEqual((r["pick"], r["k"], r["units"]), ("b", 2, 3))  # the top score, read at .10, plus one
            self.assertEqual(r["charts"]["b_u3"]["parent"], "b")
            self.assertNotIn("b_u3|b", r["q"])
            self.assertEqual(sorted(k.split("|")[1] for k in r["q"] if k.startswith("b_u3|")), ["a", "c"])
            self.assertTrue(
                np.isfinite(r["charts"]["b_u3"]["score"]) and np.isfinite(r["charts"]["b_u3"]["parent_score"])
            )
            self.assertEqual(r["certificate"], {"worst_upper95": 0.02})  # the pick's own 3-unit certificate

    def test_incomplete_code_scores_lowest_and_its_chart_fails_rule3(self):
        codes = {
            "a": toy(self.z_train, self.z_held, 1, 3),
            "b": toy(self.z_train, self.z_held, 2, 3),
            "c": toy(self.z_train, self.z_held, 3, 2),
        }
        lossy = toy(self.z_train, self.z_held, 4, 2)  # stands in for a chart of a that dropped a latent
        r = AW.cross_seed(codes, {"a_u2": (*lossy, "a")})
        self.assertLess(r["scores"]["c"], min(r["scores"]["a"], r["scores"]["b"]) - 0.2)
        c = r["charts"]["a_u2"]
        self.assertEqual(c["parent_score"], r["scores"]["a"])
        self.assertEqual(AW.rule3(c["score"], c["parent_score"]), "fails")
        self.assertNotIn("a_u2|a", r["q"])  # a chart is never scored against its own parent

    def test_charts_below_the_shared_width_only(self):
        train, held = toy(self.z_train, self.z_held, 5, 3)  # 3 latents, curved into 5 units
        shared, rows, codes = AW.chart_widths(
            train, held, [2, 3, 9], 1, "cpu", cert_rows=np.arange(150), epochs=300, patience=30
        )
        self.assertGreaterEqual(shared["kept"], 4)
        self.assertEqual(sorted(rows), [2, 3])  # 9 units is wider than the shared part: skipped
        bounds = AW.bounds_of(rows)
        self.assertGreater(bounds[2], bounds[3])  # dropping a latent costs more than dropping a curve
        self.assertEqual(codes[3][0].shape, (2, 500, 3))
        self.assertEqual(codes[3][1].shape, (2, 200, 3))  # every held-out row, not just the certificate's


if __name__ == "__main__":
    unittest.main()
