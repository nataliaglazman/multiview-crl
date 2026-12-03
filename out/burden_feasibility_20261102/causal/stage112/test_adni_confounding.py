"""Tests for stage 112's adni_confounding.py (toy data only).

    PYTHONPATH=out/burden_feasibility_20261102/stage90:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        python -m unittest out/burden_feasibility_20261102/causal/stage112/test_adni_confounding.py
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adni_confounding as C  # noqa: E402


class Covariates(unittest.TestCase):
    def test_age_at_scan_sex_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with open(tmp / "t.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["subject", "t1_date"])
                w.writeheader()
                w.writerows([{"subject": "002_S_0001", "t1_date": "2012-01-01"},
                             {"subject": "002_S_0002", "t1_date": "2012-01-01"},
                             {"subject": "002_S_0003", "t1_date": ""}])
            with open(tmp / "m.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["PTID", "VISCODE", "EXAMDATE", "AGE", "PTGENDER", "PTEDUCAT",
                                                  "APOE4"])
                w.writeheader()
                w.writerows([{"PTID": "002_S_0001", "VISCODE": "bl", "EXAMDATE": "2010-01-01", "AGE": "70",
                              "PTGENDER": "Female", "PTEDUCAT": "16", "APOE4": "1"},
                             {"PTID": "002_S_0001", "VISCODE": "m12", "EXAMDATE": "2011-01-01", "AGE": "70",
                              "PTGENDER": "Female", "PTEDUCAT": "16", "APOE4": "1"},
                             {"PTID": "002_S_0002", "VISCODE": "bl", "EXAMDATE": "2010-01-01", "AGE": "65",
                              "PTGENDER": "Male", "PTEDUCAT": "12", "APOE4": ""},
                             {"PTID": "002_S_0003", "VISCODE": "bl", "EXAMDATE": "1/1/2010", "AGE": "80",
                              "PTGENDER": "Male", "PTEDUCAT": "12", "APOE4": "0"}])
            cov = C.covariates(tmp / "m.csv", tmp / "t.csv")
        self.assertEqual(list(cov), ["002_S_0001"])  # no APOE4 for 0002; no T1 date for 0003
        np.testing.assert_allclose(cov["002_S_0001"], [70 + 730 / 365.25, 0.0, 16.0, 1.0])

    def test_dates(self):
        self.assertEqual(C.parse_date("3/7/2011"), C.parse_date("2011-03-07"))

    def test_newer_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with open(tmp / "t.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["subject", "t1_date"])
                w.writeheader()
                w.writerows([{"subject": s, "t1_date": "2020-03-15"} for s in ("941_S_0001", "941_S_0002", "941_S_0003")])
            with open(tmp / "d.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["PTID", "PTGENDER", "PTDOB", "PTEDUCAT"])
                w.writeheader()
                w.writerows([{"PTID": "941_S_0001", "PTGENDER": "2", "PTDOB": "03/1950", "PTEDUCAT": "14"},
                             {"PTID": "941_S_0001", "PTGENDER": "-4", "PTDOB": "", "PTEDUCAT": "-4"},  # kept: earlier
                             {"PTID": "941_S_0002", "PTGENDER": "1", "PTDOB": "07/1945", "PTEDUCAT": "18"},
                             {"PTID": "941_S_0003", "PTGENDER": "1", "PTDOB": "07/1945", "PTEDUCAT": "12"}])
            with open(tmp / "a.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["PTID", "GENOTYPE"])
                w.writeheader()
                w.writerows([{"PTID": "941_S_0001", "GENOTYPE": "3/4"}, {"PTID": "941_S_0002", "GENOTYPE": "4/4"}])
            cov = C.covariates_tables(tmp / "d.csv", tmp / "a.csv", tmp / "t.csv")
        self.assertEqual(sorted(cov), ["941_S_0001", "941_S_0002"])  # no genotype for 0003
        np.testing.assert_allclose(cov["941_S_0001"], [(C.date(2020, 3, 15) - C.date(1950, 3, 15)).days / 365.25,
                                                       0.0, 14.0, 1.0])
        np.testing.assert_allclose(cov["941_S_0002"][1:], [1.0, 18.0, 2.0])


class OracleScale(unittest.TestCase):
    """Stage 112's design failure: anchors in their own units, on estimate_ate's one common image scale, hid every
    anchor but the largest. 112b standardizes them."""

    def test_standardized_anchors_remove_the_confounding(self):
        rng = np.random.default_rng(4)
        n = 2000
        z = rng.normal(size=(n, 6)) * np.array([1e5, 1e4, 1.0, 1e3, 0.1, 1.0])
        w = rng.normal(size=(n, 4))
        removed = {}
        for label, block in (("raw", z), ("fixed", C.adjustment_sets({}, None, None, "heldout", z)["anchors"])):
            bias = {}
            for key, x in (("W", w), (label, np.column_stack([w, block]))):
                errors = []
                for seed in range(4):
                    image, cov = C.scores("G", seed, z, None, w)
                    t, y = C.simulate(image, cov, seed)
                    e = C.estimate_ate(t, y, x, C.make_folds(t, 5, seed), learner="linear", seed=seed, tabular_width=4)
                    errors.append(e["ate"] - C.EFFECT)
                bias[key] = np.mean(errors)
            removed[label] = 1 - bias[label] / bias["W"]
        self.assertGreater(removed["fixed"], 0.85)
        self.assertLess(removed["raw"], 0.6)


class Simulation(unittest.TestCase):
    def test_seeded_and_bounded(self):
        rng = np.random.default_rng(0)
        image, cov = rng.normal(size=500), rng.normal(size=500)
        a = C.simulate(image, cov, 3)
        b = C.simulate(image, cov, 3)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
        self.assertFalse(np.array_equal(a[0], C.simulate(image, cov, 4)[0]))

    def test_oracle_adjustment_recovers_the_effect(self):
        rng = np.random.default_rng(1)
        n = 3000
        z, w = rng.normal(size=(n, 6)), rng.normal(size=(n, 4))
        image, cov = C.scores("G", 0, z, None, w)
        t, y = C.simulate(image, cov, 0)
        naive = y[t == 1].mean() - y[t == 0].mean()
        self.assertGreater(naive - C.EFFECT, 0.3)  # positive confounding
        folds = C.make_folds(t, 5, 0)
        e = C.estimate_ate(t, y, np.column_stack([w, z]), folds, learner="linear", seed=0, tabular_width=4)
        self.assertLess(abs(e["ate"] - C.EFFECT), 0.15)

    def test_signs_shared_by_tasks(self):
        rng = np.random.default_rng(2)
        z, u, w = rng.normal(size=(50, 6)), rng.normal(size=(50, 5)), rng.normal(size=(50, 4))
        np.testing.assert_allclose(C.scores("G", 5, z, u, w)[1], C.scores("O:wmh", 5, z, u, w)[1])
        np.testing.assert_allclose(C.scores("O:wmh", 5, z, u, w)[0], C.standardize(u[:, 4]))


class OwnParts(unittest.TestCase):
    def test_residual_is_specific(self):
        rng = np.random.default_rng(3)
        n = 400
        w = rng.normal(size=(n, 4))
        icv = rng.normal(size=n)
        own = rng.normal(size=(n, 5))
        z = np.column_stack([icv, 0.7 * icv[:, None] + 0.5 * w[:, :1] + own])
        u, share = C.own_parts(z, w)
        for j in range(5):
            self.assertGreater(np.corrcoef(u[:, j], own[:, j])[0, 1], 0.8)
            self.assertLess(abs(np.corrcoef(u[:, j], icv)[0, 1]), 0.15)
        self.assertTrue(all(0.3 < s < 1.0 for s in share))


def fake_report(code, twin, chart, oracle=0.95):
    cells = {}
    for task in C.TASKS:
        row = {"W": {"bias": 0.5, "removed": 0.0}, "anchors": {"bias": 0.02, "removed": oracle}}
        for units in C.RULED:
            for view in ("T1", "FLAIR"):
                for kind, value in (("code", code), ("twin", twin), ("chart", chart)):
                    v = value(task, units, view) if callable(value) else value
                    row[f"{units}/{kind}/{view}"] = {"bias": 0.5 * (1 - v), "removed": v}
        cells[task] = row
    return {"effects": {"heldout": {"rbf": cells}}}


class Rules(unittest.TestCase):
    def test_works(self):
        r = C.rules(fake_report(0.8, 0.4, 0.78))
        self.assertEqual((r["E1"]["verdict"], r["E2"]["verdict"], r["E3"]["verdict"]), ("works", "works", "works"))
        self.assertEqual((r["E1"]["cells"], r["E2"]["cells"], r["E3"]["cells"]), (4, 20, 24))

    def test_fails(self):
        r = C.rules(fake_report(0.45, 0.4, 0.3))
        self.assertEqual((r["E1"]["verdict"], r["E2"]["verdict"], r["E3"]["verdict"]), ("fails", "fails", "fails"))

    def test_unresolved_and_scaling(self):
        def code(task, units, view):  # E1: 3 of 4; E2: thickness, wmh and brain in T1 miss (10 of 20 pass)
            if task == "G":
                return 0.45 if (units, view) == (16, "T1") else 0.8
            return 0.45 if task in ("O:thickness", "O:wmh") or (task == "O:brain" and view == "T1") else 0.8

        r = C.rules(fake_report(code, 0.4, lambda t, u, v: code(t, u, v) - 0.07))
        self.assertEqual(r["E1"]["verdict"], "unresolved")
        self.assertEqual((r["E2"]["passes"], r["E2"]["verdict"]), (10, "fails"))
        self.assertEqual(r["E3"]["verdict"], "unresolved")

    def test_uncalibrated_task_left_out(self):
        report = fake_report(0.8, 0.4, 0.78)
        report["effects"]["heldout"]["rbf"]["O:thickness"]["anchors"]["removed"] = 0.6
        r = C.rules(report)
        self.assertEqual(r["uncalibrated"], ["O:thickness"])
        self.assertEqual((r["E2"]["cells"], r["E3"]["cells"]), (16, 20))
        report["effects"]["heldout"]["rbf"]["G"]["anchors"]["removed"] = 0.6
        self.assertTrue(C.rules(report)["E1"]["verdict"].startswith("unreadable"))


if __name__ == "__main__":
    unittest.main()
