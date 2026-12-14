"""Tests for stage 147's leftover_tests.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage147/test_leftover_tests.py
"""

import csv
import json
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned copies come first
import leftover_tests as L  # noqa: E402


class Linear(unittest.TestCase):
    def test_a_signal_is_found_and_noise_is_not(self):
        rng = np.random.default_rng(0)
        n = 600
        base, l = rng.normal(size=(n, 10)), rng.normal(size=(n, 5))
        y = base[:, 0] + 0.3 * l[:, 1] + rng.normal(size=n)
        r = L.linear_test(y, base, l, perms=400)
        self.assertLess(r["p"], 0.01)
        self.assertGreater(r["partial_r2"], 0.04)
        ps = [L.linear_test(base[:, 0] + rng.normal(size=n), base, l, perms=200, rng=np.random.default_rng(i))["p"]
              for i in range(30)]
        self.assertGreater(np.mean(ps), 0.3)  # uniform-ish under the null
        self.assertGreater(min(ps), 0.0)

    def test_partial_r2_matches_two_regressions(self):
        rng = np.random.default_rng(1)
        n = 300
        base, l = rng.normal(size=(n, 4)), rng.normal(size=(n, 3))
        y = base @ rng.normal(size=4) + l @ rng.normal(size=3) * 0.3 + rng.normal(size=n)

        def rss(x):
            x = np.column_stack([np.ones(n), x])
            return ((y - x @ np.linalg.lstsq(x, y, rcond=None)[0]) ** 2).sum()

        expected = (rss(base) - rss(np.column_stack([base, l]))) / rss(base)
        self.assertAlmostEqual(L.linear_test(y, base, l, perms=10)["partial_r2"], expected, places=10)

    def test_power_and_bh(self):
        rng = np.random.default_rng(2)
        n = 1000
        base, l = rng.normal(size=(n, 10)), rng.normal(size=(n, 5))
        y = base[:, 0] + rng.normal(size=n)
        pw = L.power(y, base, l, levels=(0.005, 0.03), draws=20, perms=100)
        self.assertLess(pw["power"]["0.005"], pw["power"]["0.03"])
        self.assertEqual(pw["mde"], 0.03)
        self.assertEqual([round(q, 4) for q in L.bh([0.01, 0.04, 0.03, 0.5])], [0.04, 0.0533, 0.0533, 0.5])


class Cox(unittest.TestCase):
    def test_the_fit_matches_statsmodels(self):
        from statsmodels.duration.hazard_regression import PHReg

        rng = np.random.default_rng(3)
        n = 300
        x = rng.normal(size=(n, 3))
        t = rng.exponential(1 / np.exp(x @ np.array([0.5, -0.3, 0.0])))
        c = rng.exponential(2.0, size=n)
        time, event = np.round(np.minimum(t, c), 1), (t <= c).astype(float)  # rounding makes ties
        beta, ll = L.cox_fit(time, event, x)
        ref = PHReg(time, x, status=event, ties="breslow").fit()
        np.testing.assert_allclose(beta, ref.params, atol=1e-5)
        self.assertAlmostEqual(ll, ref.llf, places=5)

    def test_the_cox_test(self):
        rng = np.random.default_rng(4)
        n = 250
        cov, l = rng.normal(size=(n, 2)), rng.normal(size=(n, 3))
        t = rng.exponential(1 / np.exp(0.8 * l[:, 0]))
        c = rng.exponential(2.0, size=n)
        r = L.cox_test(np.minimum(t, c), (t <= c).astype(float), cov, l, perms=100)
        self.assertLess(r["p"], 0.05)
        self.assertGreater(r["events"], 50)


class Weighted(unittest.TestCase):
    def test_weights_are_applied(self):
        rng = np.random.default_rng(5)
        n = 400
        cov, l = rng.normal(size=(n, 3)), rng.normal(size=(n, 2))
        w = rng.uniform(0.1, 3, size=n)
        y = cov[:, 0] + 0.4 * l[:, 0] + rng.normal(size=n) / np.sqrt(w)
        r = L.weighted_test(y, w, cov, l, perms=200)
        self.assertLess(r["p"], 0.01)
        null = L.weighted_test(cov[:, 0] + rng.normal(size=n) / np.sqrt(w), w, cov, l, perms=200)
        self.assertGreater(null["p"], 0.01)


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Prognosis(unittest.TestCase):
    def test_times_and_slopes_from_stand_in_tables(self):
        t1 = date(2018, 6, 1)
        iso = lambda d: (t1 + timedelta(days=d)).isoformat()  # noqa: E731
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write(d / "diagnosis.csv", [{"PTID": s, "EXAMDATE": iso(t), "USERDATE": "", "DIAGNOSIS": v}
                                        for s, t, v in (("A", 5, "2"), ("A", 400, "2"), ("A", 1500, "3"), ("A", 2100, "3"),
                                                        ("B", 0, "1"), ("B", 900, "1"), ("C", 0, "3"))])
            write(d / "cdr.csv", [{"PTID": "A", "VISDATE": iso(t), "USERDATE": "", "CDRSB": v}
                                  for t, v in ((0, "1"), (730, "3"), (1460, "5"))])
            write(d / "adas.csv", [{"PTID": "A", "VISDATE": iso(0), "USERDATE": "", "TOTAL13": "20"}])
            out = L.prognosis_data(d, {"A": (t1, "train"), "B": (t1, "val"), "C": (t1, "test")})
        self.assertAlmostEqual(out["A"]["time"], 1500 / 365.25)
        self.assertEqual((out["A"]["event"], out["A"]["mci"]), (1.0, 1.0))
        self.assertAlmostEqual(out["A"]["cdrsb"]["slope"], 1.0, places=2)
        self.assertEqual(out["A"]["cdrsb"]["baseline"], 1.0)
        self.assertNotIn("adas13", out["A"])  # one visit
        self.assertEqual((out["B"]["event"], out["B"]["mci"]), (0.0, 0.0))
        self.assertNotIn("C", out)  # dementia at the scan


class EndToEnd(unittest.TestCase):
    def test_run_and_rules(self):
        rng = np.random.default_rng(6)
        n = 400
        all_ids = np.array([f"S{i:04d}" for i in range(n)])
        base = rng.normal(size=(n, 10))
        ls = {k: (rng.normal(size=(n, k)), 0.5) for k in (5, 3, 10)}
        values = {s: {t: float(base[i, 0] + rng.normal()) for t in L.TARGETS} | {"male": float(i % 2)}
                  for i, s in enumerate(all_ids)}
        for i, s in enumerate(all_ids):
            values[s]["mmse"] = float(ls[5][0][i, 0] + 0.5 * rng.normal())  # one target the content carries
        prognosis = {s: {"mci": float(i % 2), "time": float(rng.exponential(3)), "event": float(rng.random() < 0.3),
                         "cdrsb": {"slope": float(rng.normal()), "weight": 1.0 + i % 3, "baseline": 1.0}}
                     for i, s in enumerate(all_ids)}
        rep = L.run(all_ids, ls, base, values, prognosis, spike=True, perms=1000, draws=10, spike_perms=50)  # q needs p resolution
        self.assertLess(rep["targets"]["mmse"]["q"], 0.05)
        self.assertIn("conversion_cox", rep["prognosis"])
        self.assertIn("cdrsb_decline", rep["prognosis"])
        verdict, which = L.verdict_z(rep)
        self.assertEqual((verdict, which), ("the content carries label information", ["mmse"]))
        rep.update({"shares": {"T1": 0.062, "FLAIR": 0.057}, "l_share": {"K=5": 0.4, "K=3": 0.3, "K=10": 0.6},
                    "counts146": {"adas13": 10}})
        self.assertNotRegex(json.dumps(rep), r"\d{3}_S_\d{4}")
        with tempfile.TemporaryDirectory() as tmp:
            p, s143, s146 = (Path(tmp) / f for f in ("score.json", "s143.json", "s146.json"))
            p.write_text(json.dumps(rep))
            s143.write_text(json.dumps({"ae64+ae16": {"T1": {"share": 0.062}, "FLAIR": {"share": 0.0571}}}))
            s146.write_text(json.dumps({"counts": {"adas13": 10}}))
            v = L.rules(p, s143, s146, Path(tmp) / "rules.txt")
            self.assertTrue(v["replicas"])
            self.assertEqual(v["Z"], "the content carries label information")
            s146.write_text(json.dumps({"counts": {"adas13": 11}}))
            self.assertEqual(L.rules(p, s143, s146)["Z"], "not read")


if __name__ == "__main__":
    unittest.main()
