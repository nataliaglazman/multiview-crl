"""Tests for stage 146's more_labels.py, on stand-in tables and codes (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage146/test_more_labels.py
"""

import csv
import json
import math
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned copies come first
import more_labels as M  # noqa: E402

T1 = date(2018, 6, 1)


def on(days):
    return T1 + timedelta(days=days)


class Builders(unittest.TestCase):
    def test_values_slopes_and_conversion(self):
        self.assertIsNone(M.number("-4"))
        self.assertIsNone(M.number(""))
        self.assertEqual(M.number("3.5"), 3.5)
        self.assertIsNone(M.positive_log("0"))
        rows = [(on(d), {"X": str(v)}) for d, v in ((-30, 1.0), (365, 2.0), (730, 3.0), (1500, 9.0))]
        get = lambda r: M.number(r["X"])  # noqa: E731
        self.assertAlmostEqual(M.slope(rows, T1, get), 1.0, places=1)  # the visit after 3 years is left out
        self.assertIsNone(M.slope(rows[:1] + [(on(200), {"X": "2"})], T1, get))  # under a year apart
        self.assertEqual(M.nearest(rows, T1, 180, get), 1.0)
        self.assertIsNone(M.nearest(rows[1:], T1, 180, get))
        dx = lambda pairs: [(on(d), {"DIAGNOSIS": str(v)}) for d, v in pairs]  # noqa: E731
        self.assertEqual(M.conversion(dx([(10, 1), (400, 1), (900, 2)]), T1), 1.0)
        self.assertEqual(M.conversion(dx([(10, 2), (400, 2), (800, 2)]), T1), 0.0)
        self.assertIsNone(M.conversion(dx([(10, 2), (400, 2)]), T1))  # followed under 2 years
        self.assertIsNone(M.conversion(dx([(10, 3), (800, 3)]), T1))  # dementia at the scan
        self.assertIsNone(M.conversion(dx([(400, 1), (900, 2)]), T1))  # no diagnosis near the scan

    def test_row_values(self):
        self.assertEqual(M.ravlt_immediate({f"AVTOT{i}": str(i) for i in range(1, 6)}), 15.0)
        self.assertIsNone(M.ravlt_immediate({**{f"AVTOT{i}": "3" for i in range(1, 6)}, "AVTOT3": "-1"}))
        tau = M.tau_value("META_TEMPORAL_SUVR")
        self.assertAlmostEqual(tau({"TRACER": "FTP", "qc_flag": "2", "META_TEMPORAL_SUVR": "1.5"}), math.log(1.5))
        self.assertIsNone(tau({"TRACER": "MK6240", "qc_flag": "2", "META_TEMPORAL_SUVR": "1.5"}))
        self.assertIsNone(tau({"TRACER": "FTP", "qc_flag": "-1", "META_TEMPORAL_SUVR": "1.5"}))
        self.assertAlmostEqual(M.ratio_log("PTAU", "ABETA42")({"PTAU": "20", "ABETA42": "1000"}), math.log(0.02))


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Tables(unittest.TestCase):
    def test_targets_from_stand_in_tables(self):
        s = "011_S_0001"
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            iso = lambda days: on(days).isoformat()  # noqa: E731
            write(d / "diagnosis.csv", [{"PTID": s, "EXAMDATE": iso(t), "USERDATE": "", "DIAGNOSIS": v}
                                        for t, v in ((5, "2"), (400, "2"), (800, "3"))])
            write(d / "cdr.csv", [{"PTID": s, "VISDATE": iso(t), "USERDATE": "", "CDRSB": v}
                                  for t, v in ((0, "1.0"), (365, "2.0"), (730, "3.0"))])
            write(d / "adas.csv", [{"PTID": s, "VISDATE": iso(t), "USERDATE": "", "TOTAL13": v}
                                   for t, v in ((10, "20"), (380, "24"))])
            write(d / "faq.csv", [{"PTID": s, "VISDATE": iso(3), "USERDATE": "", "FAQTOTAL": "4"}])
            write(d / "moca.csv", [{"PTID": s, "VISDATE": iso(300), "USERDATE": "", "MOCA": "22"}])  # too far
            write(d / "neurobat.csv", [{"PTID": s, "VISDATE": iso(7), "USERDATE": "", **{f"AVTOT{i}": "5" for i in range(1, 6)},
                                        "AVDEL30MIN": "3", "LDELTOTAL": "-1", "CATANIMSC": "15", "TRABSCOR": "90"}])
            write(d / "gds.csv", [{"PTID": s, "VISDATE": iso(7), "USERDATE": "", "GDTOTAL": "2"}])
            write(d / "csf.csv", [{"PTID": s, "EXAMDATE": iso(200), "ABETA40": "", "ABETA42": "800", "TAU": "300",
                                   "PTAU": "25"}])
            write(d / "tau_pet.csv", [{"PTID": s, "SCANDATE": iso(100), "TRACER": "FTP", "qc_flag": "2",
                                       "META_TEMPORAL_SUVR": "1.3", "CTX_ENTORHINAL_SUVR": "1.4"}])
            write(d / "demographics.csv", [{"PTID": s, "PTHAND": "2", "PTETHCAT": "2", "PTRACCAT": "4"},
                                           {"PTID": s, "PTHAND": "-4", "PTETHCAT": "", "PTRACCAT": "7"}])
            values, counts = M.targets(d, {s: (T1, "train")})
        v = values[s]
        self.assertAlmostEqual(v["cdrsb_slope"], 1.0, places=2)
        self.assertEqual(v["conversion"], 1.0)
        self.assertEqual(v["adas13"], 20.0)
        self.assertEqual(v["faq"], 4.0)
        self.assertNotIn("moca", v)
        self.assertEqual(v["ravlt_immediate"], 25.0)
        self.assertNotIn("logical_memory_delayed", v)
        self.assertAlmostEqual(v["trails_b"], math.log(90))
        self.assertAlmostEqual(v["csf_ptau_abeta42"], math.log(25 / 800))
        self.assertNotIn("csf_abeta42_40", v)
        self.assertAlmostEqual(v["tau_meta_temporal"], math.log(1.3))
        self.assertEqual((v["left_handed"], v["hispanic"], v["not_white"]), (1.0, 0.0, 1.0))
        self.assertEqual(counts["moca"], 0)


def stand_in(n_train=280, n_held=140, code_adds=True, seed=0):
    """Targets driven by two factors; the autoencoders hold the first, seed 42's code both (or only the first)."""
    rng = np.random.default_rng(seed)
    n = n_train + n_held
    f = rng.normal(size=(n, 2))
    reps = {}

    def put(label, x):
        views = np.stack([x + 0.05 * rng.normal(size=x.shape) for _ in M.VIEWS])
        reps[label] = ("code", x.shape[1], None, views[:, :n_train], views[:, n_train:])

    put("ae64", np.column_stack([f[:, :1], rng.normal(size=(n, 3))]))
    put("ae16", np.column_stack([f[:, :1], rng.normal(size=(n, 3))]))
    put(M.Y, np.column_stack([f if code_adds else f[:, :1], rng.normal(size=(n, 3))]))
    ids = np.array([f"S{i:04d}" for i in range(n)])
    values = {}
    for i, s in enumerate(ids):
        row = {t: float(f[i, 0] + f[i, 1] + 0.3 * rng.normal()) for fam in ("neuropsychology", "traits")
               for t in M.FAMILIES[fam]}
        if i % 5:
            row["cdrsb_slope"] = float(f[i, 1] + 0.3 * rng.normal())
        values[s] = row
    return reps, (ids[:n_train], ids[n_train:]), values


class Statistic(unittest.TestCase):
    def test_a_code_holding_more_adds_and_an_equal_one_does_not(self):
        reps, ids, values = stand_in()
        rep = M.run(reps, ids, values, boot_n=60)
        self.assertEqual(M.verdict_a(rep["families"]["neuropsychology"]), "adds")
        self.assertEqual(M.verdict_a(rep["families"]["prognosis"]), "unreadable")  # one readable target
        self.assertEqual(M.verdict_a(rep["families"]["tau and CSF"]), "unreadable")
        reps, ids, values = stand_in(code_adds=False, seed=1)
        rep = M.run(reps, ids, values, boot_n=60)
        self.assertIn(M.verdict_a(rep["families"]["neuropsychology"]), ("adds nothing", "partly"))
        self.assertLess(abs(rep["families"]["neuropsychology"]["F"]["point"]), 0.02)

    def test_the_rules(self):
        s = lambda p, lo, hi: {"point": p, "lo": lo, "hi": hi}  # noqa: E731
        self.assertEqual(M.verdict_a({"F": s(0.03, 0.005, 0.05)}), "adds")
        self.assertEqual(M.verdict_a({"F": s(0.005, -0.015, 0.018)}), "adds nothing")
        self.assertEqual(M.verdict_a({"F": s(0.005, -0.03, 0.03)}), "partly")
        self.assertEqual(M.verdict_a({"F": None}), "unreadable")
        reps, ids, values = stand_in(seed=2)
        rep = M.run(reps, ids, values, boot_n=40)
        rep["replica_cells"] = {"mmse": {"T1": 0.01, "FLAIR": 0.02}, "diagnosis": {"T1": 0.03, "FLAIR": 0.04}}
        rep["association"] = {view: {"share": 0.06, "variance": [0.2, 0.1, 0.1],
                                     "families": {fam: {"subjects": 10, "r2": None} for fam in M.FAMILIES}}
                              for view in M.VIEWS}
        rep["counts"] = {"cdrsb_slope": 10}
        old = {"targets": {t: {f"{M.Y} | ae64": {view: {"kernel": {"delta": rep["replica_cells"][t][view]}}
                                                for view in M.VIEWS}} for t in ("mmse", "diagnosis")}}
        self.assertNotRegex(json.dumps(rep), r"\d{3}_S_\d{4}")
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "score.json", Path(tmp) / "s142.json"
            a.write_text(json.dumps(rep))
            b.write_text(json.dumps(old))
            v = M.rules(a, b, Path(tmp) / "rules.txt")
            self.assertTrue(v["replica"])
            self.assertEqual(v["neuropsychology"], "adds")
            self.assertTrue((Path(tmp) / "rules.txt").read_text().startswith("== Stage 146"))
            old["targets"]["mmse"][f"{M.Y} | ae64"]["T1"]["kernel"]["delta"] += 0.01
            b.write_text(json.dumps(old))
            self.assertEqual(M.rules(a, b)["neuropsychology"], "not read")


if __name__ == "__main__":
    unittest.main()
