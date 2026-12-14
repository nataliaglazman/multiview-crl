"""Tests for stage 173's new_labels.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage173/test_new_labels.py
"""

import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned copies come first
import name_content as N  # noqa: E402
import new_labels as NL  # noqa: E402


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Matching(unittest.TestCase):
    def test_each_table_is_matched_by_the_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write(d / "anchors.csv", [
                {"subject": "A", "flair_date": "2019-06-01", "t1_date": "2019-06-01", "flair_image_id": "I111", "icv": "1500000"},
                {"subject": "B", "flair_date": "2020-01-10", "t1_date": "", "flair_image_id": "I222", "icv": "1300000"},
                {"subject": "C", "flair_date": "", "t1_date": "2021-03-03", "flair_image_id": "I333", "icv": "1400000"}]
                + [{"subject": f"T{i:02d}", "flair_date": "2019-01-01", "t1_date": "", "flair_image_id": f"I9{i:02d}",
                    "icv": str(1200000 + 10000 * i)} for i in range(25)])  # training subjects for the icv line
            write(d / NL.TABLES["wmh"], [
                {"PTID": "A", "IMAGEUID": "111", "EXAMDATE": "2019-06-01", "STATUS": "", "TOTAL_WMH": "4.9"}]
                + [{"PTID": f"T{i:02d}", "IMAGEUID": f"9{i:02d}", "EXAMDATE": "2019-01-01", "STATUS": "",
                    "TOTAL_WMH": str(1 + 0.2 * i)} for i in range(25)] + [
                {"PTID": "B", "IMAGEUID": "999", "EXAMDATE": "2020-01-10", "STATUS": "", "TOTAL_WMH": "2.0"},  # another FLAIR
                {"PTID": "C", "IMAGEUID": "333", "EXAMDATE": "2021-03-03", "STATUS": "BAD FLAIR", "TOTAL_WMH": "1.0"}])
            dti = {"STATUS": "complete", "QC": "", "FA_FULLWM": "0.42", "MD_FULLWM": "0.0008", "AD_FULLWM": "0.001",
                   "RD_FULLWM": "0.0007", **{f"{m}_{t}": "0.5" for m in ("FA", "MD") for t in NL.TRACTS}}
            write(d / NL.TABLES["dti"], [
                {"PTID": "A", "EXAMDATE": "2019-06-20", **dti},
                {"PTID": "B", "EXAMDATE": "2020-01-11", **dti, "QC": "severe artifacts"},
                {"PTID": "C", "EXAMDATE": "2021-05-03", **dti}])  # 61 days away
            write(d / NL.TABLES["amyloid"], [
                {"PTID": "A", "SCANDATE": "2019-01-01", "CENTILOIDS": "-12", "TRACER": "FBB", "AMYLOID_STATUS": "0"},
                {"PTID": "A", "SCANDATE": "2018-01-01", "CENTILOIDS": "90", "TRACER": "FBP", "AMYLOID_STATUS": "1"},
                {"PTID": "B", "SCANDATE": "2022-01-10", "CENTILOIDS": "50", "TRACER": "FBP", "AMYLOID_STATUS": "1"}])
            v = {"VSBPSYS": "130", "VSBPDIA": "80", "VSPULSE": "70", "VSWEIGHT": "154", "VSWTUNIT": "1", "VSHEIGHT": "66",
                 "VSHTUNIT": "1", "USERDATE": ""}
            write(d / NL.TABLES["vitals"], [
                {"PTID": "A", "VISDATE": "2019-07-01", **v},
                {"PTID": "B", "VISDATE": "2020-01-10", **v, "VSWEIGHT": "70", "VSWTUNIT": "2", "VSHEIGHT": "60",
                 "VSHTUNIT": "2"},  # BMI 194: out of range
                {"PTID": "C", "VISDATE": "2021-09-03", **v}])  # 184 days away
            write(d / NL.TABLES["hachinski"], [{"PTID": "A", "VISDATE": "2019-05-01", "USERDATE": "", "HMSCORE": "1"}])
            write(d / NL.TABLES["medhist"], [{"PTID": "B", "VISDATE": "2015-01-01", "USERDATE": "", "MH4CARD": "1",
                                              "MH9ENDO": "0", "MH16SMOK": "-4", "MH14ALCH": "0"}])
            train = [f"T{i:02d}" for i in range(25)]
            values, tracer, counts = NL.labels(d, d / "anchors.csv", ["A", "B", "C"] + train, set(train) | {"A", "B"})
        self.assertIn("wmh_ucd", values["A"])
        self.assertNotIn("wmh_ucd", values["B"])  # its row was computed on another FLAIR
        self.assertNotIn("wmh_ucd", values["C"])  # BAD FLAIR
        self.assertAlmostEqual(values["A"]["fa"], 0.42)
        self.assertNotIn("fa", values["B"])  # severe artifacts
        self.assertNotIn("fa", values["C"])  # 61 days from the scan
        self.assertEqual((values["A"]["centiloid"], tracer["A"]), (-12.0, "FBB"))  # the nearest within a year
        self.assertNotIn("centiloid", values["B"])  # two years away
        self.assertAlmostEqual(values["A"]["bmi"], 154 * 0.45359237 / (66 * 0.0254) ** 2, places=6)
        self.assertNotIn("bmi", values["B"])
        self.assertNotIn("sbp", values["C"])
        self.assertEqual(values["A"]["hachinski"], 1.0)
        self.assertEqual((values["B"]["mh_cardiac"], "mh_smoking" in values["B"]), (1.0, False))
        self.assertEqual((counts["subjects"], counts["fa"], counts["centiloid"], counts["wmh_ucd"]), (28, 1, 1, 26))
        icv = np.array([1200000 + 10000 * i for i in range(25)] + [1500000])  # the line is fitted on training subjects
        raw = np.array([math.log(1 + 0.2 * i + NL.WMH_OFFSET) for i in range(25)] + [math.log(4.9 + NL.WMH_OFFSET)])
        slope, intercept = np.polyfit(icv.astype(float), raw, 1)  # A is a training subject with its own WMH too
        self.assertAlmostEqual(values["A"]["wmh_ucd"], raw[25] - (intercept + slope * 1500000), places=9)


def stand_in(n=420, seed=0):
    """Two seeds of a code that holds a factor, two of one that does not, a site table, and targets."""
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=n)
    site = rng.integers(0, 4, size=n)
    acq_table = np.eye(4)[site][:, 1:]
    ids = np.array([f"S{i:04d}" for i in range(n)])
    n_tr = 300
    reps = {}
    for label, holds in (("c_s1", True), ("c_s2", True), ("ae_s1", False), ("ae_s2", False)):
        views = []
        for _ in range(2):
            x = rng.normal(size=(n, 6))
            if holds:
                x[:, 0] = factor + 0.2 * rng.normal(size=n)
            x[:, 1] = site + 0.1 * rng.normal(size=n)  # every code knows the site
            views.append(x)
        x = np.stack(views)
        reps[label] = ("code", 6, None, x[:, :n_tr], x[:, n_tr:])
    values = {s: {"planted": float(factor[i] + 0.5 * rng.normal()), "noise": float(rng.normal()),
                  "site_only": float(site[i] + 0.1 * rng.normal())} for i, s in enumerate(ids)}
    acq = dict(zip(ids, acq_table))
    return reps, values, acq, ids


class Readout(unittest.TestCase):
    def test_a_planted_factor_is_kept_and_dropped_and_noise_and_site_are_not_read(self):
        reps, values, acq, ids = stand_in()
        read, boots = NL.read_all(reps, values, {}, acq, ids, ("planted", "noise", "site_only"), list(reps), boot_n=200)
        d = NL.deltas(read, boots, {"2mm": (["c_s1", "c_s2"], ["ae_s1", "ae_s2"], [])})
        self.assertEqual(NL.verdict_target(d["planted"]["2mm"]), ("contrastive keeps more", True))
        self.assertEqual(NL.verdict_target(d["noise"]["2mm"])[0], "unreadable")
        self.assertEqual(NL.verdict_target(d["site_only"]["2mm"])[0], "unreadable")  # adjusted for the site
        self.assertGreater(read["site_only"]["r2_unadjusted"]["ae_s1"]["T1"], 0.8)  # read through the site unadjusted
        self.assertGreater(read["planted"]["r2"]["c_s1"]["T1"], 0.5)

    def test_cross_read_adjusts_inside_each_fold(self):
        rng = np.random.default_rng(1)
        n = 300
        cov = np.eye(3)[rng.integers(0, 3, n)][:, 1:]
        y = (cov @ np.array([2.0, -1.0]))[:, None] + rng.normal(size=(n, 1))
        x = rng.normal(size=(n, 4))
        folds = NL.T.fold_list(n)
        ya, pa, yr, pr = NL.cross_read(x, y, cov, folds)
        self.assertLess(abs(np.corrcoef(ya[:, 0], cov[:, 0])[0, 1]), 0.1)  # the site is gone from the adjusted target
        np.testing.assert_allclose(yr, y)


class Verdicts(unittest.TestCase):
    def cell(self, c, a, lo, hi, readable=True):
        return {"readable": readable, **{v: {"contrastive": c, "autoencoder": a,
                                             "delta": {"point": c - a, "lo": lo, "hi": hi}} for v in NL.VIEWS}}

    def test_f(self):
        f = {t: {"2mm": self.cell(0.30, 0.29, -0.01, 0.03), "3mm": self.cell(0.30, 0.30, -0.02, 0.02)}
             for t in NL.RULE_TARGETS}
        self.assertEqual(NL.verdict_f(f), ("none", []))
        f["fa"]["2mm"] = self.cell(0.20, 0.30, -0.15, -0.05)
        self.assertEqual(NL.verdict_f(f)[0], "partly")  # the autoencoder keeps more; .20 is not at most half of .30
        f["fa"]["2mm"] = self.cell(0.10, 0.40, -0.35, -0.25)
        self.assertEqual(NL.verdict_f(f), ("kept by one, dropped by the other", [("fa", "2mm", "autoencoder")]))
        self.assertEqual(NL.verdict_target(self.cell(0.01, 0.02, -0.03, 0.01, readable=False))[0], "unreadable")

    def test_l(self):
        d = lambda name: {"name": name}  # noqa: E731
        named = {v: {"directions": [d(f"named by {NL.NEW_FAMILY}"), d("unnamed"), d("unnamed")]} for v in NL.VIEWS}
        self.assertEqual(NL.verdict_l(named), "named by the new labels")
        named["FLAIR"]["directions"][0] = d("unnamed")
        self.assertEqual(NL.verdict_l(named), "partly")
        named["T1"]["directions"][0] = d("weakly named (anatomy)")
        self.assertEqual(NL.verdict_l(named), "not named")


class NewFamily(unittest.TestCase):
    def test_a_direction_the_new_labels_carry_is_named_by_them(self):
        rng = np.random.default_rng(2)
        n = 400
        ids = [f"S{i:04d}" for i in range(n)]
        hidden = rng.normal(size=n)
        values = {s: {t: float(rng.normal()) for t in NL.RULE_TARGETS} for s in ids}
        for i, s in enumerate(ids):
            values[s]["fa"] = float(hidden[i] + 0.1 * rng.normal())
        acq = {s: np.eye(3)[i % 3][1:] for i, s in enumerate(ids)}
        rows, x = NL.new_family(values, {}, acq, ids)
        self.assertEqual(len(rows), n)
        fams = {name: (np.arange(n), rng.normal(size=(n, 3))) for name in N.FAMILIES}
        fams[NL.NEW_FAMILY] = (rows, x)
        saved = (N.FAMILIES, N.ADJUSTED)
        try:
            NL.with_new_family()
            NL.with_new_family()  # twice adds it once
            self.assertEqual(N.FAMILIES.count(NL.NEW_FAMILY), 1)
            r2, _ = N.read_families(hidden, fams)
            self.assertEqual(N.name_of(r2), f"named by {NL.NEW_FAMILY}")
        finally:
            N.FAMILIES, N.ADJUSTED = saved


class Rules(unittest.TestCase):
    def test_end_to_end(self):
        cell = Verdicts().cell
        direction = {"variance": 0.3, "N": {f: 0.02 for f in N.FAMILIES}, "raw": {}, "name": "unnamed"}
        block = {v: {"share": 0.0618 if v == "T1" else 0.0568, "directions": [direction] * N.TOP} for v in NL.VIEWS}
        rep = {"counts": {t: 1000 for t in NL.RULE_TARGETS}, "tracers": {"FBP": 600},
               "F": {t: {"2mm": cell(0.30, 0.30, -0.02, 0.02)} for t in NL.RULE_TARGETS}, "F_described": {},
               "read": {}, "L": {"family_subjects": {NL.NEW_FAMILY: 700}, "contrastive": block, "autoencoder_A1": block},
               "direct": {"C147": {"leak": 0.4219, "tests": {"strong+acq": {"targets": {}}}},
                          "A1": {"leak": 0.05, "tests": {"strong+acq": {"targets": {}}}}}}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "score.json").write_text(json.dumps(rep))
            (d / "143.json").write_text(json.dumps({"ae64+ae16": {"T1": {"share": 0.0618}, "FLAIR": {"share": 0.0568}}}))
            (d / "148.json").write_text(json.dumps({"arms": {"C147": {"leak": 0.4217}}}))
            v = NL.rules(d / "score.json", d / "143.json", d / "148.json", d / "rules.txt")
            self.assertEqual((v["replicas"], v["F"], v["L"]), (True, "none", "not named"))
            self.assertNotRegex((d / "rules.txt").read_text(), r"\d{3}_S_\d{4}")
            (d / "148.json").write_text(json.dumps({"arms": {"C147": {"leak": 0.43}}}))
            self.assertEqual(NL.rules(d / "score.json", d / "143.json", d / "148.json")["L"], "not read")


if __name__ == "__main__":
    unittest.main()
