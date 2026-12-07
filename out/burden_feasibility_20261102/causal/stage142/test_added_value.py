"""Tests for stage 142's added_value.py, on stand-in codes and tables (no ADNI data, no bundles). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage142/test_added_value.py
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned adni_anchors.py, adni_confounding.py and biomarker_graph.py come first
import added_value as V  # noqa: E402

NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
SMALL = (("10", "ae10", "AE10", "p10", "P10", (1, 2, 3)), ("16", "ae16", "AE16", "c16", "C16", (4, 5, 6)))


def subject(i):
    return f"011_S_{i:04d}"


class Readout(unittest.TestCase):
    def test_an_added_code_that_holds_the_rest_adds_and_noise_does_not(self):
        rng = np.random.default_rng(0)
        n = 400
        f = rng.normal(size=(n, 2))
        t = (f[:, 0] + f[:, 1] + 0.1 * rng.normal(size=n))[:, None]
        b = np.column_stack([f[:, 0], rng.normal(size=n)])  # the base holds half of t
        x = np.column_stack([f[:, 1], rng.normal(size=n)])  # the added code the other half
        noise = rng.normal(size=(n, 2))
        tr, he = slice(0, 300), slice(300, n)
        for added, lo, hi in ((x, 0.3, 1.0), (noise, -0.03, 0.03)):
            res = V.base_and_added(b[tr], b[he], added[tr], added[he], t[tr])
            delta = V.r2_cols(t[he], res["kernel"][1])[0] - V.r2_cols(t[he], res["kernel"][0])[0]
            self.assertTrue(lo < delta < hi, delta)
            ones = np.ones((1, n - 300))
            self.assertAlmostEqual(V.weighted_delta(t[he][:, 0], res["kernel"][0][:, 0], res["kernel"][1][:, 0],
                                                    ones)[0], delta)


def stand_in_synthetic(n=240, seed=0, ae_has_burden=False):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 7))
    style = rng.normal(size=(n, 2))
    loaded = {}
    for w, ae_label, _, c_label, _, seeds in SMALL:
        codes = {}
        for s in seeds:
            for label, parts in ((c_label, [z]), (ae_label, [z if ae_has_burden else np.delete(z, 2, 1), style])):
                x = np.column_stack(parts)
                codes[f"{label}_s{s}"] = {v: np.tanh(0.5 * x) + 0.05 * rng.normal(size=x.shape) for v in V.VIEWS}
        loaded[w] = (codes, NAMES, z)
    return loaded


class Synthetic(unittest.TestCase):
    def test_the_known_gap_is_seen(self):
        with mock.patch.object(V, "WIDTHS", SMALL):
            report = V.synthetic_run(stand_in_synthetic(), jobs=4)
            self.assertGreater(report["widths"]["10"]["burden"]["median"], 0.3)
            self.assertEqual(V.verdict_q(report), "sees it")
            other = np.median([report["widths"]["10"]["C|A"][s]["kernel"]["delta"][0] for s in ("1", "2", "3")])
            self.assertLess(abs(other), 0.05)  # brain: the autoencoder holds it, nothing to add
            json.dumps(report)
            level = V.synthetic_run(stand_in_synthetic(seed=2, ae_has_burden=True), jobs=4)
            self.assertEqual(V.verdict_q(level), "blind")

    def test_verdicts(self):
        def rep(m10, m16, above=True):
            return {"widths": {w: {"burden": {"median": m, "all_above_zero": above}} for w, m in (("10", m10),
                                                                                                ("16", m16))}}

        self.assertEqual(V.verdict_q(rep(0.2, 0.1)), "sees it")
        self.assertEqual(V.verdict_q(rep(0.2, 0.1, above=False)), "partly")
        self.assertEqual(V.verdict_q(rep(0.2, 0.01)), "partly")
        self.assertEqual(V.verdict_q(rep(0.01, 0.015)), "blind")


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Clinical(unittest.TestCase):
    def test_the_tables_are_read_as_stage_117_reads_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = {k: str(Path(tmp) / f"{k}.csv") for k in ("scans", "manifest", "demographics", "apoe", "plasma",
                                                            "mmse")}
            ids = [subject(i) for i in range(1, 5)]
            write(p["scans"], [{"subject": s, "t1_file": f"{s}_t1.nii.gz", "flair_file": f"{s}_fl.nii.gz",
                                "pair_gap_days": "40" if i == 2 else "3", "t1_date": "2015-06-01"}
                               for i, s in enumerate(ids)])
            write(p["manifest"], [{"subject": s, "excluded": "1" if i == 1 else "0",
                                   "t1_file": f"{s}_t1_brain.nii.gz", "flair_file": f"{s}_fl_brain.nii.gz",
                                   "split": "train", "group": ("CN", "MCI", "AD", "SMC")[i]} for i, s in enumerate(ids)])
            write(p["demographics"], [{"PTID": s, "PTGENDER": "1", "PTDOB": "03/1945", "PTEDUCAT": "16"} for s in ids])
            write(p["apoe"], [{"PTID": s, "GENOTYPE": "3/4"} for s in ids])
            write(p["plasma"], [{"PTID": s, "EXAMDATE": "2016-01-01" if i == 3 else "2015-07-01", "pT217_F": "0.5",
                                 "AB42_AB40_F": "0.09", "NfL_Q": "20", "GFAP_Q": "150"} for i, s in enumerate(ids)])
            write(p["mmse"], [{"PTID": s, "VISDATE": "2015-06-10", "USERDATE": "", "MMSCORE": "28"} for s in ids])
            values, counts = V.clinical(p["scans"], p["manifest"], p["demographics"], p["apoe"], p["plasma"],
                                        p["mmse"])
        self.assertEqual(sorted(values), [ids[0], ids[3]])  # excluded, and 40 days apart: not main subjects
        first = values[ids[0]]
        self.assertAlmostEqual(first["age"], (np.datetime64("2015-06-01") - np.datetime64("1945-03-15")).astype(int)
                               / 365.25)
        self.assertEqual((first["male"], first["education"], first["apoe4"], first["diagnosis"]), (1.0, 16.0, 1.0, 0.0))
        self.assertAlmostEqual(first["ptau217"], np.log(0.5))
        self.assertAlmostEqual(first["ab42_40"], 0.09)
        self.assertAlmostEqual(first["nfl"], np.log(20))
        self.assertEqual(first["mmse"], 28.0)
        self.assertNotIn("ptau217", values[ids[3]])  # its draw is 214 days from the T1
        self.assertNotIn("diagnosis", values[ids[3]])  # SMC is none of the three groups
        self.assertEqual(counts["main"], 2)


def stand_in_adni(n_train=300, n_held=140, chart_adds=True, seed=0):
    """Targets driven by two factors: the chart holds both; the autoencoders hold the first (and the second unless
    chart_adds)."""
    rng = np.random.default_rng(seed)
    n = n_train + n_held
    f = rng.normal(size=(n, 2))
    reps = {}

    def put(label, x):
        views = np.stack([x + 0.05 * rng.normal(size=x.shape) for _ in V.VIEWS])
        reps[label] = ("code", x.shape[1], None, views[:, :n_train], views[:, n_train:])

    for ae in V.AES:
        put(ae, np.column_stack([f[:, :1] if chart_adds else f, rng.normal(size=(n, 3))]))
    put(V.CHART, np.column_stack([f, rng.normal(size=(n, 2))]))
    put(V.PICK, np.column_stack([f, rng.normal(size=(n, 4))]))
    ids = np.array([subject(i) for i in range(n)])
    values = {}
    for i, s in enumerate(ids):
        row = {t: float(f[i, 0] + f[i, 1] + 0.3 * rng.normal()) for t in V.RULE_TARGETS + V.DESCRIBED_TARGETS}
        if i % 7 == 0:
            del row["mmse"]  # targets have their own subjects
        values[s] = row
    return reps, (ids[:n_train], ids[n_train:]), values


class Adni(unittest.TestCase):
    def test_a_chart_holding_more_adds_and_an_equal_one_does_not(self):
        reps, ids, values = stand_in_adni()
        report = V.adni_run(reps, ids, values, boot_n=50)
        self.assertEqual(V.verdict_j(report), "the chart adds")
        self.assertEqual(report["subjects"]["mmse"]["train"], len([i for i in range(300) if i % 7]))
        self.assertGreater(report["J"][f"{V.CHART} | ae64"]["point"], 0.1)
        self.assertNotRegex(json.dumps(report), r"\d{3}_S_\d{4}")  # nothing per subject
        reps, ids, values = stand_in_adni(chart_adds=False, seed=1)
        report = V.adni_run(reps, ids, values, boot_n=50)
        self.assertEqual(V.verdict_j(report), "adds nothing")
        with tempfile.TemporaryDirectory() as tmp:
            a, s = Path(tmp) / "adni.json", Path(tmp) / "syn.json"
            a.write_text(json.dumps(report))
            s.write_text(json.dumps({"widths": {}}))
            with mock.patch.object(V, "verdict_q", lambda r: "blind"):
                self.assertEqual(V.rules(s, a)["J"], "not read (Q is blind)")
            with mock.patch.object(V, "verdict_q", lambda r: "sees it"):
                out = V.rules(s, a, Path(tmp) / "rules.txt")
                self.assertEqual(out["J"], "adds nothing")
                self.assertTrue((Path(tmp) / "rules.txt").read_text().startswith("== Stage 142"))


if __name__ == "__main__":
    unittest.main()
