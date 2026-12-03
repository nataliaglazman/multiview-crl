"""Tests for stage 115's biomarker_graph.py (toy data only; causal-learn as installed on the PC).

    PYTHONPATH=out/burden_feasibility_20261102/stage90:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage115/test_biomarker_graph.py
"""

import csv
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "stage112"))
sys.path.insert(0, str(HERE.parents[1]))
import biomarker_graph as G  # noqa: E402


def write(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def toy_tables(tmp, subjects, rng):
    """Manifest, demographics, APOE, plasma and MMSE tables for toy subjects (all T1s on 2020-06-15)."""
    write(tmp / "manifest.csv", ["subject", "split", "excluded", "t1_file", "flair_file", "t1_date", "flair_date"],
          [{"subject": s, "split": sp, "excluded": "0", "t1_file": f"{s}_t1_brain.nii.gz",
            "flair_file": f"{s}_flair_brain.nii.gz", "t1_date": "", "flair_date": ""} for s, sp in subjects])
    write(tmp / "scans.csv", ["subject", "t1_file", "flair_file", "t1_date", "pair_gap_days", "icv"],
          [{"subject": s, "t1_file": f"{s}_t1.nii.gz", "flair_file": f"{s}_flair.nii.gz", "t1_date": "2020-06-15",
            "pair_gap_days": "5" if i % 10 else "45", "icv": ""} for i, (s, _) in enumerate(subjects)])
    write(tmp / "demo.csv", ["PTID", "PTGENDER", "PTDOB", "PTEDUCAT"],
          [{"PTID": s, "PTGENDER": str(1 + i % 2), "PTDOB": f"0{1 + i % 9}/19{40 + i % 30}", "PTEDUCAT": str(10 + i % 10)}
           for i, (s, _) in enumerate(subjects)])
    write(tmp / "apoe.csv", ["PTID", "GENOTYPE"],
          [{"PTID": s, "GENOTYPE": ("3/3", "3/4", "4/4")[i % 3]} for i, (s, _) in enumerate(subjects)])
    write(tmp / "plasma.csv", ["PTID", "EXAMDATE", "pT217_F", "AB42_AB40_F", "NfL_Q", "GFAP_Q"],
          [{"PTID": s, "EXAMDATE": "2020-08-01", "pT217_F": f"{np.exp(rng.normal()):.4f}",
            "AB42_AB40_F": f"{0.08 + 0.01 * rng.normal():.4f}", "NfL_Q": f"{np.exp(rng.normal()):.4f}",
            "GFAP_Q": f"{np.exp(rng.normal()):.4f}"} for s, _ in subjects])
    write(tmp / "mmse.csv", ["PTID", "VISDATE", "USERDATE", "MMSCORE"],
          [{"PTID": s, "VISDATE": "2020-07-01", "USERDATE": "", "MMSCORE": str(20 + i % 11)}
           for i, (s, _) in enumerate(subjects)])


class Nearest(unittest.TestCase):
    def test_window_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "p.csv"
            write(p, ["PTID", "EXAMDATE", "pT217_F", "AB42_AB40_F", "NfL_Q", "GFAP_Q"],
                  [{"PTID": "941_S_0001", "EXAMDATE": "2020-01-01", "pT217_F": "0.2", "AB42_AB40_F": "0.09",
                    "NfL_Q": "20", "GFAP_Q": "100"},
                   {"PTID": "941_S_0001", "EXAMDATE": "2020-05-01", "pT217_F": "", "AB42_AB40_F": "0.09",
                    "NfL_Q": "20", "GFAP_Q": "100"},  # nearer, but a value is missing
                   {"PTID": "941_S_0002", "EXAMDATE": "2021-06-01", "pT217_F": "0.3", "AB42_AB40_F": "0.08",
                    "NfL_Q": "25", "GFAP_Q": "120"}])  # a year away: outside 180 days
            t1 = {"941_S_0001": G.K.parse_date("2020-03-01"), "941_S_0002": G.K.parse_date("2020-06-01")}
            got = G.nearest(p, t1, G._date("EXAMDATE"), G._plasma_values)
        self.assertEqual(sorted(got), ["941_S_0001"])
        np.testing.assert_allclose(got["941_S_0001"], [np.log(0.2), 0.09, np.log(20), np.log(100)])


class Knowledge(unittest.TestCase):
    def test_no_arrows_into_age_sex_apoe4(self):
        rng = np.random.default_rng(0)
        n = 800
        u = rng.normal(size=(n, 3))
        tab = rng.normal(size=(n, 9))
        tab[:, 0] = u[:, 0] + 0.5 * rng.normal(size=n)  # age made a child of a unit, so plain PC may point into it
        tab[:, 1] = u[:, 0] + u[:, 1] + 0.5 * rng.normal(size=n)  # sex likewise (a collider)
        tab[:, 8] = tab[:, 0] + tab[:, 3] + 0.5 * rng.normal(size=n)
        z = G.normal_scores(np.column_stack([tab, u]))
        idx = [G.TABULAR.index(a) for a in G.NO_INCOMING]
        g = G.discover(z, 0.01, "knowledge")
        for a in idx:
            for v in range(z.shape[1]):
                self.assertFalse(g[a, v] == 1 and g[v, a] == -1, f"arrow into {G.TABULAR[a]}")
        for a in idx:
            for b in idx:
                if a != b:
                    self.assertEqual(g[a, b], 0)  # forbidden both ways: removed
        plain = G.discover(z, 0.01, "plain")
        into = sum(plain[a, v] == 1 and plain[v, a] == -1 for a in idx for v in range(z.shape[1]))
        self.assertGreater(into, 0)  # the constraint did something here


class Summaries(unittest.TestCase):
    def test_link_frequency_and_arrows(self):
        t = len(G.TABULAR)
        p = t + 2
        g1 = np.zeros((p, p), dtype=np.int8)
        mm = G.TABULAR.index("mmse")
        g1[t, mm], g1[mm, t] = -1, 1  # u0 -> mmse
        g2 = np.zeros((p, p), dtype=np.int8)
        g2[mm, t + 1], g2[t + 1, mm] = -1, -1  # mmse -- u1
        s = G.summarize([g1, g2], t)
        self.assertEqual(s["f"]["mmse"], 1.0)
        self.assertEqual(s["unit into node"]["mmse"], 0.5)
        self.assertEqual(s["node into unit"]["mmse"], 0.0)
        self.assertEqual(s["f"]["age"], 0.0)


def fake_report(code, twin, version="plain"):
    graphs = {}
    for units in G.RULED:
        for view in ("T1", "FLAIR"):
            for kind, f in (("code", code), ("twin", twin)):
                v = f(units, view) if callable(f) else f
                graphs[f"all/{units}/{kind}/{view}/{version}@{G.ALPHA}"] = {"f": {x: v for x in G.TABULAR}}
    return {"graphs": graphs}


class Rules(unittest.TestCase):
    def test_works_fails_unresolved(self):
        self.assertEqual(G.rules(fake_report(0.6, 0.3), "plain")["B1"], "works")  # delta 1.5 everywhere
        self.assertEqual(G.rules(fake_report(0.4, 0.35), "plain")["B1"], "fails")  # delta 0.25 everywhere
        mixed = G.rules(fake_report(lambda u, v: 0.6 if v == "FLAIR" else 0.35, 0.3), "plain")
        self.assertEqual(mixed["B1"], "fails")  # T1 delta 0.25 in both picks
        one_low = G.rules(fake_report(lambda u, v: 0.35 if (u, v) == (16, "T1") else 0.6, 0.3), "plain")
        self.assertEqual(one_low["B1"], "unresolved")


class Smoke(unittest.TestCase):
    def test_end_to_end_aggregates_only(self):
        rng = np.random.default_rng(1)
        ids = {"train": [f"941_S_{i:04d}" for i in range(60)], "val": [f"941_S_{i:04d}" for i in range(60, 80)],
               "test": [f"941_S_{i:04d}" for i in range(80, 100)]}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            toy_tables(tmp, [(s, sp) for sp in ("train", "val", "test") for s in ids[sp]], rng)
            codes, floors, charts = {}, {}, {}
            width = {16: 11, 20: 14}
            for units in G.RULED:
                name = G.A.PICKS[units][0]
                for kind, store in (("code", codes), ("floor", floors)):
                    arrays = {f"code_{sp}": rng.normal(size=(2, len(ids[sp]), units)).astype(np.float32)
                              for sp in ("train", "val", "test")}
                    arrays.update({f"ids_{sp}": np.asarray(ids[sp]) for sp in ("train", "val", "test")})
                    path = tmp / f"{kind}_{units}.npz"
                    np.savez(path, **arrays)
                    store[name] = str(path)
                path = tmp / f"chart_{units}.npz"
                np.savez(path, code_train=rng.normal(size=(2, 60, width[units])),
                         code_heldout=rng.normal(size=(2, 40, width[units])),
                         meta=json.dumps({"parent": name, "units": width[units]}))
                charts[name] = str(path)
            out = tmp / "graphs.json"
            report = G.score(out, tmp / "scans.csv", tmp / "manifest.csv", tmp / "demo.csv", tmp / "apoe.csv",
                             tmp / "plasma.csv",
                             tmp / "mmse.csv", codes, floors, charts, jobs=2, resamples=3)
            text = out.read_text()
            whole = G.full(tmp / "full.json", tmp / "scans.csv", tmp / "manifest.csv", tmp / "demo.csv",
                           tmp / "apoe.csv", tmp / "plasma.csv", tmp / "mmse.csv", codes, floors, charts, jobs=2)
            summary = G.read(out)
            shown = (tmp / "s.txt")
            G.read(out, shown)
            head = shown.read_text().splitlines()[2]
        self.assertEqual(set(summary), set(G.VERSIONS))
        self.assertEqual(set(whole["graphs"]), set(report["graphs"]))
        for k, g in whole["graphs"].items():  # the full command repeats score's full-sample graphs, unit edges added
            touching = [e for e in g["edges"] if not (e[0] == "u" and e.split()[-1][0] == "u")]
            self.assertEqual(touching, report["graphs"][k]["full sample"]["edges"])
            self.assertEqual(len(g["edges"]) - len(touching), report["graphs"][k]["full sample"]["image edges"])
        self.assertEqual(report["settings"]["widths"], {16: {"code": 11, "twin": 11}, 20: {"code": 14, "twin": 14}})
        self.assertIn("twin 11 units", head)
        rho = report["settings"]["twin training canonical correlations"][16]
        self.assertEqual(len(rho), 11)
        self.assertTrue(all(a >= b for a, b in zip(rho, rho[1:])))  # strongest shared directions first
        # every tenth subject's T1 and FLAIR are 45 days apart: not a main subject; no FreeSurfer value is needed
        self.assertEqual((report["counts"]["main"], report["counts"]["with every node"]), (90, 90))
        self.assertEqual((report["counts"]["all"], report["counts"]["heldout"]), (90, 36))
        self.assertEqual(set(report["rules"]), set(G.VERSIONS))
        self.assertEqual(len(report["graphs"]), 2 * 2 * 2 * 2 * 2 + 2 * 2 * 2 * 2)  # all at two alphas, heldout at one
        self.assertIsNone(re.search(r"\d{3}_S_\d{3,5}", text))


if __name__ == "__main__":
    unittest.main()
