"""Tests for stage 124's ae_graph.py (synthetic data only; causal-learn as installed on the PC).

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage124/test_ae_graph.py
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
for p in (HERE.parents[0] / "stage115", HERE.parents[0] / "stage112", HERE.parents[1] / "stage90", HERE.parents[1],
          HERE.parents[0] / "stage117", HERE.parents[0] / "stage118", HERE.parents[0] / "stage119",
          HERE.parents[0] / "stage121", HERE):
    sys.path.insert(0, str(p))
import ae_graph as AG  # noqa: E402

S, G, SP = AG.S, AG.G, AG.SP


def mediated(n=456, seed=0):
    """p-tau217 reaches the image only through NfL."""
    rng = np.random.default_rng(seed)
    e = lambda: rng.normal(size=n)  # noqa: E731
    age, edu, gfap, mmse = e(), e(), e(), e()
    male = (rng.random(n) < 0.5).astype(float)
    apoe4 = rng.binomial(2, 0.2, n).astype(float)
    ptau = 0.4 * apoe4 + e()
    nfl = 0.8 * ptau + e()
    ab = -0.4 * ptau + e()
    img = np.column_stack([nfl + 0.5 * e()] + [e() for _ in range(5)])
    return G.normal_scores(np.column_stack([age, male, edu, apoe4, ptau, ab, nfl, gfap, mmse, img]))


class Separation(unittest.TestCase):
    def test_age_and_sex_is_the_marker_test(self):
        z = SP.generate(0.3, 1.0, 1, n=300, k=8)
        for kind in S.TESTS:
            self.assertEqual(AG.separation(z, kind)["age, sex"], S.marker_tests(z, kind)["ptau217"]["age_sex"])

    def test_a_mediator_separates(self):
        for kind, n in (("linear", 456), ("kernel", 300)):
            p = AG.separation(mediated(n), kind)
            self.assertLess(p["age, sex"], 1e-4, kind)
            self.assertGreater(p["+ nfl"], 0.01, kind)
            self.assertLess(p["+ mmse"], 1e-4, kind)
            self.assertGreater(p["+ all six"], 0.01, kind)


def fake_reps(n_train=40, n_held=20, width=14):
    rng = np.random.default_rng(0)
    ids = (np.array([f"s{i}" for i in range(n_train)]), np.array([f"h{i}" for i in range(n_held)]))

    def rep():
        return rng.normal(size=(2, n_train, width)), rng.normal(size=(2, n_held, width))

    reps = {"autoencoder": ("code", width, None, *rep()), "autoencoder@untrained": ("floor", width, "autoencoder", *rep())}
    rows = {s: rng.normal(size=len(G.TABULAR)) for s in np.concatenate(ids)}
    return reps, ids, rows


class Prepare(unittest.TestCase):
    def test_the_state_and_its_checks(self):
        for width, fails in ((14, False), (13, True)):
            reps, ids, rows = fake_reps(width=width)
            with mock.patch.object(AG.A, "representations", lambda *a: (reps, ids)), \
                    mock.patch.object(G, "tabular", lambda *a: (rows, {"main": 60})):
                if fails:
                    with self.assertRaises(SystemExit):
                        AG.prepare_ae(*["x"] * 6, "parent.npz", "trained.npz", "untrained.npz")
                    continue
                counts, labels, extra = AG.prepare_ae(*["x"] * 6, "parent.npz", "trained.npz", "untrained.npz")
            self.assertEqual(labels, ["ae64"])
            self.assertEqual((counts["all"], counts["heldout"]), (60, 20))
            self.assertEqual(set(G.STATE), {f"{s}/ae64/{k}/{v}" for s in G.SUBSETS for k in ("code", "twin")
                                            for v in AG.VIEWS})
            self.assertEqual(G.STATE["all/ae64/code/T1"].shape, (60, len(G.TABULAR) + 14))
            self.assertEqual(G.STATE["heldout/ae64/twin/FLAIR"].shape, (20, len(G.TABULAR) + 14))


def fill(labels, n_all=150, n_held=80):
    G.STATE.clear()
    for s, n in (("all", n_all), ("heldout", n_held)):
        for i, label in enumerate(labels):
            for kind in ("code", "twin"):
                for v, view in enumerate(AG.VIEWS):
                    G.STATE[f"{s}/{label}/{kind}/{view}"] = SP.generate(0.3 if kind == "code" else 0.0, 1.0,
                                                                         10 * i + v + (s == "heldout"), n=n, k=8)


class EndToEnd(unittest.TestCase):
    def test_score_read_and_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fill(["ae64"])
            counts = {"all": 150, "heldout": 80}
            r = AG.score_ae(d, counts, ["ae64"], {"autoencoder": {}}, jobs=4, subsamples=3)
            self.assertEqual(len(r["B"]), len(G.STATE) * 2)
            self.assertEqual(len(r["separation"]), len(G.STATE))  # all subjects only, both tests
            for f in ("s124_ae.json", "s124_ae_spline.json", "s124_ae_sink.json"):
                self.assertTrue((d / f).exists(), f)
            # stage 120's table, as our own replica would read it
            table = d / "graphs.csv"
            with open(table, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["subset", "view", "test", "graph", "factor", "autoencoder", "untrained_autoencoder",
                            "contrastive_chart", "untrained_contrastive_control"])
                for s in G.SUBSETS:
                    for view in AG.VIEWS:
                        for x in G.TABULAR:
                            w.writerow([s, view, "linear", "knowledge", x,
                                        r["replica"][f"{s}/ae64/code/{view}"]["f"][x],
                                        r["replica"][f"{s}/ae64/twin/{view}"]["f"][x], 0, 0])
                            w.writerow([s, view, "kernel", "knowledge", x, 9, 9, 0, 0])
            self.assertEqual(AG.replica(r, table), {"equal": 2 * 2 * 2 * len(G.TABULAR), "differ": []})
            parts = {}
            labels = {"charts": ["16", "20"], "refs": ["c16s2"], "c64": ["c64s42"], "c256": ["c256s1"]}
            for g, ls in labels.items():
                fill(ls, n_all=150, n_held=60)
                AG.separate_prepared(d / f"s124_sep_{g}.json", g, counts, ls, jobs=4)
                b = {f"{k}/{kind}": S.marker_tests(G.STATE[k], kind) for k in G.STATE for kind in S.TESTS}
                parts[g] = d / f"b_{g}.json"
                parts[g].write_text(json.dumps({"B": {k: {m: {c: {"p": float(v[m][c])} for c in S.CONDITIONS}
                                                          for m in S.MARKERS} for k, v in b.items()}}))
            AG.read(d, d / "s124.txt", table)
            text = (d / "s124.txt").read_text()
            self.assertIn("replica (PC, linear, age as one column) against stage 120's graphs.csv: 72 equal, 0 differ",
                          text)
            self.assertTrue((d / "s124_ae_consensus.json").exists())
            rep = AG.rules(d, table, parts, summary=d / "rules.txt")
            self.assertEqual(rep["age-and-sex check"]["largest relative gap"], 0.0)
            self.assertEqual(rep["replica"]["differ"], [])
            self.assertIn(rep["P"]["verdict"], ("the autoencoder carries it too", "contrastive-specific", "mixed"))
            self.assertIn(rep["F"]["verdict"], ("no link", "survives", "artefact", "partly"))
            self.assertTrue(rep["S"]["verdict"].startswith(("explained by", "jointly", "not explained",
                                                            "no key to explain")))


if __name__ == "__main__":
    unittest.main()
