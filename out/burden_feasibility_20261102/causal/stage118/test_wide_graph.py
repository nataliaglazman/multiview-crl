"""Tests for stage 118's wide_graph.py and compare.py (synthetic data only; causal-learn as installed on the PC).

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage118/test_wide_graph.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parents[0] / "stage115", HERE.parents[0] / "stage112", HERE.parents[1] / "stage90",
          HERE.parents[1], HERE.parents[0] / "stage117", HERE):
    sys.path.insert(0, str(p))
import compare as C  # noqa: E402
import power_check as PW  # noqa: E402
import wide_graph as WG  # noqa: E402

G = WG.G


def export(path, train, val, test):
    np.savez(path, code_train=train, code_val=val, code_test=test)
    return path


def views(n, units, shared, rng, strength=1.0):
    """Two views of `units` columns sharing `shared` latents (mixed in), plus view-specific noise."""
    lat = rng.normal(size=(n, shared))
    out = []
    for _ in range(2):
        mix = rng.normal(size=(shared, units)) / np.sqrt(shared) if shared else np.zeros((0, units))
        out.append(strength * lat @ mix + rng.normal(size=(n, units)))
    return np.stack(out)


class Directions(unittest.TestCase):
    def test_narrow_codes_are_stage_115s_twins(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            a = views(1552, 16, 6, rng)
            path = export(Path(tmp, "c16.npz"), a[:, :1121], a[:, 1121:1396], a[:, 1396:])
            mine = WG.shared_directions(path, 14, 32)
            theirs = G.shared_directions(path, 14)
            np.testing.assert_allclose(mine[0], theirs[0], atol=1e-10)
            np.testing.assert_allclose(mine[1], theirs[1], atol=1e-10)
            self.assertEqual(mine[2]["variance kept"], [])

    def test_the_reduction_stops_cca_fitting_noise_at_256_units(self):
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as tmp:
            a = views(1552, 256, 0, rng)  # nothing shared
            path = export(Path(tmp, "noise.npz"), a[:, :1121], a[:, 1121:1396], a[:, 1396:])
            raw = WG.shared_directions(path, 14, 1000)
            reduced = WG.shared_directions(path, 14, 32)
            self.assertGreater(raw[2]["train rho"][0], 0.8)  # CCA on 256 units per view fits noise
            self.assertLess(reduced[2]["train rho"][0], 0.5)
            self.assertLessEqual(reduced[2]["would keep"], 1)

    def test_a_shared_signal_survives_the_reduction(self):
        rng = np.random.default_rng(2)
        with tempfile.TemporaryDirectory() as tmp:
            a = views(1552, 256, 8, rng, strength=4.0)
            path = export(Path(tmp, "shared.npz"), a[:, :1121], a[:, 1121:1396], a[:, 1396:])
            _, _, stats = WG.shared_directions(path, 14, 32)
            self.assertGreaterEqual(stats["would keep"], 7)
            self.assertTrue(all(x > 0.5 for x in stats["held agreement"][:7]))


def fake_state(labels, n=150):
    G.STATE.clear()
    for subset in G.SUBSETS:
        for i, label in enumerate(labels):
            for kind in ("code", "twin"):
                for v, view in enumerate(("T1", "FLAIR")):
                    G.STATE[f"{subset}/{label}/{kind}/{view}"] = PW.generate(
                        0.3 if kind == "code" else 0.0, 1.0, 10 * i + v, n=n, k=8)


class EndToEnd(unittest.TestCase):
    def test_score_and_compare(self):
        groups = {"refs": ["c16s2", "c20s42"], "c64": ["c64s42", "c64s1", "c64s2"]}
        linear = tuple(r for r in WG.RUNS if r[1] == "linear")
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for g, labels in groups.items():
                fake_state(labels)
                directions = {lab: {k: {"would keep": 3, "units": 8, "variance kept": [], "held agreement": [0.9]}
                                    for k in ("code", "twin")} for lab in labels}
                paths[g] = Path(tmp, f"{g}.json")
                r = WG.score_prepared(paths[g], {"all": 150, "heldout": 150}, directions, labels, jobs=2,
                                      subsamples=2, runs=linear)
                self.assertEqual(len(r["graphs"]), len(G.STATE) * 2)
                self.assertEqual(len(r["B"]), len(G.STATE) * 2)
                for key, e in r["graphs"].items():  # the comparison reads the kernel runs; stand in with linear
                    pass
                for key in list(r["graphs"]):
                    for algo in ("pc", "fci"):
                        lin = f"/{algo}/linear/spline"
                        if key.endswith(lin):
                            r["graphs"][key.replace(lin, f"/{algo}/kernel/single")] = r["graphs"][key]
                paths[g].write_text(json.dumps(r))
                WG.read(paths[g], Path(tmp, f"{g}.txt"))
            c = C.build(paths)
            self.assertIn("age", C.neighbours(c["consensus"]["refs"]["pc"]["all"]["code"]))
            self.assertEqual(set(c["rules"]["W2"]["c64"]), {"pc", "fci"})
            self.assertEqual(c["rules"]["W1"]["c64"]["ptau217"]["need"], 4)
            self.assertEqual(c["rules"]["W1"]["refs"]["ptau217"]["need"], 3)
            self.assertIn("Rule W1", C.text(c))


class Rules(unittest.TestCase):
    def test_tiers_in_shares(self):
        self.assertEqual(C.tier({"linear": 1.0, "kernel": 1.0}), "solid")
        self.assertEqual(C.tier({"linear": 5 / 6, "kernel": 1.0}), "majority")
        self.assertEqual(C.tier({"linear": 4 / 6, "kernel": 1.0}), "inconsistent")
        self.assertEqual(C.tier({"linear": 1.0, "kernel": 1 / 6}), "one test")
        self.assertEqual(C.tier({"linear": 3 / 4, "kernel": 1 / 4}), "one test")

    def test_w1_and_w2(self):
        labels = ["a", "b", "c"]
        rep = {"settings": {"labels": labels}, "B": {}}
        for lab in labels:
            for view in ("T1", "FLAIR"):
                for kind, p in (("code", 1e-3), ("twin", 0.2)):
                    rep["B"][f"all/{lab}/{kind}/{view}/kernel"] = {m: {"age_sex": {"p": p}} for m in C.MARKERS}
        rep["B"]["all/c/code/FLAIR/kernel"]["nfl"]["age_sex"]["p"] = 0.5
        rep["B"]["all/b/code/FLAIR/kernel"]["nfl"]["age_sex"]["p"] = 0.5
        rep["B"]["all/a/code/FLAIR/kernel"]["nfl"]["age_sex"]["p"] = 0.5
        w = C.w1(rep)
        self.assertEqual((w["ptau217"]["code"], w["nfl"]["code"], w["ptau217"]["twin"]), (6, 3, 0))
        self.assertFalse(w["keeps"])  # NfL in 3 of 6, under the 4 needed
        edge = lambda a, b, t: {"a": a, "b": b, "tier": t}  # noqa: E731
        cons = {"refs": {"pc": {"all": {"code": [edge("age", "image", "solid"), edge("mmse", "image", "majority")]}}},
                "c64": {"pc": {"all": {"code": [edge("age", "image", "solid"), edge("nfl", "image", "solid"),
                                                edge("mmse", "image", "one test")]}}}}
        v = C.w2(cons, "c64", "pc")
        self.assertEqual(v["verdict"], "adds markers: nfl; loses: mmse")


class Described(unittest.TestCase):
    def test_image_share_and_part_b(self):
        rep = {"settings": {"labels": ["a"], "subsamples": 4, "markers": ["ptau217"]}, "graphs": {}, "B": {}}
        for view in C.VIEWS:
            for test, run in C.RUNS["pc"].items():
                pairs = ({"age|image": {"-->": 4}, "mmse|image": {"-->": 1, "<->": 1}, "age|nfl": {"-->": 4}}
                         if test == "linear" else {"age|image": {"-->": 2 if view == "T1" else 4}})
                rep["graphs"][f"all/a/code/{view}/{run}"] = {"pairs": pairs}
                for kind in ("code", "twin"):
                    rep["B"][f"all/a/{kind}/{view}/{test}"] = {"ptau217": {
                        "marginal": {"p": 1e-3, "rejected": 0.5},
                        "age_sex": {"p": 0.02 if view == "T1" or kind == "twin" else 1e-3, "rejected": 0.25}}}
        s = C.image_share(rep, "pc", "all", "code")
        self.assertEqual(s["age"], {"linear": 1.0, "kernel": 0.75})
        self.assertEqual(s["mmse"], {"linear": 0.5, "kernel": 0.0})
        self.assertEqual(s["nfl"], {"linear": 0.0, "kernel": 0.0})  # age-NfL is not at the image
        b = C.part_b(rep, "all")["kernel"]["ptau217"]
        self.assertEqual(b["age_sex"]["code"], {"hits": 1, "of": 2, "subsamples": 0.25})
        self.assertEqual((b["marginal"]["twin"]["hits"], b["age_sex"]["twin"]["hits"]), (2, 0))

    def test_chart_share_reads_115b_for_pc_kernel(self):
        graphs = {"settings": {"subsamples": 2, "picks": {"16": "x", "20": "y"}}, "graphs": {}}
        blocks = {"graphs": {}}
        for units in ("16", "20"):
            for view in C.VIEWS:
                key = f"all/{units}/code/{view}"
                for run in ("pc/linear/spline", "fci/linear/spline", "fci/kernel/single"):
                    graphs["graphs"][f"{key}/{run}"] = {"pairs": {"mmse|image": {"<->": 1}}}
                blocks["graphs"][f"{key}/kernel/knowledge@0.01"] = {"f": {"mmse": 0.25 if units == "16" else 0.75}}
        self.assertEqual(C.chart_share(graphs, blocks, "pc", "all", "code")["mmse"], {"linear": 0.5, "kernel": 0.5})
        self.assertEqual(C.chart_share(graphs, blocks, "fci", "all", "code")["mmse"], {"linear": 0.5, "kernel": 0.5})


if __name__ == "__main__":
    unittest.main()
