"""Tests for stage 119's sink_graph.py (synthetic data only; causal-learn as installed on the PC).

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage119/test_sink_graph.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parents[0] / "stage115", HERE.parents[0] / "stage112", HERE.parents[1] / "stage90",
          HERE.parents[1], HERE.parents[0] / "stage117", HERE.parents[0] / "stage118", HERE):
    sys.path.insert(0, str(p))
import full_graph as FG  # noqa: E402
import power_check as PW  # noqa: E402
import sink_graph as SG  # noqa: E402

S, G = SG.S, SG.G


def at(name):
    return FG.NODES.index(name)


def collider_at_the_image(n=600, seed=0):
    """MMSE and NfL both cause the image and are independent, so without the sink PC reads mmse --> image <-- nfl."""
    rng = np.random.default_rng(seed)
    tab = rng.normal(size=(n, 9))
    tab[:, at("male")] = rng.random(n) < 0.5
    img = rng.normal(size=(n, 4))
    img[:, 0] += 0.9 * tab[:, at("mmse")] + 0.9 * tab[:, at("nfl")]
    img[:, 1] += 0.6 * tab[:, at("mmse")] - 0.6 * tab[:, at("nfl")]
    return G.normal_scores(np.column_stack([tab, img]))


def skeleton(g):
    return g != 0


class Versions(unittest.TestCase):
    def test_the_knowledge_version_is_stage_117bs(self):
        for kind, mode, z in (("linear", "spline", PW.generate(0.3, 1.0, 1)),
                              ("kernel", "single", PW.generate(0.3, 1.0, 2, n=150, k=8))):
            out = SG.discover(z, kind, mode)
            for algorithm in SG.ALGORITHMS:
                np.testing.assert_array_equal(out[(algorithm, "knowledge")], FG.discover(z, algorithm, kind, mode),
                                              err_msg=f"{algorithm}/{kind}")
        self.assertIs(G.knowledge, SG.BASE)
        self.assertEqual(S.GroupTest.__name__, "GroupTest")

    def test_the_sink_turns_mmse_into_a_child(self):
        z = collider_at_the_image()
        out = SG.discover(z, "linear", "spline")
        before = FG.edges(out[("pc", "knowledge")])
        self.assertIn("mmse --> image", before)  # the test needs an edge out of MMSE without the sink
        for algorithm in SG.ALGORITHMS:
            g = out[(algorithm, "sink")]
            self.assertEqual(SG.out_of(FG.edges(g), "mmse"), [], algorithm)
            self.assertTrue(skeleton(g)[at("mmse")].any(), algorithm)
        np.testing.assert_array_equal(skeleton(out[("pc", "sink")]), skeleton(out[("pc", "knowledge")]))
        self.assertIn("mmse <-- image", FG.edges(out[("pc", "sink")]))
        self.assertNotEqual(SG.out_of(before, "mmse"), [])

    def test_the_sink_keeps_the_other_knowledge(self):
        z = collider_at_the_image(seed=3)
        for algorithm in SG.ALGORITHMS:
            g = SG.discover(z, "linear", "spline")[(algorithm, "sink")]
            for a in ("age", "male", "apoe4"):
                self.assertFalse((g[at(a), :] == 1).any(), f"{algorithm}: arrowhead at {a}")
                self.assertFalse((g[at(a), :] == 2).any(), f"{algorithm}: circle at {a}")

    def test_out_of(self):
        edges = ["age --> mmse", "mmse --> image", "education o-> mmse", "mmse <-> nfl", "mmse <-o gfap", "mmse --- x"]
        self.assertEqual(SG.out_of(edges, "mmse"), ["mmse --> image", "mmse --- x"])


def fake_state(labels, n=150):
    G.STATE.clear()
    for subset in G.SUBSETS:
        for i, label in enumerate(labels):
            for kind in ("code", "twin"):
                for v, view in enumerate(("T1", "FLAIR")):
                    G.STATE[f"{subset}/{label}/{kind}/{view}"] = PW.generate(
                        0.3 if kind == "code" else 0.0, 1.0, 10 * i + v, n=n, k=8)


class EndToEnd(unittest.TestCase):
    def test_score_read_and_replica(self):
        labels = ["c64s42", "c64s1"]
        fake_state(labels)
        pairs = SG.PAIRS
        SG.PAIRS = (("linear", "spline"),)  # the kernel runs stand in with linear copies below
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out, ref = Path(tmp, "s119.json"), Path(tmp, "ref.json")
                r = SG.score_prepared(out, "c64", {"all": 150, "heldout": 150}, labels, {}, jobs=2)
                self.assertEqual(len(r["versions"]["sink"]["graphs"]), len(G.STATE) * 2)
                reference = {"graphs": {f"{key}/{a}/linear/spline": {"full sample": FG.edges(
                    FG.discover(G.STATE[key], a, "linear", "spline"))} for key in G.STATE for a in SG.ALGORITHMS}}
                ref.write_text(json.dumps(reference))
                for v in SG.VERSIONS:
                    g = r["versions"][v]["graphs"]
                    for name in list(g):
                        g[name.replace("/linear/spline", "/kernel/single")] = g[name]
                out.write_text(json.dumps(r))
                c = SG.replica(r, ref)
                self.assertEqual((c["equal"], c["differ"], c["no reference"]), (len(G.STATE) * 2, [], len(G.STATE) * 2))
                cons = Path(tmp, "cons.json")
                SG.read(out, Path(tmp, "s119.txt"), cons, ref)
                text = Path(tmp, "s119.txt").read_text()
                self.assertIn("edges out of a sink: 0", text)
                got = json.loads(cons.read_text())["consensus"]
                self.assertEqual(set(got), set(SG.VERSIONS))
                for algorithm in SG.ALGORITHMS:
                    edges = [f"{e['a']} {e['mark']} {e['b']}" for e in got["sink"][algorithm]["all"]["code"]]
                    self.assertEqual(SG.out_of(edges, "mmse"), [], algorithm)
        finally:
            SG.PAIRS = pairs


if __name__ == "__main__":
    unittest.main()
