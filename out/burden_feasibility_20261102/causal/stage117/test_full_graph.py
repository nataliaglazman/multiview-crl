"""Tests for stage 117b's full_graph.py and consensus.py (synthetic data only; causal-learn as installed on the PC).

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
        /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage117/test_full_graph.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "stage115"))  # power_check (check S14's generator)
sys.path.insert(0, str(HERE.parents[0] / "stage112"))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import consensus as C  # noqa: E402
import full_graph as FG  # noqa: E402
import power_check as PW  # noqa: E402

S, G, B = FG.S, FG.G, FG.B
T = G.TABULAR


def at(name):
    return FG.NODES.index(name)


def tabular(n, rng):
    tab = rng.normal(size=(n, 9))
    tab[:, at("male")] = rng.random(n) < 0.5
    return tab


class Marks(unittest.TestCase):
    def test_edge_types(self):
        g = np.zeros((10, 10), dtype=np.int8)
        for i, j, mi, mj in ((0, 6, -1, 1), (8, 9, 1, 1), (2, 8, 2, 1), (4, 5, 2, 2), (5, 7, -1, -1), (6, 7, 1, -1)):
            g[i, j], g[j, i] = mi, mj  # g[a, b] is the mark at a
        self.assertEqual(FG.edges(g), ["age --> nfl", "education o-> mmse", "ptau217 o-o ab42_40",
                                       "ab42_40 --- gfap", "nfl <-- gfap", "mmse <-> image"])
        for t, f in (("-->", "<--"), ("o->", "<-o"), ("<->", "<->"), ("o-o", "o-o"), ("---", "---")):
            self.assertEqual(FG.flip(t), f)
            self.assertEqual(FG.flip(f), t)

    def test_pc_is_stage_117s(self):
        z = PW.generate(0.2, 1.0, 0)
        np.testing.assert_array_equal(FG.discover(z, "pc", "linear", "spline"), S.discover(z, "spline"))


class FCI(unittest.TestCase):
    def test_knowledge_keeps_arrowheads_off_age_sex_and_apoe4(self):
        rng = np.random.default_rng(0)
        n = 500
        tab = tabular(n, rng)
        tab[:, at("age")] = 0.7 * tab[:, at("nfl")] + 0.7 * tab[:, at("gfap")] + 0.5 * rng.normal(size=n)  # a collider
        z = G.normal_scores(np.column_stack([tab, rng.normal(size=(n, 4))]))
        plain = FG.discover(z, "fci", "linear", "single", knowledge=False)
        self.assertTrue((plain[at("age"), :] == 1).any(), "the test needs an arrowhead at age without the knowledge")
        g = FG.discover(z, "fci", "linear", "single")
        for a in ("age", "male", "apoe4"):
            self.assertFalse((g[at(a), :] == 1).any(), f"arrowhead at {a}")
            self.assertFalse((g[at(a), :] == 2).any(), f"circle at {a}")

    def test_adjacencies_are_a_subset_of_pcs(self):
        for d in range(3):
            z = PW.generate(0.3, 1.0, d)
            for mode in ("spline", "single"):
                pc, fci = FG.discover(z, "pc", "linear", mode) != 0, FG.discover(z, "fci", "linear", mode) != 0
                self.assertFalse((fci & ~pc).any(), (d, mode))

    def test_a_hidden_common_cause_reads_as_bidirected(self):
        # education -> MMSE <- L -> image <- sex, with L unmeasured: FCI should read MMSE <-> image
        hits = 0
        for d in range(5):
            rng = np.random.default_rng([117, d])
            n = 500
            tab = tabular(n, rng)
            hidden = rng.normal(size=n)
            tab[:, at("mmse")] = 0.6 * tab[:, at("education")] + 0.6 * hidden + 0.6 * rng.normal(size=n)
            image = np.column_stack([hidden + 0.5 * rng.normal(size=n), tab[:, at("male")] + 0.3 * rng.normal(size=n)]
                                    + [rng.normal(size=n) for _ in range(2)])
            z = G.normal_scores(np.column_stack([tab, image]))
            g = FG.discover(z, "fci", "linear", "spline")
            hits += FG.edge_type(g, at("mmse"), at("image")) == "<->"
        self.assertGreaterEqual(hits, 4)

    def test_kernel_fci_runs(self):
        rng = np.random.default_rng(2)
        n = 160
        tab = tabular(n, rng)
        image = np.column_stack([np.tanh(tab[:, 0]) + 0.3 * rng.normal(size=n) for _ in range(3)])
        z = G.normal_scores(np.column_stack([tab, image]))
        g = FG.discover(z, "fci", "kernel", "single")
        self.assertIn("age --> image", FG.edges(g))


class EndToEnd(unittest.TestCase):
    def test_score_replica_and_consensus(self):
        def prepare(*args):
            G.STATE.clear()
            for subset in G.SUBSETS:
                for u in G.RULED:
                    for kind in ("code", "twin"):
                        for v, view in enumerate(("T1", "FLAIR")):
                            z = PW.generate(0.3 if kind == "code" else 0.0, 1.0, u + v, n=150, k=8)
                            G.STATE[f"{subset}/{u}/{kind}/{view}"] = z
            return {"all": 150, "heldout": 150}, {16: "a", 20: "b"}, {16: {"code": 8}, 20: {"code": 8}}, {}

        real, runs = G.prepare, FG.RUNS
        G.prepare = prepare
        FG.RUNS = tuple(r for r in runs if r[1] == "linear")  # kernel FCI is checked above; too slow for 48 graphs here
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out, ref, summary = Path(tmp, "g.json"), Path(tmp, "blocks.json"), Path(tmp, "s.txt")
                r = FG.score(out, *[None] * 9, jobs=2, subsamples=2)
                self.assertEqual(len(r["graphs"]), 16 * 3)
                old = {}
                for key, z in G.STATE.items():  # 115b's linear graphs through 115b's own code, same subsamples
                    graphs = [B.discover(z[B.subsample(len(z), b)], 0.01, "knowledge", "linear")[0] for b in range(2)]
                    full = B.discover(z, 0.01, "knowledge", "linear")[0]
                    old[f"{key}/linear/knowledge@0.01"] = {**B.summarize(graphs), "full sample": G.edges_of(full, B.NODES)}
                    kernel = {**B.summarize(graphs), "full sample": G.edges_of(full, B.NODES)}  # a stand-in
                    old[f"{key}/kernel/knowledge@0.01"] = kernel
                ref.write_text(json.dumps({"graphs": old}))
                c = FG.replica(r, ref)
                self.assertEqual((c["keys"], c["largest gap"], c["keys with a gap"], c["full-sample graphs equal"]),
                                 (16, 0.0, 0, 16))
                FG.read(out, summary, ref)
                self.assertIn("full-sample graphs equal in 16", summary.read_text())
                for key in list(r["graphs"]):  # the consensus reads fci/kernel/single; stand in with the linear FCI
                    if key.endswith("/fci/linear/spline"):
                        r["graphs"][key.replace("/fci/linear/spline", "/fci/kernel/single")] = r["graphs"][key]
                out.write_text(json.dumps(r))
                cons = C.build(out, ref)
                pcs = cons["consensus"]["pc"]["all"]["code"]
                self.assertTrue(any((e["a"], e["b"]) == ("age", "image") and e["tier"] == "solid" for e in pcs))
                self.assertIn("-- FCI, all", C.text(cons))
        finally:
            G.prepare, FG.RUNS = real, runs


class Consensus(unittest.TestCase):
    def test_tiers_and_marks(self):
        self.assertEqual(C.tier({"linear": 4, "kernel": 4}), "solid")
        self.assertEqual(C.tier({"linear": 3, "kernel": 4}), "majority")
        self.assertEqual(C.tier({"linear": 4, "kernel": 1}), "one test")
        self.assertEqual(C.tier({"linear": 3, "kernel": 2}), "inconsistent")
        self.assertEqual(C.tier({"linear": 2}), "inconsistent")
        self.assertEqual(C.agreed(list(">>>-")), ">")
        self.assertEqual(C.agreed(list(">>--")), "?")
        self.assertEqual(C.normalize("nfl <-- age"), ("age", "nfl", "-->"))
        self.assertEqual(C.normalize("image o-> mmse"), ("mmse", "image", "<-o"))

    def test_consensus_counts_both_sources(self):
        new, old = {}, {}
        for subset in G.SUBSETS:
            for u in G.RULED:
                for kind in ("code", "twin"):
                    for view in ("T1", "FLAIR"):
                        key = f"{subset}/{u}/{kind}/{view}"
                        lin = ["age --> image", "mmse <-> image"] + (["nfl <-- image"] if kind == "code" else [])
                        new[f"{key}/pc/linear/spline"] = {"full sample": lin}
                        old[f"{key}/kernel/knowledge@0.01"] = {"full sample": ["age -> image", "image -> mmse"]}
        edges = {(e["a"], e["b"]): e for e in C.consensus(new, old, "pc", "all", "code")}
        self.assertEqual(edges[("age", "image")]["tier"], "solid")
        self.assertEqual(edges[("age", "image")]["mark"], "-->")
        self.assertEqual(edges[("mmse", "image")]["tier"], "solid")
        self.assertEqual(edges[("mmse", "image")]["mark"], "<-?")  # MMSE's end an arrowhead in 8; the image's split
        self.assertEqual(edges[("nfl", "image")]["tier"], "one test")
        self.assertEqual(edges[("nfl", "image")]["mark"], "<--")
        twin = {(e["a"], e["b"]) for e in C.consensus(new, old, "pc", "all", "twin")}
        self.assertNotIn(("nfl", "image"), twin)


if __name__ == "__main__":
    unittest.main()
