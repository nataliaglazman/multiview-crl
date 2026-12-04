"""Tests for stage 121's spline_graph.py (synthetic data only; causal-learn as installed on the PC).

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage121/test_spline_graph.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parents[0] / "stage115", HERE.parents[0] / "stage112", HERE.parents[1] / "stage90", HERE.parents[1],
          HERE.parents[0] / "stage117", HERE.parents[0] / "stage118", HERE.parents[0] / "stage119", HERE):
    sys.path.insert(0, str(p))
import full_graph as FG  # noqa: E402
import power_check as PW  # noqa: E402
import spline_graph as SP  # noqa: E402

S, G = SP.S, SP.G


def at(name):
    return FG.NODES.index(name)


class Encoding(unittest.TestCase):
    def test_columns_per_node(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=500)
        np.testing.assert_allclose(SP.flexible(x), S.rcs(x), atol=1e-12)  # a continuous node: stage 117's age spline
        self.assertEqual(SP.flexible((rng.random(500) < 0.5).astype(float)).shape, (500, 1))
        self.assertEqual(SP.flexible(rng.binomial(2, 0.3, 500).astype(float)).shape, (500, 2))
        mmse = np.minimum(30, np.round(27 + 2.5 * rng.normal(size=500)))  # a ceiling: a third or more at 30
        f = SP.flexible(G.normal_scores(mmse[:, None])[:, 0])
        self.assertTrue(np.isfinite(f).all())
        self.assertGreaterEqual(f.shape[1], 2)

    def test_same_as_stage_117_when_only_age_and_sex_are_given(self):
        z = PW.generate(0.3, 1.0, 3)
        old, new = S.GroupTest(S.blocks_of(z, "spline"), "linear"), SP.FlexibleTest(z)
        for i, j, cond in ((at("nfl"), S.IMAGE, ()), (at("nfl"), S.IMAGE, (0, 1)), (at("gfap"), at("mmse"), (0,)),
                           (0, S.IMAGE, (1,))):
            self.assertAlmostEqual(new(i, j, cond), old(i, j, cond), places=10)

    def test_it_removes_a_non_linear_confounder_and_keeps_a_real_link(self):
        cond = (0, 1, at("gfap"))
        rates = {}
        for name in ("N1", "N2"):
            gamma, kappa = SP.SCENARIOS[name]
            p = [(S.GroupTest(S.blocks_of(z, "spline"), "linear")(at("nfl"), S.IMAGE, cond),
                  SP.FlexibleTest(z)(at("nfl"), S.IMAGE, cond))
                 for z in (SP.generate(gamma, kappa, d) for d in range(30))]
            rates[name] = (np.mean([a < 0.01 for a, _ in p]), np.mean([b < 0.01 for _, b in p]))
        self.assertGreaterEqual(rates["N1"][0], 0.5, rates)  # linear adjustment for GFAP leaves the dependence
        self.assertLessEqual(rates["N1"][1], 0.1, rates)  # flexible adjustment removes it
        self.assertGreaterEqual(rates["N2"][1], 0.8, rates)  # and a real link stays


class Discover(unittest.TestCase):
    def test_modes(self):
        z = SP.generate(0.0, 1.0, 1)
        for algorithm in SP.ALGORITHMS:
            np.testing.assert_array_equal(SP.discover(z, algorithm, "spline"), FG.discover(z, algorithm, "linear", "spline"))
            g = SP.discover(z, algorithm, "allspline")
            self.assertEqual(S.GroupTest.__name__, "GroupTest")
            for a in ("age", "male", "apoe4"):
                self.assertFalse((g[at(a), :] == 1).any(), f"{algorithm}: arrowhead at {a}")


def fake_state(labels, n=150):
    G.STATE.clear()
    for subset in G.SUBSETS:
        for i, label in enumerate(labels):
            for kind in ("code", "twin"):
                for v, view in enumerate(("T1", "FLAIR")):
                    G.STATE[f"{subset}/{label}/{kind}/{view}"] = SP.generate(0.3 if kind == "code" else 0.0, 1.0,
                                                                             10 * i + v, n=n, k=8)


class EndToEnd(unittest.TestCase):
    def test_score_read_and_rules(self):
        labels = ["c64s42", "c64s1", "c64s2"]
        fake_state(labels)
        with tempfile.TemporaryDirectory() as tmp:
            out, ref, kern = Path(tmp, "s121.json"), Path(tmp, "ref.json"), Path(tmp, "kernel.json")
            r = SP.score_prepared(out, "c64", {"all": 150, "heldout": 150}, labels, {}, jobs=2, subsamples=3)
            self.assertEqual(len(r["graphs"]), len(G.STATE) * 4)
            spline = {k: v for k, v in r["graphs"].items() if k.endswith("/linear/spline")}
            ref.write_text(json.dumps({"graphs": spline}))
            self.assertEqual(SP.replica(r, ref), {"equal": len(G.STATE) * 2, "differ": []})
            kernel = {k.replace("/linear/spline", "/kernel/single"): {"full sample": v["full sample"]}
                      for k, v in spline.items()}
            kern.write_text(json.dumps({"graphs": kernel}))
            SP.read(out, Path(tmp, "s121.txt"), ref)
            self.assertIn("replica (spline runs against the earlier run): 48 equal, 0 differ",
                          Path(tmp, "s121.txt").read_text())
            rep = SP.rules(Path(tmp, "rules.json"), {"c64": out}, {"c64": kern}, summary=Path(tmp, "rules.txt"))
            self.assertIn(rep["F1"]["groups"]["c64"]["state"], ("survives", "partly", "artefact"))
            self.assertIn(rep["F2"]["verdict"], ("survives", "mixed", "artefact"))
            self.assertEqual(set(rep["consensus"]["c64"]), set(SP.MODES))


if __name__ == "__main__":
    unittest.main()
