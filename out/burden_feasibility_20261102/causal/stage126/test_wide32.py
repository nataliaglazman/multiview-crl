"""Tests for stage 126's wide32.py (synthetic data only; causal-learn as installed on the PC).

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage126/test_wide32.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parents[0] / "stage115", HERE.parents[0] / "stage112", HERE.parents[1] / "stage90", HERE.parents[1],
          HERE.parents[0] / "stage117", HERE.parents[0] / "stage118", HERE.parents[0] / "stage119",
          HERE.parents[0] / "stage121", HERE.parents[0] / "stage124", HERE):
    sys.path.insert(0, str(p))
import test_wide_graph as TW  # noqa: E402  (stage 118's fake exports)
import wide32 as W  # noqa: E402

S, G, SP, WG = W.S, W.G, W.SP, W.WG


class Directions(unittest.TestCase):
    def test_the_first_14_are_stage_118s(self):
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            for units in (64, 256):
                a = TW.views(1552, units, 12, rng, strength=3.0)
                path = TW.export(Path(tmp, f"c{units}.npz"), a[:, :1121], a[:, 1121:1396], a[:, 1396:])
                narrow = WG.shared_directions(path, 14, 32)
                wide = WG.shared_directions(path, W.WIDTH, W.COMPONENTS)
                self.assertEqual(wide[0].shape[2], 32)
                np.testing.assert_allclose(wide[0][..., :14], narrow[0], atol=1e-10)
                np.testing.assert_allclose(wide[1][..., :14], narrow[1], atol=1e-10)
                self.assertEqual(wide[2]["train rho"][:14], narrow[2]["train rho"])
                ref = Path(tmp, "ref.json")
                ref.write_text(json.dumps({"directions": {"x": {"code": narrow[2]}}}))
                self.assertEqual(W.replica({"x": {"code": wide[2]}}, ref), {"equal": 1, "differ": []})


def fill(labels, n=150, n_held=60, k=32):
    G.STATE.clear()
    for s, m in (("all", n), ("heldout", n_held)):
        for i, label in enumerate(labels):
            for kind in ("code", "twin"):
                for v, view in enumerate(W.VIEWS):
                    G.STATE[f"{s}/{label}/{kind}/{view}"] = SP.generate(0.3 if kind == "code" else 0.0, 1.0,
                                                                         10 * i + v + (s == "heldout"), n=m, k=k)


class EndToEnd(unittest.TestCase):
    def test_score_read_and_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            refs, cons, spl = {}, {}, {}
            for g, labels in (("c64", ["c64s42", "c64s1"]), ("c256", ["c256s42"])):
                fill(labels)
                directions = {label: {kind: {"train rho": [0.9] * 32, "held agreement": [0.5] * 32, "null95": [0.1] * 32,
                                             "would keep": 14} for kind in ("code", "twin")} for label in labels}
                r = W.score(d, g, {"all": 150, "heldout": 60}, labels, directions, jobs=4, subsamples=3)
                self.assertEqual(len(r["B"]), len(G.STATE) * 2)
                for f in ("s126.json", "s126_spline.json", "s126_sink.json"):
                    self.assertTrue((d / g / f).exists(), f)
                refs[g] = d / f"ref_{g}.json"  # stage 118's layout: 14 directions and part B
                refs[g].write_text(json.dumps({"directions": {lb: {k: {"train rho": [0.9] * 14} for k in ("code", "twin")}
                                                              for lb in labels}, "B": r["B"]}))
            W.read(d, d / "s126.txt", refs)
            text = (d / "s126.txt").read_text()
            self.assertIn("replica (first 14 directions' training rho against stage 118): 4 equal, 0 differ", text)
            for g in ("c64", "c256"):
                cons[g], spl[g] = d / g / "s126_consensus.json", d / g / "s126_spline.json"
                self.assertTrue(cons[g].exists())
            ae = d / "ae.json"
            ae.write_text(json.dumps({"B": {f"all/ae64/code/{v}/kernel": {m: {"age_sex": {"p": p}} for m, p in
                                                                         (("ptau217", 1e-3), ("ab42_40", 0.05),
                                                                          ("nfl", 1e-3), ("gfap", 0.02))}
                                            for v in W.VIEWS}}))
            rep = W.rules(d, refs, cons, spl, ae, d / "rules.txt")
            for g in ("c64", "c256"):
                self.assertEqual(rep["replica"][g]["differ"], [])
                m = rep["M"][g]["markers"]
                self.assertTrue(all(not v["added"] for v in m.values()))  # the same B at 14 and 32: nothing added
                self.assertTrue(m["ab42_40"]["autoencoder lacks it"])
                self.assertTrue(m["gfap"]["autoencoder lacks it"])
                self.assertFalse(m["nfl"]["autoencoder lacks it"])
                self.assertEqual(rep["M"][g]["verdict"], "nothing new")
                self.assertIn(rep["D"][g]["verdict"].split(",")[0], ("none", "ptau217", "ab42_40", "nfl", "gfap"))


if __name__ == "__main__":
    unittest.main()
