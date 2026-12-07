"""Tests for stage 132's confounding_wide.py on stage 122's toy subjects (no ADNI data), with toy wide codes added.

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage132/test_confounding_wide.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parents[1] / "stage90", HERE.parents[0] / "stage118", HERE.parents[0] / "stage117",
          HERE.parents[0] / "stage122", HERE):
    sys.path.insert(0, str(p))  # the pinned adni_anchors.py and adni_confounding.py (this folder's) come first
import adni_anchors as A  # noqa: E402
import confounding_wide as CW  # noqa: E402
import test_stage122 as T122  # noqa: E402  (stage 122's toy subjects)


def widen(src, dst, units, seed):
    """A toy wide export: the toy code's 12 units plus noise units."""
    d = dict(np.load(src))
    rng = np.random.default_rng(seed)
    for sp in A.SPLITS:
        c = d[f"code_{sp}"]
        d[f"code_{sp}"] = np.concatenate([c, rng.normal(size=c.shape[:2] + (units - c.shape[2],))], axis=2).astype(np.float32)
    np.savez(dst, **d)
    return dst


class Directions(unittest.TestCase):
    def test_they_are_stage_118s(self):
        import wide_graph as WG
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            T122.toy(tmp)
            for units in (64, 256):
                path = widen(tmp / "toy16.npz", tmp / f"w{units}.npz", units, units)
                d = np.load(path)
                for width in CW.WIDTHS:
                    mine = CW.shared_directions(d["code_train"], A.heldout_codes(d), width)
                    theirs = WG.shared_directions(path, width, 32)
                    np.testing.assert_allclose(mine[0], theirs[0], atol=1e-10)
                    np.testing.assert_allclose(mine[1], theirs[1], atol=1e-10)


class EndToEnd(unittest.TestCase):
    def test_score_and_rules(self):
        picks = A.PICKS
        A.PICKS = {16: ("toy16", 7), 20: ("toy20", 9), 32: ("toy32", 9)}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                T122.toy(tmp)
                for name in ("toy32", "toy32_floor"):
                    (tmp / f"{name}.npz").write_bytes((tmp / f"{name.replace('32', '20')}.npz").read_bytes())
                codes = {k: tmp / f"{k}.npz" for k in ("toy16", "toy20", "toy32")}
                floors = {k: tmp / f"{k}_floor.npz" for k in ("toy16", "toy20", "toy32")}
                for units in (64, 512):
                    codes[f"c{units}s42"] = widen(tmp / "toy16.npz", tmp / f"c{units}.npz", units, units)
                floors["c64s42"] = widen(tmp / "toy16_floor.npz", tmp / "c64_floor.npz", 64, 1)
                kw = dict(seeds=3, jobs=2, adnimerge=tmp / "adnimerge.csv")
                CW.score(tmp / "score.json", tmp / "anchors.csv", None, None, codes, floors, [tmp / "charts"], None,
                         ["c64s42", "c512s42"], **kw)
                r = json.loads((tmp / "score.json").read_text())
                g = r["effects"]["all"]["rbf"]["G"]
                for key in ("c64s42_d32/code/T1", "c64s42_d14/twin/FLAIR", "c512s42_d32/code/FLAIR", "20/chart/T1"):
                    self.assertIn(key, g)
                self.assertNotIn("c512s42_d32/twin/T1", g)
                self.assertEqual(r["describe"]["all"]["sets"]["c64s42_d32/code/T1"], 32)
                # the replica: the same benchmark without the wide sets gives stage 112b's sets identical shares
                base = {k: v for k, v in codes.items() if not k.startswith("c")}
                CW.score(tmp / "base.json", tmp / "anchors.csv", None, None, base,
                         {k: v for k, v in floors.items() if k in base}, [tmp / "charts"], None, [], **kw)
                rep = CW.rules(tmp / "score.json", tmp / "base.json", tmp / "rules.txt")
                self.assertEqual(rep["replica"]["differ"], [])
                self.assertGreater(rep["replica"]["equal"], 0)
                self.assertIn(rep["W"][64]["verdict"], ("wider removes more", "the same", "wider removes less",
                                                        "unresolved"))
                self.assertIn(64, rep["T"])
                self.assertNotIn(512, rep["T"])
        finally:
            A.PICKS = picks


if __name__ == "__main__":
    unittest.main()
