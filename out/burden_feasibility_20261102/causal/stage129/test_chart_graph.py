"""Tests for stage 129's chart_graph.py (synthetic data only). The chart step uses the committed adni_width.py (the
cluster's copy), loaded from git, not the working copy.

    PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. OMP_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest out/burden_feasibility_20261102/causal/stage129/test_chart_graph.py
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
for p in (HERE.parents[0] / "stage115", HERE.parents[0] / "stage112", HERE.parents[1] / "stage90", HERE.parents[1],
          HERE.parents[0] / "stage117", HERE.parents[0] / "stage118", HERE.parents[0] / "stage119",
          HERE.parents[0] / "stage121", HERE.parents[0] / "stage124", HERE.parents[0] / "stage126", HERE):
    sys.path.insert(0, str(p))
TMP = tempfile.mkdtemp()
_src = subprocess.run(["git", "show", "HEAD:out/burden_feasibility_20261102/adni_width.py"], cwd=ROOT,
                      capture_output=True, text=True, check=True).stdout
Path(TMP, "adni_width.py").write_text(_src)
_spec = importlib.util.spec_from_file_location("adni_width", Path(TMP, "adni_width.py"))
AW = importlib.util.module_from_spec(_spec)
sys.modules["adni_width"] = AW
_spec.loader.exec_module(AW)
import chart_graph as CG  # noqa: E402
import test_wide_graph as TW  # noqa: E402

S, G, SP, WG, W = CG.S, CG.G, CG.SP, CG.WG, CG.W
N_TRAIN, N_VAL = 1121, 275


def fake_export(path, units, shared, seed):
    a = TW.views(1552, units, shared, np.random.default_rng(seed), strength=3.0)
    return TW.export(path, a[:, :N_TRAIN], a[:, N_TRAIN:N_TRAIN + N_VAL], a[:, N_TRAIN + N_VAL:])


def save_chart(directory, label, reduced, u, epochs=60):
    """adni_width.chart's steps (committed copy) with few epochs and one restart."""
    d = np.load(reduced)
    train, held = d["code_train"].astype(np.float64), AW.heldout_of(d).astype(np.float64)
    _, rows, codes = AW.chart_widths(train, held, [u], 1, "cpu", agree_on="unseen", epochs=epochs, patience=20)
    out = Path(directory) / "charts" / f"{label}_u{u}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, code_train=codes[u][0], code_heldout=codes[u][1], meta=json.dumps({"parent": label, "units": u}))
    return out


class Reduce(unittest.TestCase):
    def test_it_is_stage_118s_reduction(self):
        with tempfile.TemporaryDirectory() as tmp:
            for units in (64, 256):
                path = fake_export(Path(tmp, f"c{units}.npz"), units, 12, units)
                kept = CG.reduce(path, Path(tmp, f"r{units}.npz"))
                self.assertEqual(len(kept), 2)
                r = np.load(Path(tmp, f"r{units}.npz"))
                self.assertEqual(r["code_train"].shape, (2, N_TRAIN, 32))
                self.assertEqual(r["code_test"].shape[1], 1552 - N_TRAIN - N_VAL)
                ours = WG.shared_directions(Path(tmp, f"r{units}.npz"), 14, 1000)  # no second reduction
                theirs = WG.shared_directions(path, 14, 32)
                # the same subspace; CCA's ridge acts on standardized components here, on raw ones in stage 118
                a, b = np.array(ours[2]["train rho"]), np.array(theirs[2]["train rho"])
                self.assertEqual((a > 0.5).sum(), (b > 0.5).sum())
                np.testing.assert_allclose(a[a > 0.5], b[b > 0.5], atol=2e-3)


class EndToEnd(unittest.TestCase):
    def test_chart_prepare_score_and_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            ids = (np.array([f"s{i}" for i in range(N_TRAIN)]), np.array([f"h{i}" for i in range(1552 - N_TRAIN)]))
            rng = np.random.default_rng(5)
            rows = {s: rng.normal(size=len(G.TABULAR)) for s in np.concatenate(ids)}
            rows = {s: v for i, (s, v) in enumerate(rows.items()) if i % 6 == 0}  # a small cohort with every node
            refs = {}
            for g, units in (("c64", 64), ("c256", 256)):
                labels = [f"{g}s42"]
                codes = {lb: fake_export(d / f"{lb}.npz", units, 22, 1) for lb in labels}
                floors = {lb: fake_export(d / f"{lb}_twin.npz", units, 2, 2) for lb in labels}
                for lb in labels:
                    CG.reduce(codes[lb], d / "reduced" / f"{lb}.npz")
                for u in CG.UNITS:
                    charts = {lb: save_chart(d, lb, d / "reduced" / f"{lb}.npz", u) for lb in labels}
                    with mock.patch.object(G.A, "representations", lambda *a: (None, ids)), \
                            mock.patch.object(G, "tabular", lambda *a: (rows, {"main": len(rows)})):
                        counts, info = CG.prepare(["x"] * 6, codes, floors, charts, u)
                    self.assertEqual(G.STATE[f"all/{labels[0]}/code/T1"].shape[1], len(G.TABULAR) + u)
                    self.assertEqual(G.STATE[f"all/{labels[0]}/twin/T1"].shape[1], len(G.TABULAR) + u)
                    r = CG.score(d, g, u, counts, labels, info, jobs=4, subsamples=2)
                    self.assertEqual(r["settings"]["units"], u)
                (d / "s126" / g).mkdir(parents=True)
                (d / "s126" / g / "s126.json").write_text(json.dumps({"B": r["B"]}))
                refs[g] = d / f"ref_{g}.json"
                refs[g].write_text(json.dumps({"B": r["B"]}))
            CG.read(d, d / "s129.txt")
            self.assertTrue((d / "c64_u14" / "s129_consensus.json").exists())
            ae = d / "ae.json"
            ae.write_text(json.dumps({"B": {f"all/ae64/code/{v}/kernel": {m: {"age_sex": {"p": p}} for m, p in
                                                                         (("ptau217", 1e-3), ("ab42_40", 0.05),
                                                                          ("nfl", 1e-3), ("gfap", 1e-3))}
                                            for v in CG.VIEWS}}))
            rep = CG.rules(d, refs, d / "s126", ae, d / "rules.txt")
            self.assertEqual(set(rep), set(CG.names()))
            for v in rep.values():
                self.assertIn(v["K"], ("restored", "not restored", "partly"))
                self.assertIn(v["M"], ("not shown", "ab42_40"))


if __name__ == "__main__":
    unittest.main()
