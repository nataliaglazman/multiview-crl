"""Stage 183's tests, on stand-ins only (no ADNI data):

    cd causal/stage183 && python -m unittest test_where_lost 2>&1 | tee test.txt
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import region_adni as RA  # noqa: E402
import where_lost as W  # noqa: E402


def first_column_r2(x, y):
    return float(np.corrcoef(np.asarray(x)[:, 0], np.asarray(y))[0, 1] ** 2)


class CellMasks(unittest.TestCase):
    def test_share(self):
        m = np.zeros((8, 8, 8), bool)
        m[:4, :4, :4] = True  # a whole block
        m[4:8, :4, :2] = True  # half a block
        m[:4, 4:8, :1] = True  # a quarter
        cells = W.cell_masks({"X": m}, ["X"])["X"]
        self.assertEqual(cells.shape, (2, 2, 2))
        self.assertTrue(cells[0, 0, 0])
        self.assertTrue(cells[1, 0, 0])
        self.assertFalse(cells[0, 1, 0])
        self.assertEqual(int(cells.sum()), 2)

    def test_real_crops(self):
        cells = W.cell_masks(dict(np.load(HERE / "crops_anat.npz")), W.HOME_CROPS)
        self.assertEqual({c: int(m.sum()) for c, m in cells.items()}, {"CB": 302, "CX": 288, "DG": 52, "MT": 24, "PV": 111, "V": 63})
        self.assertEqual(cells["V"].shape, (24, 24, 24))


class Components(unittest.TestCase):
    def test_matches_stage156(self):
        rng = np.random.default_rng(0)
        train = rng.standard_normal((120, 300)) * rng.uniform(0.5, 3, 300) + 5
        rows = rng.standard_normal((150, 300)) * 2 + 5
        mean, sd = train.mean(0), train.std(0)
        ours, kept = W.components(train, rows, 64)
        theirs = RA.pcs((train - mean) / sd, (rows - mean) / sd)
        self.assertEqual(kept, 300)
        # stage 156's pcs forms its Gram matrix in float32; this one works in float64
        np.testing.assert_allclose(ours, theirs, rtol=1e-3, atol=1e-3)

    def test_constant_features_and_rank(self):
        rng = np.random.default_rng(1)
        train = rng.standard_normal((50, 20))
        train[:, 3] = 2.0
        out, kept = W.components(train, train, 256)
        self.assertEqual(kept, 19)
        self.assertEqual(out.shape, (50, 19))
        self.assertTrue(np.isfinite(out).all())


class Steps(unittest.TestCase):
    @staticmethod
    def views(high, low, hi="MAP", lo="MAP0"):
        out = {v: {"IMG": 0.3} for v in W.VIEWS}
        for s in W.SEEDS:
            for i, v in enumerate(W.VIEWS):
                out[v][f"{hi}_s{s}"] = high[s][i]
                out[v][f"{lo}_s{s}"] = low[s][i]
        return out

    def test_loses_keeps_unresolved(self):
        lo = {s: (0.3, 0.3) for s in W.SEEDS}
        v = self.views({42: (0.2, 0.2), 1: (0.2, 0.25), 2: (0.3, 0.3)}, lo)
        self.assertEqual(W.step_call(v, "MAP", "MAP0", 0.04)["call"], "loses")
        v = self.views({42: (0.29, 0.31), 1: (0.3, 0.3), 2: (0.2, 0.2)}, lo)
        self.assertEqual(W.step_call(v, "MAP", "MAP0", 0.04)["call"], "keeps")
        v = self.views({42: (0.2, 0.31), 1: (0.2, 0.2), 2: (0.31, 0.2)}, lo)
        self.assertEqual(W.step_call(v, "MAP", "MAP0", 0.04)["call"], "unresolved")

    def test_gain_and_missing(self):
        lo = {s: (0.2, 0.2) for s in W.SEEDS}
        v = self.views({42: (0.3, 0.3), 1: (0.25, 0.26), 2: (0.2, 0.2)}, lo, "C64", "CODE")
        self.assertEqual(W.step_call(v, "C64", "CODE", 0.04, gain=True)["call"], "recovers")
        for row in v.values():
            row.pop("C64_s42")
            row.pop("C64_s1")
        self.assertEqual(W.step_call(v, "C64", "CODE", 0.04, gain=True)["call"], "not read")


def stand_in_report(parity_ok=True):
    def entry(img, map0, map_, pool, code, c64, crop="V"):
        views = {}
        for v in W.VIEWS:
            row = {"IMG": img}
            for s in W.SEEDS:
                row.update({f"MAP0_s{s}": map0, f"MAP_s{s}": map_, f"POOL_s{s}": pool, f"CODE_s{s}": code,
                            f"C64_s{s}": c64})
            views[v] = row
        return {"crop": crop, "columns": 1, "views": views, "ref": {v: {} for v in W.VIEWS}}

    targets = {
        "VENT": entry(0.4, 0.4, 0.25, 0.25, 0.24, 0.24),  # the backbone loses it; the code keeps the rest
        "MTL": entry(0.2, 0.2, 0.21, 0.15, 0.1, 0.2, "MT"),  # the backbone keeps it; the code drops it; 64 units recover
        "WMH": entry(0.05, 0.05, 0.05, 0.05, 0.05, 0.05, "PV"),  # not in the scan: not gated
    }
    runs = {f"{W.RUN.format(s)}_trained": {"code_parity": {"min_unit_r": 0.9999, "max_abs": 1e-3}} for s in W.SEEDS}
    parity = {"z_max_abs": 0.0, "own_k1_max_abs": 0.0, "stage158_img_max_abs": 0.0 if parity_ok else 0.01}
    report = {"targets": targets, "parity": parity, "export": {"runs": runs},
              "subjects": {"with_every_measure": 1019}}
    report["verdicts"] = W.verdicts(report, 0.04)
    return report


class Verdicts(unittest.TestCase):
    def test_calls(self):
        v = stand_in_report()["verdicts"]
        self.assertEqual(v["gated"], ["VENT", "MTL"])
        self.assertEqual(v["targets"]["VENT"]["B"]["call"], "loses")
        self.assertEqual(v["targets"]["VENT"]["A"]["call"], "keeps")
        self.assertIsNone(v["targets"]["VENT"]["W"])
        self.assertEqual(v["targets"]["MTL"]["B"]["call"], "keeps")
        self.assertEqual(v["targets"]["MTL"]["A"]["call"], "loses")
        self.assertEqual(v["targets"]["MTL"]["W"]["call"], "recovers")
        self.assertEqual(v["targets"]["MTL"]["P"]["call"], "loses")
        self.assertEqual((v["S183"], v["A183"], v["W183"]), ("yes", "yes", "yes"))
        self.assertFalse(v["targets"]["WMH"]["gate"])

    def test_overall(self):
        self.assertEqual(W.overall(["keeps", "keeps"], "loses", "keeps"), "no")
        self.assertEqual(W.overall(["keeps", "unresolved", "keeps"], "loses", "keeps"), "partly")
        self.assertEqual(W.overall(["loses", "keeps", "keeps"], "loses", "keeps"), "partly")
        self.assertEqual(W.overall([], "loses", "keeps"), "no gated target")

    def test_rules_text(self):
        with tempfile.TemporaryDirectory() as d:
            for ok in (True, False):
                path = Path(d) / "score.json"
                path.write_text(json.dumps(stand_in_report(ok)))
                summary = Path(d) / "rules.txt"
                W.rules(adni=path, summary=summary)
                text = summary.read_text()
                self.assertIsNone(RA.SUBJECT_ID.search(text))
                if ok:
                    self.assertIn("Rule S183: yes", text)
                    self.assertNotIn("PARITY FAILED", text)
                else:
                    self.assertIn("PARITY FAILED", text)
                    self.assertIn("not read (parity failed)", text)

    def test_subject_id_guard(self):
        self.assertIsNotNone(RA.SUBJECT_ID.search('"002_S_0413"'))


class Plumbing(unittest.TestCase):
    def test_network_rows_and_reduce(self):
        import torch

        class Model:
            def eval(self):
                return self

            def _encode(self, x, k, _):
                return torch.cat([x[:, :1, ::4, ::4, ::4], x[:, 1:, ::4, ::4, ::4] ** 2, -x[:, :1, ::4, ::4, ::4]], 1)

        class Pool:
            units = 2

            def eval(self):
                return self

            def pooled(self, h):
                return [p.mean((2, 3, 4)) for p in h.chunk(2)]

            def head(self, p):
                return p * 2

        class Bank:
            def __init__(self, n, seed):
                self.x = torch.from_numpy(np.random.default_rng(seed).standard_normal((n, 2, 2, 24, 24, 24))
                                          .astype(np.float32))

            def __len__(self):
                return len(self.x)

            def images(self, idx, device):
                return torch.cat([self.x[idx, 0], self.x[idx, 1]])

        banks = {"train": Bank(12, 0), "val": Bank(3, 1), "test": Bank(4, 2)}
        mask = np.zeros((6, 6, 6), bool)
        mask[1:3, 2:4, 0:2] = True
        per = W.network_rows(Model(), Pool(), banks, "cpu", {"V": mask}, batch=5)
        self.assertEqual(per["train"]["map_V_T1"].shape, (12, 3 * 8))
        self.assertEqual(per["val"]["code_FLAIR"].shape, (3, 2))
        x = banks["test"].x[2]
        flair = x[1, 0, ::4, ::4, ::4]
        np.testing.assert_allclose(per["test"]["gap_FLAIR"][2, 0], float(flair.mean()), rtol=1e-5)
        np.testing.assert_allclose(per["test"]["code_FLAIR"][2, 0], 2 * float(flair.mean()), rtol=1e-5)
        cells = per["train"]["map_V_T1"][5].reshape(3, 8)
        np.testing.assert_allclose(cells[0], banks["train"].x[5, 0, 0, ::4, ::4, ::4].numpy()[mask], rtol=1e-6)
        arrays, kept = W.reduce_rows(per, stored=6)
        self.assertEqual(arrays["map_V_T1"].shape, (19, 6))
        self.assertEqual(arrays["code_T1"].shape, (19, 2))
        np.testing.assert_allclose(arrays["code_T1"][12:15], per["val"]["code_T1"])
        self.assertEqual(kept["map_V_FLAIR"], 24)

    def test_code_parity(self):
        rng = np.random.default_rng(3)
        sizes = {"train": 6, "val": 2, "test": 3}
        ids = {s: np.array([f"row{s}{i}" for i in range(n)]) for s, n in sizes.items()}
        code = {s: rng.standard_normal((2, n, 4)).astype(np.float32) for s, n in sizes.items()}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run.npz"
            np.savez(path, **{f"code_{s}": code[s] for s in sizes}, **{f"ids_{s}": ids[s] for s in sizes})
            arrays = {"ids": np.concatenate([ids[s] for s in W.SPLITS])}
            for i, v in enumerate(W.VIEWS):
                arrays[f"code_{v}"] = np.concatenate([code[s][i] for s in W.SPLITS])
            r = W.code_parity(arrays, path)
            self.assertEqual(r["max_abs"], 0.0)
            self.assertAlmostEqual(r["min_unit_r"], 1.0)
            arrays["ids"] = arrays["ids"][::-1]
            with self.assertRaises(SystemExit):
                W.code_parity(arrays, path)

    def test_sources_tasks_assemble(self):
        rng = np.random.default_rng(4)
        n, extra = 40, 5
        feats = {f"{c}_{v}": rng.standard_normal((n, 64)) for c in W.HOME_CROPS for v in W.VIEWS}
        codes = {f"C20_s{s}": rng.standard_normal((2, n, 20)) for s in W.SEEDS}
        codes["C64_s42"] = rng.standard_normal((2, n, 64))
        net = {f"map_{c}_{v}": rng.standard_normal((n + extra, 256)) for c in W.HOME_CROPS for v in W.VIEWS}
        net.update({f"pool_{v}": rng.standard_normal((n + extra, 256)) for v in W.VIEWS})
        net.update({f"gap_{v}": rng.standard_normal((n + extra, 64)) for v in W.VIEWS})
        nets = {}
        for s in W.SEEDS:
            nets[(s, True)] = net
            nets[(s, False)] = {k: a for k, a in net.items() if k.startswith("map_")}
        positions = np.arange(extra, n + extra)
        src = W.sources_for(codes, nets, feats, positions)
        self.assertEqual(src[("MAP", 42, "V", "T1")].shape, (n, 64))
        np.testing.assert_array_equal(src[("MAP0", 1, "MT", "FLAIR")], net["map_MT_FLAIR"][extra:, :64])
        self.assertIn(("C64", 42, None, "T1"), src)
        self.assertNotIn(("C64", 1, None, "T1"), src)
        groups = RA.column_groups()
        columns = W.target_columns(groups)
        self.assertEqual(columns["ASYM_H"], ([groups["ASYM"][0]], "MT"))
        self.assertEqual(columns["ASYM_V"], ([groups["ASYM"][1]], "V"))
        self.assertEqual(len(columns["MTL"][0]), 12)
        tasks = W.read_tasks(src, columns)
        for key, j in tasks:
            if key[2] is not None and j != "ref":
                self.assertTrue(any(crop == key[2] and j in cols for cols, crop in columns.values()))
        own = rng.standard_normal((n, 37))
        ref = rng.standard_normal(n)
        r2 = W.readings(src, columns, own, ref, jobs=1, reader=first_column_r2)
        targets = W.assemble(r2, src, columns, own)
        cols, crop = columns["MTL"]
        key = ("MAP", 2, crop, "FLAIR")
        want = RA.weighted([first_column_r2(src[key], own[:, j]) for j in cols], own[:, cols].var(0))
        self.assertAlmostEqual(targets["MTL"]["views"]["FLAIR"]["MAP_s2"], want)
        self.assertNotIn("MAP_s2", [k for k in targets["MTL"]["views"]["FLAIR"] if k.startswith("IMG_")])
        self.assertAlmostEqual(targets["VENT"]["ref"]["T1"]["CODE_s1"], first_column_r2(src[("CODE", 1, None, "T1")], ref))
        self.assertNotIn("PF", targets)
        with_pf = dict(groups, PF=list(range(37, 43)))
        pf_cols = W.target_columns(with_pf)
        self.assertEqual(pf_cols["PF"], (list(range(37, 43)), "CB"))
        pf = rng.standard_normal((n, 6))
        scores = rng.standard_normal((n, 1))
        own_pf = W.pf_own_parts(pf, scores)
        self.assertEqual(own_pf.shape, (n, 6))
        np.testing.assert_allclose(own_pf[:, 2], RA.G.residual(pf[:, 2], scores))
        self.assertEqual(set(targets["DGM"]["views"]["T1"]),
                         {"IMG", "CODE_s42", "CODE_s1", "CODE_s2", "C64_s42"} | {f"{p}_s{s}" for p in ("MAP", "MAP0", "POOL",
                                                                                                         "GAP")
                                                                                  for s in W.SEEDS})


D = HERE.parents[1]
REPO = HERE.parents[3]
for p in (REPO / "out/regional_pilot_20261028/shim", REPO, D):
    if str(p) not in sys.path:
        sys.path.insert(1, str(p))


def fake_bank(root, sizes, size=96, seed=0):
    """A bank in adni_bank.py's layout: a ball of noise per scan, its 'residual' half of it, made-up row names."""
    rng = np.random.default_rng(seed)
    grid = np.indices((size,) * 3) - size / 2 + 0.5
    ball = (grid ** 2).sum(0) < (0.42 * size) ** 2
    for split, n in sizes.items():
        np.save(root / f"{split}_ids.npy", np.array([f"fake{split}{i}" for i in range(n)]))
        for key in ("t1", "flair"):
            x = (rng.standard_normal((n, size, size, size)) * ball).astype(np.float32)
            np.save(root / f"{split}_{key}.npy", x)
            np.save(root / f"{split}_{key}_res.npy", (0.5 * x).astype(np.float32))


class RealNetwork(unittest.TestCase):
    """The real 2 mm architecture through code_audit.load_run on a fake bank: the export's maps are on the 24^3 grid,
    and its codes reproduce adni_width.export's (stage 131's exporter) on the same machine."""

    def test_export_end_to_end(self):
        try:
            import adni_width
            import code_audit
            import torch
        except ImportError as e:  # pragma: no cover
            self.skipTest(f"no training stack: {e}")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            bank = d / "bank"
            bank.mkdir()
            fake_bank(bank, {"train": 6, "val": 2, "test": 2})
            run = d / W.RUN.format(42)
            run.mkdir()
            args = {"seed": "42", "residual": "True", "pool": "tail", "content_units": "20", "remainder_units": "None",
                    "bank": str(bank), "real": "True", "t1key": "t1", "gauge": "batch"}
            (run / "report.json").write_text(json.dumps({"args": args}))
            _, model, pool, _, _ = code_audit.load_run(run, "cpu", trained=False)
            with torch.no_grad():
                for p in model.parameters():
                    p.mul_(1.1)
            torch.save({"model": model.state_dict(), "pool": pool.state_dict(), "step": 20000}, run / "model.pt")
            adni_width.export(d / "exports", [run])
            W.export(d / "work", [run], exports=d / "exports", batch=4)
            facts = json.loads((d / "work" / "export_facts.json").read_text())
            parity = facts["runs"][f"{run.name}_trained"]["code_parity"]
            self.assertGreater(parity["min_unit_r"], 0.99999)
            self.assertLess(parity["max_abs"], 1e-4)
            self.assertEqual(facts["cells"], {"CB": 302, "CX": 288, "DG": 52, "MT": 24, "PV": 111, "V": 63})
            tr = np.load(d / "work" / f"{run.name}_trained.npz")
            un = np.load(d / "work" / f"{run.name}_untrained.npz")
            self.assertEqual(tr["map_MT_T1"].shape, (10, 5))
            self.assertEqual(tr["pool_FLAIR"].shape, (10, 5))
            self.assertEqual(tr["code_T1"].shape, (10, 20))
            self.assertEqual(un["gap_T1"].shape, (10, 64))
            self.assertNotIn("code_T1", un.files)
            self.assertFalse(np.allclose(tr["gap_T1"], un["gap_T1"]))
            np.testing.assert_array_equal(tr["ids"], np.concatenate([np.load(bank / f"{s}_ids.npy") for s in W.SPLITS]))


class Simulation(unittest.TestCase):
    def test_sources(self):
        y, s = W.simulated_sources(1, 100, 0.3)
        self.assertEqual(s["one"].shape, (100, 64))
        self.assertEqual(s["wide"].shape, (100, 64))
        np.testing.assert_array_equal(s["wide"][:, :20], s["narrow"])
        self.assertEqual(len(y), 100)

    def test_margin_choice(self):
        levels = {"0.3": {"false_loss": {f"{m:.2f}": (0.1 if m < 0.04 else 0.02) for m in W.CANDIDATES},
                          "null_q95_abs": 0.035}}
        self.assertEqual(W.chosen_margin(levels), 0.04)
        levels["0.3"]["null_q95_abs"] = 0.2
        self.assertIsNone(W.chosen_margin(levels))

    def test_margin_matches_simulation(self):
        path = HERE / "sim.json"
        if path.exists():
            self.assertEqual(W.MARGIN, json.loads(path.read_text())["margin"])


if __name__ == "__main__":
    unittest.main()
