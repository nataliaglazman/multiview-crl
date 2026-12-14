"""Stage 176: decode.py's pieces and a toy end-to-end run on the CPU (edge 32, fake tables, 72 subjects).

cd /home/ng24/projects/multiview-crl && /home/ng24/miniconda3/envs/monai_env/bin/python -m unittest \
    out/burden_feasibility_20261102/causal/stage176/test_decode.py
"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
D = HERE.parent.parent
for path in (HERE, HERE.parent / "stage157", HERE.parent / "stage115", HERE.parent / "stage112", D):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import decode as M  # noqa: E402
import train_ae as T  # noqa: E402

EDGE = 32


class Pieces(unittest.TestCase):
    def test_weighted_error_is_stage157_loss(self):
        torch.manual_seed(0)
        model = M.autoencoder(EDGE)
        x = torch.randn(3, 1, EDGE, EDGE, EDGE)
        x[x < 0] = 0
        with torch.no_grad():
            self.assertAlmostEqual(M.weighted_error(model(x), x).item(), T.loss(model, x).item(), places=6)

    def test_decoder_is_stage157_decoder_half(self):
        torch.manual_seed(1)
        a = M.decoder(96)
        torch.manual_seed(1)
        b = M.autoencoder(96).decoder
        self.assertEqual([p.shape for p in a.parameters()], [p.shape for p in b.parameters()])
        self.assertEqual(next(a.parameters()).shape, (64 * 6**3, 20))

    def test_slopes_equal_explicit_residualization(self):
        rng = np.random.default_rng(0)
        n = 50
        w = rng.normal(size=(n, 2))
        x = w @ [0.5, -1.0] + rng.normal(size=n)
        y = rng.normal(size=(n, 7)) + x[:, None]
        xr = M.residualize(x[:, None], w)
        v = np.hstack([xr, xr[rng.permutation(n)], xr[rng.permutation(n)]])
        explicit = M.residualize(y, w).T @ v / float(xr[:, 0] @ xr[:, 0])
        np.testing.assert_allclose(M.slopes(y, w, v), explicit, atol=1e-10)
        ols = np.linalg.lstsq(np.column_stack([np.ones(n), x, w]), y, rcond=None)[0][1]
        np.testing.assert_allclose(M.slopes(y, w, xr)[:, 0], ols, atol=1e-10)

    def test_mean_jacobian_of_a_linear_decoder(self):
        torch.manual_seed(0)
        net = torch.nn.Linear(4, 10)
        dec = M.Decode(net, np.zeros(4, np.float32), np.ones(4, np.float32), "cpu")
        z = np.random.default_rng(0).normal(size=(9, 4)).astype(np.float32)
        np.testing.assert_allclose(M.mean_jacobian(dec, z, batch=4), net.weight.detach().numpy(), atol=1e-4)
        shift = np.array([1, 0, 0, 0], np.float32)
        np.testing.assert_allclose(M.mean_decoded(dec, z, shift) - M.mean_decoded(dec, z),
                                   net.weight.detach().numpy()[:, 0], atol=1e-5)

    def test_cross_half_null_and_signal(self):
        rng = np.random.default_rng(3)
        n, p, units = 800, 400, 6
        loadings = rng.normal(size=(units, p))
        jac = loadings.T

        def world(effect):
            x = rng.normal(size=n)
            w = rng.normal(size=(n, 1))
            f = rng.normal(size=(n, units))
            f[:, 0] += effect * x
            images = f @ loadings + rng.normal(scale=2.0, size=(n, p))
            return x, w, f, images

        plan = M.halvings(n, np.random.default_rng(0), count=5, permutations=60)
        found = {}
        for effect in (0.0, 0.5):
            x, w, f, images = world(effect)
            summary, ceiling = M.cross_half({"C_s1": (jac, f)}, images, x, w, 1.0, plan)
            found[effect] = summary["C_s1"]
            self.assertEqual(len(summary["C_s1"]["halvings"]), 5)
        self.assertLess(abs(found[0.0]["r"]), 0.4)
        self.assertTrue(found[0.5]["above"])
        self.assertGreater(found[0.5]["r"], 0.8)

    def test_rules(self):
        def cell(r, above):
            return {"r": r, "above": above}

        labels = [f"{a}_s{s}" for a in "CA" for s in (42, 1, 2)]
        cells = {x: {label: {view: cell(0.5, True) for view in M.VIEWS} for label in labels}
                 for x in ("age", "sex", "mmse", "nfl")}
        for label in labels:
            for view in M.VIEWS:
                cells["mmse"][label][view] = cell(0.6 if label[0] == "C" else 0.4, label[0] == "C")
                cells["nfl"][label][view] = cell(0.1, label.endswith("s42"))
        cells["age"]["A_s1_own"] = {view: cell(0.0, False) for view in M.VIEWS}
        score = {"cells": cells, "decoders": {label: {view: {"validation_loss": 0.3} for view in M.VIEWS}
                                              for label in labels}}
        out = M.rules(score)
        self.assertTrue(out["G_C"].startswith("passes"))
        self.assertTrue(out["G_A"].startswith("passes"))
        self.assertTrue(out["V_C_mmse"].startswith("shown"))
        self.assertTrue(out["V_A_mmse"].startswith("not shown"))
        self.assertTrue(out["V_C_nfl"].startswith("unresolved"))
        self.assertTrue(out["D_mmse"].startswith("C shows more"))
        self.assertTrue(out["D_age"].startswith("level"))
        cells["age"]["A_s2"]["t1"] = cell(0.0, False)
        out = M.rules(score)
        self.assertTrue(out["G_A"].startswith("fails"))
        self.assertNotIn("D_age", out)


def toy_bank(root, subjects):
    rng = np.random.default_rng(0)
    grid = np.indices((EDGE,) * 3) - (EDGE - 1) / 2
    brain = (grid**2).sum(0) < (0.4 * EDGE) ** 2
    root.mkdir()
    split_of = {}
    for split, ids in subjects.items():
        np.save(root / f"{split}_ids.npy", np.array(ids, dtype=object), allow_pickle=True)
        for view in M.VIEWS:
            x = rng.normal(size=(len(ids), EDGE, EDGE, EDGE)).astype(np.float16) * brain
            np.save(root / f"{split}_{view}.npy", x.astype(np.float16))
        split_of.update({s: split for s in ids})
    return split_of


def toy_tables(root, split_of):
    rng = np.random.default_rng(1)
    rows = {"scans": [], "manifest": [], "demographics": [], "apoe": [], "plasma": [], "mmse": []}
    for i, (s, split) in enumerate(split_of.items()):
        t1, flair = f"{s}_t1.nii.gz", f"{s}_flair.nii.gz"
        rows["scans"].append({"subject": s, "t1_file": t1, "flair_file": flair, "pair_gap_days": "3",
                              "t1_date": "2012-05-01"})
        rows["manifest"].append({"subject": s, "excluded": "0", "t1_file": t1, "flair_file": flair, "split": split})
        rows["demographics"].append({"PTID": s, "PTGENDER": str(1 + i % 2), "PTDOB": f"06/19{40 + i % 30}",
                                     "PTEDUCAT": str(12 + i % 8)})
        rows["apoe"].append({"PTID": s, "GENOTYPE": ("3/3", "3/4", "4/4")[i % 3]})
        rows["plasma"].append({"PTID": s, "EXAMDATE": "2012-05-20", "pT217_F": f"{rng.uniform(0.1, 1):.3f}",
                               "AB42_AB40_F": f"{rng.uniform(0.05, 0.1):.3f}", "NfL_Q": f"{rng.uniform(5, 40):.2f}",
                               "GFAP_Q": f"{rng.uniform(50, 300):.1f}"})
        rows["mmse"].append({"PTID": s, "VISDATE": "2012-04-28", "MMSCORE": str(20 + i % 11)})
    paths = {}
    for name, table in rows.items():
        paths[name] = root / f"{name}.csv"
        with open(paths[name], "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return paths


class EndToEnd(unittest.TestCase):
    def test_toy_run(self):
        subjects = {"train": [f"9{i:02d}_S_{i:04d}" for i in range(40)],
                    "val": [f"8{i:02d}_S_{i:04d}" for i in range(16)],
                    "test": [f"7{i:02d}_S_{i:04d}" for i in range(16)]}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            split_of = toy_bank(tmp / "bank", subjects)
            tables = toy_tables(tmp, split_of)
            rng = np.random.default_rng(2)
            for arm in ("C", "A"):
                np.savez(tmp / f"{arm}.npz", **{f"code_{s}": rng.normal(size=(2, len(ids), M.UNITS)).astype(np.float32)
                                                for s, ids in subjects.items()},
                         **{f"ids_{s}": np.array(ids) for s, ids in subjects.items()})
                M.main(["train", str(tmp / "bank"), str(tmp / f"{arm}.npz"), str(tmp / f"dec_{arm}"), "--seed", "1",
                        "--max-epochs", "3", "--patience", "2", "--device", "cpu"])
                training = json.loads((tmp / f"dec_{arm}" / "training.json").read_text())
                self.assertEqual(set(training["views"]), set(M.VIEWS))
            torch.save({view: M.autoencoder(EDGE).state_dict() for view in M.VIEWS}, tmp / "models.pt")
            argv = ["maps", str(tmp / "score.json"), str(tmp / "maps.npz"), "--bank", str(tmp / "bank"),
                    "--rep", "C_s42", str(tmp / "C.npz"), str(tmp / "dec_C"),
                    "--rep", "A_s42", str(tmp / "A.npz"), str(tmp / "dec_A"),
                    "--own", "A_s42", str(tmp / "A.npz"), str(tmp / "models.pt"),
                    "--halvings", "3", "--permutations", "20", "--min-subjects", "40", "--device", "cpu"]
            for name, path in tables.items():
                argv += [f"--{name}", str(path)]
            M.main(argv)
            score = json.loads((tmp / "score.json").read_text())
            self.assertEqual(score["counts"]["main in the bank"], 72)
            self.assertEqual(set(score["cells"]), {"age", "sex", "mmse", "nfl", "ptau217"})
            for x, cells in score["cells"].items():
                self.assertEqual(set(cells), {"C_s42", "A_s42", "A_s42_own"})
                for label, views in cells.items():
                    for view, cell in views.items():
                        self.assertTrue(np.isfinite(cell["r"]) and np.isfinite(cell["linearization"]), (x, label))
                        self.assertLessEqual(abs(cell["linearization"]), 1 + 1e-9, (x, label, view))
            self.assertTrue(score["rules"]["G_C"].startswith("not read"))
            self.assertNotRegex(json.dumps(score), M.ID_PATTERN)
            maps = np.load(tmp / "maps.npz")
            for key in maps.files:
                self.assertEqual(maps[key].shape, (EDGE,) * 3, key)
                self.assertEqual(maps[key].dtype, np.float16, key)
            self.assertIn("dec_C_mmse_t1", maps.files)
            self.assertIn("vox_age_flair", maps.files)
            self.assertIn("ref_A_t1", maps.files)


if __name__ == "__main__":
    unittest.main()
