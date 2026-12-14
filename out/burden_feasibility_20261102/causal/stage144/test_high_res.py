"""Tests for stage 144's train_ae.py and high_res.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage144/test_high_res.py
"""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned copies come first
import high_res as H  # noqa: E402
import own_parts as O  # noqa: E402
import shared_measures as SM  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Autoencoder(unittest.TestCase):
    def test_only_the_input_size_changes(self):
        import torch

        new = load("train_ae", HERE / "train_ae.py")
        old = load("train120", HERE.parent / "stage120" / "train.py")
        a, b = new.Autoencoder(), old.Autoencoder()
        shapes_a = {k: tuple(v.shape) for k, v in a.state_dict().items()}
        shapes_b = {k: tuple(v.shape) for k, v in b.state_dict().items()}
        self.assertEqual(set(shapes_a), set(shapes_b))
        differ = {k for k in shapes_a if shapes_a[k] != shapes_b[k]}
        self.assertEqual(differ, {"encoder.9.weight", "decoder.0.weight", "decoder.0.bias"})  # the two linear maps
        self.assertEqual(shapes_a["encoder.9.weight"], (14, 64 * 6**3))
        x = torch.zeros(2, 1, 96, 96, 96)
        self.assertEqual(tuple(a.encoder(x).shape), (2, 14))
        self.assertEqual(tuple(a(x).shape), (2, 1, 96, 96, 96))

    def test_a_tiny_training_run(self):
        new = load("train_ae2", HERE / "train_ae.py")
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            bank, out = Path(tmp) / "bank", Path(tmp) / "out"
            bank.mkdir()
            for split, n in (("train", 3), ("val", 2), ("test", 2)):
                np.save(bank / f"{split}_ids.npy", np.array([f"{split}{i}" for i in range(n)], dtype=object),
                        allow_pickle=True)
                for view in ("t1", "flair"):
                    vol = np.zeros((n, 96, 96, 96), dtype=np.float32)
                    vol[:, 30:66, 30:66, 30:66] = rng.normal(size=(n, 36, 36, 36))
                    np.save(bank / f"{split}_{view}.npy", vol)
            new.train(bank, out, seed=42, max_epochs=2, patience=1, device="cpu")
            d = np.load(out / "trained.npz")
            self.assertEqual(d["code_train"].shape, (2, 3, 14))
            self.assertEqual(d["code_test"].shape, (2, 2, 14))
            info = json.loads((out / "training.json").read_text())
            self.assertEqual(info["edge"], 96)
            self.assertIn(info["views"]["t1"]["stopped"], ("cap", "patience"))


class Verdicts(unittest.TestCase):
    def test_g2_j2_o2_and_c(self):
        s = lambda p, lo, hi: {"point": p, "lo": lo, "hi": hi}  # noqa: E731
        self.assertEqual(H.verdict_g2(s(0.05, 0.02, 0.08)), "the gap grows")
        self.assertEqual(H.verdict_g2(s(0.05, -0.01, 0.08)), "unresolved")
        self.assertEqual(H.verdict_g2(s(-0.05, -0.08, -0.02)), "the gap shrinks")
        self.assertEqual(H.verdict_g2(s(0.005, -0.02, 0.02)), "level")
        self.assertEqual(H.verdict_j2(s(0.03, 0.01, 0.05)), "the code adds")
        self.assertEqual(H.verdict_j2(s(0.005, -0.015, 0.015)), "adds nothing")
        self.assertEqual(H.verdict_j2(s(0.005, -0.03, 0.04)), "partly")
        self.assertEqual(H.verdict_o2(s(-0.05, -0.08, -0.02)), "reconstruction falls behind")
        self.assertEqual(H.verdict_o2(s(0.0, -0.02, 0.02)), "no difference")
        self.assertEqual(H.verdict_o2(s(0.02, -0.01, 0.05)), "partly")
        stop = lambda a, b: {"views": {"t1": {"stopped": a}, "flair": {"stopped": b}}}  # noqa: E731
        self.assertTrue(H.precondition_c(stop("patience", "patience")))
        self.assertFalse(H.precondition_c(stop("patience", "cap")))


def stand_in(n_train=260, n_held=120, seed=0):
    """Eight shared factors at each resolution; the 3 mm autoencoder holds them all, the 2 mm one misses two."""
    rng = np.random.default_rng(seed)
    n = n_train + n_held
    f, style = rng.normal(size=(n, 8)), rng.normal(size=(n, 2))
    reps = {}

    def put(label, x):
        views = np.stack([np.tanh(0.5 * x) + 0.05 * rng.normal(size=x.shape) for _ in H.VIEWS])
        reps[label] = ("code", x.shape[1], None, views[:, :n_train], views[:, n_train:])

    for res in H.RES:
        for c in H.codes_of(res):
            x = np.column_stack([f, 0.3 * rng.normal(size=(n, 12))])
            put(c, x @ np.linalg.qr(rng.normal(size=(20, 20)))[0])
    put("ae64", np.column_stack([f, style, 0.3 * rng.normal(size=(n, 4))]))
    put("ae96", np.column_stack([f[:, 2:], style, 0.3 * rng.normal(size=(n, 6))]))
    return reps


class Comparisons(unittest.TestCase):
    def test_c1_sees_a_gap_that_grows(self):
        reps = stand_in()
        groups = ["2D" if i % 3 else "3D" for i in range(120)]
        out = H.c1(reps, H.T.counts_of(120, boot_n=60), groups)
        self.assertLess(out["G"]["3mm"]["point"], 0.03)
        self.assertGreater(out["G"]["2mm"]["point"], 0.08)
        self.assertEqual(H.verdict_g2(out["dG"]), "the gap grows")
        self.assertEqual(set(out["flair_groups"]["2mm"]), {"2D", "3D"})
        self.assertIn("3mm_s42 <- ae64", out["P"])

    def test_d_statistics(self):
        rng = np.random.default_rng(1)
        m, b = 30, 40
        r2, boot = {}, {}
        for res, ae_shift in (("3mm", 0.0), ("2mm", -0.06)):
            for lab in H.codes_of(res) + [H.AE[res]]:
                shift = ae_shift if lab == H.AE[res] else 0.0
                for v in H.VIEWS:
                    base = np.full(m, 0.2) + shift + 0.002 * rng.normal(size=m)
                    r2.setdefault(lab, {})[v] = {"kernel": base, "linear": base}
                    boot[(lab, v)] = base + 0.01 * rng.normal(size=(b, m))
        for img in H.IMAGE.values():
            for v in H.VIEWS:
                r2.setdefault(img, {})[v] = {"kernel": np.r_[np.full(20, 0.3), np.full(10, 0.05)], "linear": None}
        out = H.d_statistics(r2, boot, m)
        self.assertEqual(out["readable"], 20)
        self.assertAlmostEqual(out["D"]["3mm"]["point"], 0.0, places=2)
        self.assertEqual(H.verdict_o2(out["D"]["2mm"]), "reconstruction falls behind")

    def test_c3_scores_whole_measures_alongside_own_parts(self):
        rng = np.random.default_rng(3)
        n_train, n_held, n_measures = 80, 40, 12
        x_train = rng.normal(size=(n_train, n_measures))
        x_held = rng.normal(size=(n_held, n_measures))
        reps = stand_in(n_train, n_held, seed=4)
        for label in H.IMAGE.values():
            all_x = np.concatenate([x_train, x_held])
            features = np.column_stack([all_x, rng.normal(size=(n_train + n_held, 8))])
            views = np.stack([features + 0.01 * rng.normal(size=features.shape) for _ in H.VIEWS])
            reps[label] = ("image", features.shape[1], None, views[:, :n_train], views[:, n_train:])
        names = [f"measure_{i}" for i in range(n_measures)]
        rows_train, rows_held = np.arange(n_train), np.arange(n_held)
        table = (names, rows_train, rows_held, x_train, x_held, {}, [])
        ids = (np.array([f"train_{i}" for i in rows_train]), np.array([f"held_{i}" for i in rows_held]))
        with patch.object(H.A, "load_anchors", return_value=({}, set(), None)), \
                patch.object(SM, "raw_measures", return_value=({}, [], None)), \
                patch.object(O, "table", return_value=table):
            out = H.c3(reps, ids, "anchors.csv", "freesurfer.csv", "manifest.csv", boot_n=4)

        whole = out["whole"]
        self.assertEqual(whole["measures"], n_measures)
        self.assertEqual(whole["subjects"], {"train": n_train, "heldout": n_held})
        self.assertEqual(set(whole["r2"]["ae96"]["T1"]["kernel"]), set(names))
        self.assertNotEqual(whole["r2"]["ae96"]["T1"]["kernel"], out["r2"]["ae96"]["T1"]["kernel"])


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Flair(unittest.TestCase):
    def test_counts(self):
        ids = [f"011_S_{i:04d}" for i in range(6)]
        names = ["Axial_T2-FLAIR", "Sagittal_3D_FLAIR", "Axial_T2-FLAIR", "Sagittal_3D_FLAIR", "Axial_FLAIR",
                 "Sagittal_3D_FLAIR"]
        with tempfile.TemporaryDirectory() as tmp:
            manifest, anchors = Path(tmp) / "m.csv", Path(tmp) / "a.csv"
            rows = [{"subject": s, "excluded": "0", "t1_file": f"{s}_MPRAGE_1001_RAS.nii.gz",
                     "flair_file": f"{s}_{n}_200{i}_RAS.nii.gz", "split": "train", "group": "CN"}
                    for i, (s, n) in enumerate(zip(ids, names))]
            write(manifest, rows)
            write(anchors, [{"subject": r["subject"], "t1_file": r["t1_file"], "flair_file": r["flair_file"],
                             "pair_gap_days": "3", "phase": "ADNI3" if "3D" in r["flair_file"] else "ADNI2",
                             "field_strength": "3T"} for r in rows])
            out = H.flair_counts(str(manifest), str(anchors), {"train": ids[:4], "val": ids[4:], "test": []})
        self.assertEqual(out["dimension"], {"2D": 3, "3D": 3})
        self.assertEqual(out["dimension_by_split"]["train"], {"2D": 2, "3D": 2})
        self.assertEqual(out["dimension_by_phase"]["ADNI3"], {"3D": 3})
        self.assertNotRegex(json.dumps(out), r"\d{3}_S_\d{4}")


class Rules(unittest.TestCase):
    def test_the_rules_with_their_replicas(self):
        s = lambda p, lo, hi: {"point": p, "lo": lo, "hi": hi}  # noqa: E731
        measures = {"ST1SV": 0.1, "ST2CV": 0.2}
        r2 = {lab: {v: {ro: dict(measures) for ro in ("linear", "kernel")} for v in H.VIEWS}
              for lab in [c for res in H.RES for c in H.codes_of(res)] + list(H.IMAGE.values())}
        direction = {"variance": 0.5, "N": {f: 0.0 for f in H.N.FAMILIES}, "raw": {}, "plasma": None,
                     "name": "unnamed"}
        view = {"P_E": 0.6, "share": 0.1, "variance": [0.5, 0.2, 0.1], "D": 0.8, "directions": [direction] * 3,
                "mask_voxels": 10, "maps": {}}
        delta = {**{v: {"kernel": {"base": 0.1, "delta": 0.01}} for v in H.VIEWS}, "delta": s(0.01, -0.01, 0.03)}
        score = {"replica141": {"within": 6, "of": 6, "largest": 0.0},
                 "C1": {"G": {"3mm": s(0.14, 0.12, 0.16), "2mm": s(0.15, 0.13, 0.17)}, "dG": s(0.01, -0.01, 0.03),
                        "seeds": {}, "P": {}, "flair_groups": {}},
                 "C2": {"A": {"3mm": s(0.0, -0.02, 0.02), "2mm": s(0.0, -0.015, 0.015)}, "dA": s(0, -0.01, 0.01),
                        "targets": {"mmse": {"3mm_s42 | ae64": delta, "ae64 | 3mm_s42": delta,
                                             "2mm_s42 | ae96": delta, "ae96 | 2mm_s42": delta}}},
                 "C3": {"D": {"3mm": s(0.01, -0.01, 0.03), "2mm": s(0.0, -0.02, 0.02)}, "dD": s(-0.01, -0.03, 0.01),
                        "readable": 40, "measures": 253, "r2": r2},
                 "C4": {"T1": view, "FLAIR": view}}
        old140 = {"k": {"5": {"r2": {("adni_codebatch_predict1_c20_20k" + k[3:] if k.startswith("3mm") else k): v
                                     for k, v in r2.items()}}}}
        old142 = {"targets": {"mmse": {"adni_codebatch_predict1_c20_20k_s42 | ae64": delta}}}
        training = {"views": {v: {"stopped": "patience", "epoch": 40, "epochs_run": 90} for v in ("t1", "flair")}}
        flair = {"dimension": {"2D": 3}, "dimension_by_split": {"train": {"2D": 3}}, "flair": {"axial_flair": 3}}
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for name, obj in (("score", score), ("s140", old140), ("s142", old142), ("training", training),
                              ("flair", flair)):
                paths[name] = Path(tmp) / f"{name}.json"
                paths[name].write_text(json.dumps(obj))
            v = H.rules(paths["score"], paths["training"], paths["flair"], paths["s140"], paths["s142"], None,
                        summary_path=Path(tmp) / "rules.txt")
            self.assertTrue(v["replicas"])
            self.assertEqual((v["G2"], v["J2"], v["O2"], v["gate"]), ("level", "adds nothing", "no difference",
                                                                      "do not propose 1 mm"))
            self.assertTrue((Path(tmp) / "rules.txt").read_text().startswith("== Stage 144"))
            training["views"]["t1"]["stopped"] = "cap"
            paths["training"].write_text(json.dumps(training))
            v = H.rules(paths["score"], paths["training"], paths["flair"], paths["s140"], paths["s142"], None)
            self.assertEqual((v["G2"], v["gate"]), ("not read", "not read"))


if __name__ == "__main__":
    unittest.main()
