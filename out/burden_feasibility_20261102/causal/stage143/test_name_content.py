"""Tests for stage 143's name_content.py, on stand-in codes, labels and volumes (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage143/test_name_content.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned copies come first
import name_content as N  # noqa: E402


def stand_in(n_train=280, n_held=120, seed=0):
    """Six shared factors f and two contrastive-only factors g: the three 20-unit seeds hold f and g (each its own
    rotation), the autoencoders f and two style columns."""
    rng = np.random.default_rng(seed)
    n = n_train + n_held
    f, g, style = rng.normal(size=(n, 6)), rng.normal(size=(n, 2)), rng.normal(size=(n, 2))
    reps = {}

    def put(label, x):
        views = np.stack([np.tanh(0.5 * x) + 0.05 * rng.normal(size=x.shape) for _ in N.VIEWS])
        reps[label] = ("code", x.shape[1], None, views[:, :n_train], views[:, n_train:])

    for label in (N.Y,) + N.PARTNERS:
        x = np.column_stack([f, 1.5 * g, 0.3 * rng.normal(size=(n, 12))])
        put(label, x @ np.linalg.qr(rng.normal(size=(20, 20)))[0])
    for ae in N.AES:
        put(ae, np.column_stack([f, style, 0.3 * rng.normal(size=(n, 6))]))
    return reps, f, g, style


class Content(unittest.TestCase):
    def test_the_content_is_what_the_seeds_share_and_the_autoencoders_lack(self):
        reps, f, g, style = stand_in()
        n = len(f)
        built = N.build(reps, N.T.fold_list(n), es=(N.AES,))["+".join(N.AES)]
        for view in N.VIEWS:
            b = built[view]
            self.assertGreater(b["share"], 0.05)
            self.assertGreater(b["D"], N.CONCENTRATED)
            first = b["scores"][:, 0]
            fit = np.linalg.lstsq(np.column_stack([g, np.ones(n)]), first, rcond=None)[0]
            r2_g = 1 - ((first - np.column_stack([g, np.ones(n)]) @ fit) ** 2).sum() / ((first - first.mean()) ** 2).sum()
            self.assertGreater(r2_g, 0.7)  # the first direction is g
            fit_f = np.linalg.lstsq(np.column_stack([f, np.ones(n)]), first, rcond=None)[0]
            r2_f = 1 - ((first - np.column_stack([f, np.ones(n)]) @ fit_f) ** 2).sum() / ((first - first.mean()) ** 2).sum()
            self.assertLess(r2_f, 0.2)  # and not the shared factors the autoencoders hold


class Families(unittest.TestCase):
    def test_family_r2_and_the_gain_over_anatomy(self):
        rng = np.random.default_rng(1)
        n = 400
        a, z = rng.normal(size=(n, 5)), rng.normal(size=n)
        s = a[:, 0] + z + 0.3 * rng.normal(size=n)
        self.assertGreater(N.family_r2(s, a), 0.35)
        self.assertLess(N.family_r2(s, rng.normal(size=(n, 5))), 0.05)
        rows = np.arange(n)
        fams = {"anatomy": (rows, a), "clinical": (rows, rng.normal(size=(n, 3))),
                "acquisition": (rows, rng.normal(size=(n, 3))),
                "scan statistics": (rows[: n - 40], a[: n - 40, :2] + 0.05 * rng.normal(size=(n - 40, 2))),  # anatomy
                "geometry": (rows[20:], np.column_stack([z[20:], rng.normal(size=n - 20)]))}  # its own driver
        out, raw = N.read_families(s, fams)
        self.assertGreater(raw["scan statistics"], 0.3)  # read raw, it looks like a name ...
        self.assertLess(out["scan statistics"], 0.05)  # ... but adds nothing over anatomy
        self.assertGreater(out["geometry"], 0.3)


class Verdicts(unittest.TestCase):
    def test_n_d_and_the_reading(self):
        base = {"anatomy": 0.05, "clinical": 0.02, "acquisition": 0.01, "scan statistics": 0.0, "geometry": 0.0}
        self.assertEqual(N.name_of({**base, "geometry": 0.45}), "named by geometry")
        self.assertEqual(N.name_of({**base, "geometry": 0.45, "acquisition": 0.40}), "shared (acquisition, geometry)")
        self.assertEqual(N.name_of({**base, "geometry": 0.45, "acquisition": 0.38}), "shared (acquisition, geometry)")
        self.assertEqual(N.name_of({**base, "geometry": 0.32, "acquisition": 0.25}), "weakly named (geometry)")
        self.assertEqual(N.name_of({**base, "anatomy": 0.25}), "weakly named (anatomy)")
        self.assertEqual(N.name_of(base), "unnamed")
        self.assertEqual(N.name_of({**base, "clinical": None, "anatomy": 0.5}), "named by anatomy")
        self.assertEqual(N.verdict_n({"T1": "unnamed", "FLAIR": "unnamed"}), "unnamed")
        self.assertTrue(N.verdict_n({"T1": "unnamed", "FLAIR": "named by geometry"}).startswith("views differ"))
        self.assertEqual(N.verdict_d(0.7, 0.6), "concentrated")
        self.assertEqual(N.verdict_d(0.3, 0.45), "diffuse")
        self.assertEqual(N.verdict_d(0.5, 0.5), "partly")
        self.assertEqual(N.reading("named by geometry"), "nuisance")
        self.assertEqual(N.reading("named by anatomy"), "content")
        self.assertEqual(N.reading("shared (acquisition, geometry)"), "neither")


class Bank(unittest.TestCase):
    def test_volumes_geometry_statistics_and_maps(self):
        rng = np.random.default_rng(2)
        ids = [f"011_S_{i:04d}" for i in range(60)]
        score = rng.normal(size=60)
        with tempfile.TemporaryDirectory() as tmp:
            for split, part in (("train", ids[:40]), ("val", ids[40:50]), ("test", ids[50:])):
                np.save(Path(tmp) / f"{split}_ids.npy", np.array(part, dtype=object), allow_pickle=True)
                for key in N.BANK_VIEWS:
                    vols = rng.normal(size=(len(part), 8, 8, 8)).astype(np.float32)
                    vols[:, 0] = 0  # outside the brain
                    for j, s in enumerate(part):
                        vols[j, 4:6, 4:6, 4:6] += 2 * score[ids.index(s)]
                    np.save(Path(tmp) / f"{split}_{key}.npy", vols)
            order = ids[::-1]  # any order: rows are matched by ID
            volumes = N.bank_volumes(tmp, order)
            self.assertEqual(len(volumes["t1"]), 60)
            np.testing.assert_array_equal(np.asarray(volumes["flair"][0]), np.load(Path(tmp) / "test_flair.npy")[9])
            import nuisance as NU

            stats = NU.bank_stats(tmp, set(ids))
            self.assertEqual(stats[ids[0]].shape, (2, 3))
            x, mask = N.standardized_voxels(volumes["t1"])
            self.assertFalse(mask[0].any())
            res = N.correlation_maps(x, mask, np.array([score[ids.index(s)] for s in order])[:, None])[0]
            self.assertTrue(4 <= res["peak"][0] <= 5 and 4 <= res["peak"][1] <= 5)
            self.assertGreater(abs(res["peak_r"]), res["threshold"])
            self.assertGreater(res["threshold"], 0)
        g = N.geometry_of(np.pad(np.ones((2, 2, 2)), ((1, 5), (2, 4), (3, 3))))
        self.assertEqual(g, [8.0, 1.5, 2.5, 3.5])


class Rules(unittest.TestCase):
    def test_the_replica_and_the_rules(self):
        reps, *_ = stand_in(seed=3)
        counts = N.T.counts_of(reps[N.Y][4].shape[1], boot_n=1)
        old = {"P": {f"{N.Y} <- {ae}": N.T.read_pair(reps, N.Y, ae, counts)[0] for ae in N.AES}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s141.json"
            path.write_text(json.dumps(old))
            rep = N.replica(reps, path)
            self.assertEqual((rep["within"], rep["of"]), (4, 4))
            direction = {"variance": 0.5, "N": {"anatomy": 0.05, "clinical": 0.02, "acquisition": 0.01,
                                               "scan statistics": 0.0, "geometry": 0.41},
                         "raw": {"scan statistics": 0.2, "geometry": 0.5}, "together": 0.5, "plasma": None,
                         "name": "named by geometry"}
            view = {"P_E": 0.6, "P_E_then_partners": 0.7, "share": 0.1, "variance": [0.5, 0.2, 0.1, 0.1, 0.1],
                    "D": 0.8, "directions": [direction] * 3, "mask_voxels": 100,
                    "maps": {"T1_d1_on_T1": {"peak": [1, 2, 3], "peak_r": 0.4, "threshold": 0.1, "beyond": 0.2}}}
            score = {"subjects": {"all": 400}, "replica": rep, "family_subjects": {"anatomy": 300},
                     "ae64+ae16": {"T1": view, "FLAIR": view}, "ae64": {"T1": view, "FLAIR": view}}
            path = Path(tmp) / "score.json"
            path.write_text(json.dumps(score))
            v = N.rules(path, summary_path=Path(tmp) / "rules.txt")
            self.assertEqual((v["D"], v["N"], v["reading"]), ("concentrated", "named by geometry", "nuisance"))
            self.assertTrue((Path(tmp) / "rules.txt").read_text().startswith("== Stage 143"))
            score["replica"]["within"] = 3
            path.write_text(json.dumps(score))
            self.assertEqual(N.rules(path)["N"], "not read")


if __name__ == "__main__":
    unittest.main()
