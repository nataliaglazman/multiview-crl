"""Tests for stage 157 step 4's compare157.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage157/test_compare157.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned copies come first
import added_value as V  # noqa: E402
import code_to_code as T  # noqa: E402
import compare157 as C  # noqa: E402
import high_res as H  # noqa: E402
import name_content as N  # noqa: E402

N_TR, N_HE = 160, 70


def stand_in_reps(labels, seed=0, units=6):
    """Codes that share a few latent factors (so codes predict each other partly), as (kind, units, parent, train,
    held) with both views."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(N_TR + N_HE, 4))
    reps = {}
    for i, label in enumerate(labels):
        w = rng.normal(size=(4, units))
        views = []
        for v in range(2):
            x = np.tanh(z @ w) + 0.4 * rng.normal(size=(N_TR + N_HE, units)) + 0.1 * v
            views.append(x)
        x = np.stack(views)
        reps[label] = ("code", units, None, x[:, :N_TR], x[:, N_TR:])
    ids = (np.array([f"S{i:04d}" for i in range(N_TR)]), np.array([f"S{i:04d}" for i in range(N_TR, N_TR + N_HE)]))
    return reps, ids, z


STAGE144 = ["3mm_s42", "3mm_s1", "3mm_s2", "2mm_s42", "2mm_s1", "2mm_s2", "ae64", "ae96"]


class SameAsStage144(unittest.TestCase):
    def test_gap_is_high_res_c1(self):
        reps, ids, _ = stand_in_reps(STAGE144)
        counts = T.counts_of(N_HE, boot_n=40, seed=5)
        old = H.c1(reps, counts)
        r = T.with_reduced(dict(reps), [f"2mm_s{s}" for s in C.SEEDS], k=14)
        point, samples, per_seed, _ = C.gap(r, counts, [f"2mm_s{s}" for s in C.SEEDS], "ae96", 14)
        self.assertAlmostEqual(point, old["G"]["2mm"]["point"], places=12)
        self.assertAlmostEqual(float(np.percentile(samples, 2.5)), old["G"]["2mm"]["lo"], places=12)
        self.assertEqual(per_seed["2mm_s1"], old["seeds"]["2mm_s1"])

    def test_c2_replica_cell_is_high_res_c2(self):
        labels = STAGE144 + ["1mm_s42", "ae96u20", "ae192u20"]
        reps, ids, z = stand_in_reps(labels, seed=1)
        all_ids = np.concatenate(ids)
        values = {s: {t: float(z[i, j % 4] + 0.5 * np.sin(i + j)) for j, t in enumerate(V.RULE_TARGETS)}
                  for i, s in enumerate(all_ids)}
        counts = T.counts_of(N_HE, boot_n=40, seed=6)
        old = H.c2(reps, ids, values, counts)
        new = C.c2(reps, ids, values, counts, 42)
        for t in V.RULE_TARGETS:
            for view in C.VIEWS:
                self.assertAlmostEqual(new["targets"][t]["2mm_s42 | ae96"][view]["kernel"]["delta"],
                                       old["targets"][t]["2mm_s42 | ae96"][view]["kernel"]["delta"], places=12)
        self.assertIn("1mm_s42 | ae192u20", new["targets"][V.RULE_TARGETS[0]])
        self.assertAlmostEqual(new["dA"]["point"], new["A"]["1mm"]["point"] - new["A"]["2mm"]["point"], places=12)

    def test_d_statistics_is_high_res_with_its_labels(self):
        rng = np.random.default_rng(2)
        labels = STAGE144 + ["image", "image_2mm"]
        r2 = {lab: {v: {"kernel": rng.uniform(0, 0.4, size=30)} for v in C.VIEWS} for lab in labels}
        boot = {(lab, v): rng.uniform(0, 0.4, size=(50, 30)) for lab in labels for v in C.VIEWS}
        old = H.d_statistics(r2, boot, 30)
        with mock.patch.object(C, "RES", ("3mm", "2mm")), mock.patch.object(C, "AE", {"3mm": "ae64", "2mm": "ae96"}), \
                mock.patch.object(C, "IMAGE", {"3mm": "image", "2mm": "image_2mm"}):
            new = C.d_statistics(r2, boot, 30, (42, 1, 2))
        self.assertEqual(new["readable"], old["readable"])
        self.assertEqual(new["D"], old["D"])
        self.assertEqual(new["dD"], old["dD"])

    def test_c4_is_high_res_c4_with_its_labels(self):
        reps, ids, z = stand_in_reps(STAGE144, seed=3)
        all_ids = np.concatenate(ids)
        n = len(all_ids)
        rng = np.random.default_rng(4)
        grid = np.stack(np.meshgrid(*[np.arange(8)] * 3, indexing="ij"))
        vols = {}
        for key in N.BANK_VIEWS:
            vols[key] = []
            for i in range(n):
                radius = 2.5 + 0.3 * z[i, 0]
                inside = ((grid - 3.5) ** 2).sum(0) <= radius**2
                vols[key].append((inside * (1 + 0.2 * rng.normal(size=(8, 8, 8)))).astype(np.float32))
        families = {f: (np.arange(n), np.column_stack([z[:, k % 4], rng.normal(size=n)])) for k, f in enumerate(N.FAMILIES)}
        plasma = (np.arange(60), rng.normal(size=(60, 2)))
        stats = {s: rng.normal(size=4) for s in all_ids}
        with mock.patch.object(N, "bank_volumes", return_value=vols), \
                mock.patch.object(N, "label_families", return_value=(families, plasma, {"anatomy": n})), \
                mock.patch("nuisance.bank_stats", return_value=stats), mock.patch.object(N, "PERMUTATIONS", 3):
            old, old_maps = H.c4(reps, ids, "bank", "a", "f", "m", ())
            new, new_maps = C.c4(reps, ids, "bank", "2mm_s42", "ae96", ["2mm_s1", "2mm_s2"], "a", "f", "m", ())
            plain, no_maps = C.c4(reps, ids, "bank", "2mm_s42", "ae96", ["2mm_s1", "2mm_s2"], "a", "f", "m", (),
                                  maps=False)
        for view in C.VIEWS:
            self.assertEqual(json.dumps(new[view], sort_keys=True), json.dumps(old[view], sort_keys=True))
            self.assertEqual(plain[view]["directions"], old[view]["directions"])
        self.assertEqual(sorted(new_maps), sorted(old_maps))
        for k in old_maps:
            np.testing.assert_array_equal(new_maps[k], old_maps[k])
        self.assertEqual(no_maps, {})


class Seeds(unittest.TestCase):
    def test_roles(self):
        self.assertEqual(C.roles((1, 2)), (1, (2,)))
        self.assertEqual(C.roles((42, 1, 2)), (42, (1, 2)))
        self.assertEqual(C.roles((42, 2)), (42, (2,)))
        with self.assertRaises(SystemExit):
            C.roles((2,))

    def test_seeds_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            for s in (2, 1):
                (Path(tmp) / f"{C.EXPORT['1mm']}_s{s}.npz").write_bytes(b"")
            self.assertEqual(C.seeds_present(tmp), (1, 2))


def anchor_report(shift=0.0, seeds=(42, 1, 2), one_mm=(1, 2)):
    """A stand-in for adni_anchors.score's report: r2[subset][label][view][readout][target]['r2']."""
    rng = np.random.default_rng(7)
    targets = list(C.ORDER) + [f"raw:{t}" for t in C.ORDER if t != "icv"]
    labels = [f"2mm_s{s}" for s in seeds] + [f"1mm_s{s}" for s in one_mm]
    r2 = {sub: {lab: {v: {ro: {t: {"r2": float(rng.uniform(0.1, 0.8)) + (shift if lab.startswith("1mm") else 0)}
                                   for t in targets} for ro in ("kernel", "linear")} for v in C.VIEWS}
                for lab in labels} for sub in ("same_visit", "all")}
    return {"r2": r2, "representations": {lab: {} for lab in labels}}


class Anchors(unittest.TestCase):
    def test_cell_is_stage131s_with_1mm_as_new(self):
        s131 = C.stage131_rules()
        rep = anchor_report()
        with mock.patch.object(s131, "P2", "1mm_s{}"), mock.patch.object(s131, "P3", "2mm_s{}"):
            for t in C.ORDER:
                for v in C.VIEWS:
                    old = s131.cell(rep, t, v, [1, 2])
                    new = C.anchor_cell(rep, t, v, (1, 2))
                    self.assertEqual((old["2mm"], old["3mm"], old["delta"], old["above"], old["below"]),
                                     (new["1mm"], new["2mm"], new["delta"], new["above"], new["below"]))

    def test_t1_reads_a_gain(self):
        s131 = C.stage131_rules()
        rep = anchor_report(shift=1.0)  # every 1 mm value above every 2 mm one (stand-in values lie in .1-.8)
        cells = {t: {v: C.anchor_cell(rep, t, v, (1, 2)) for v in C.VIEWS} for t in C.ORDER}
        self.assertEqual(C.verdict_t1(cells, s131.rule_t), "gain (thickness, hippocampus)")
        self.assertEqual(C.verdict_t1({t: {v: C.anchor_cell(anchor_report(), t, v, (1, 2)) for v in C.VIEWS}
                                       for t in C.ORDER}, s131.rule_t), "unresolved")


def score_stand_in(matched=(1, 2), y=1):
    s = {"point": 0.0, "lo": -0.005, "hi": 0.005}
    names = ["m1", "m2"]
    r2 = {lab: {v: {ro: {m: 0.2 for m in names} for ro in ("linear", "kernel")} for v in C.VIEWS}
          for lab in ["2mm_s42", "2mm_s1", "2mm_s2", "ae96", "image_2mm"]}
    direction = {"variance": 0.3, "N": {f: 0.05 for f in N.FAMILIES}, "raw": {}, "plasma": None, "name": "unnamed"}
    c4 = {"y": f"1mm_s{y}", "e": "ae192u20", "partners": [f"1mm_s{p}" for p in matched if p != y],
          **{v: {"share": 0.1, "D": 0.3, "directions": [direction] * N.TOP} for v in C.VIEWS}}
    targets = {t: {"2mm_s42 | ae96": {v: {"kernel": {"delta": 0.01}} for v in C.VIEWS},
                   **{f"{res}_s{y} | {C.AE[res]}": {"delta": s} for res in C.RES},
                   **{f"{C.AE[res]} | {res}_s{y}": {"delta": s} for res in C.RES}} for t in V.RULE_TARGETS}
    return {"seeds": {"1mm": list(matched), "matched": list(matched), "y": y,
                      "partners": [p for p in matched if p != y], "provisional": 42 not in matched},
            "C1": {"G": {"2mm": s, "1mm": s}, "dG": s, "seeds": {}, "described": {"2mm_three_seeds": s},
                   "replica144": {"G": 0.069}},
            "C2": {"y": y, "A": {"2mm": s, "1mm": s}, "dA": s, "targets": targets},
            "C3": {"D": {"2mm": s, "1mm": s}, "dD": s, "readable": 2, "measures": 2,
                   "whole": {"D": {"2mm": s, "1mm": s}}, "r2": r2},
            "C4": c4, "C4_2mm": {**c4, "y": f"2mm_s{y}", "e": "ae96u20"}}


class Rules(unittest.TestCase):
    def test_end_to_end_and_the_replicas(self):
        rep = score_stand_in()
        anc = anchor_report()
        old144 = {"C1": {"G": {"2mm": {"point": 0.069}}},
                  "C2": {"targets": {t: {"2mm_s42 | ae96": {v: {"kernel": {"delta": 0.01}} for v in C.VIEWS}}
                                     for t in V.RULE_TARGETS}},
                  "C3": {"r2": rep["C3"]["r2"]}, "C4": rep["C4"]}
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "score.json").write_text(json.dumps(rep))
            (d / "anchors.json").write_text(json.dumps(anc))
            (d / "s131.json").write_text(json.dumps(anc))
            (d / "s144.json").write_text(json.dumps(old144))
            v = C.rules(d / "score.json", d / "anchors.json", d / "s131.json", d / "s144.json",
                        summary_path=d / "rules.txt")
            self.assertTrue(v["replicas"])
            self.assertEqual((v["G1"], v["J1"], v["O1"]), ("level", "adds nothing", "no difference"))
            self.assertTrue((d / "rules.txt").read_text().splitlines()[1].strip().startswith("PROVISIONAL"))
            old144["C1"]["G"]["2mm"]["point"] = 0.08  # stage 144's G off by .011: nothing is read
            (d / "s144.json").write_text(json.dumps(old144))
            v = C.rules(d / "score.json", d / "anchors.json", d / "s131.json", d / "s144.json")
            self.assertEqual((v["replicas"], v["G1"], v["T1"]), (False, "not read", "not read"))


if __name__ == "__main__":
    unittest.main()
