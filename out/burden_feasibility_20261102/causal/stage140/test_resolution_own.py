"""Tests for stage 140's resolution_own.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage140/test_resolution_own.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned own_parts.py and the modules it pins come first
import adni_anchors as A  # noqa: E402
import adni_confounding as C  # noqa: E402
import resolution_own as R  # noqa: E402
import shared_measures as SM  # noqa: E402

FAMILY_OF = ["SV", "CV", "TA", "SA"]


def subject(i):
    return f"011_S_{i:04d}"


def stand_in(n_train=300, n_held=120, groups=8, per_group=4, seed=0, level=False):
    """Measures driven by three strong global axes and eight weaker own factors (each shared by four measures). The
    3 mm image and codes carry the global axes and the first four own factors, the 2 mm ones all eight; with level,
    every 2 mm code is its 3 mm seed's."""
    rng = np.random.default_rng(seed)
    n = n_train + n_held
    ids = np.array([subject(i) for i in range(n)])
    g = 3.0 * rng.normal(size=(n, 3))
    s = rng.normal(size=(n, groups))
    icv = 1.5e6 * np.exp(0.05 * rng.normal(size=n))
    cols, signal = [], []
    for j in range(groups * per_group):
        family = FAMILY_OF[j % 4]
        cols.append((f"ST{100 + j}{family}", family))
        signal.append(g @ rng.normal(size=3) / 3.0 + s[:, j // per_group] + 0.2 * rng.normal(size=n))
    raw = {}
    for i, sid in enumerate(ids):
        values = {code: float((2.5 if f == "TA" else 1000.0) * np.exp(0.05 * signal[j][i]))
                  for j, (code, f) in enumerate(cols)}
        raw[sid] = (float(icv[i]), values, {f: True for f in SM.FAMILIES})

    def code(parts, width_noise):
        x = np.column_stack(parts + [0.3 * rng.normal(size=(n, width_noise))])
        return np.stack([x + 0.05 * rng.normal(size=x.shape) for _ in range(2)])

    reps = {}

    def put(label, kind, x):
        reps[label] = (kind, x.shape[2], None, x[:, :n_train], x[:, n_train:])

    put(R.IMAGE3, "image", code([g, s] if level else [g, s[:, :4]], 6))
    put(R.IMAGE2, "image", code([g, s], 6))
    for two, three in zip(R.TWO, R.THREE):
        put(three, "code", code([g, s] if level else [g, s[:, :4]], 4))
        if level:
            reps[two] = reps[three]
        else:
            put(two, "code", code([g, s], 4))
    return ids, raw, cols, reps, n_train


def anchor_stand_in(ids, seed=1):
    rng = np.random.default_rng(seed)
    values = {s: rng.normal(size=len(A.ANCHORS)) for s in ids}
    cov = {s: np.array([70 + 5 * rng.normal(), float(i % 2), 16.0, float(i % 3)]) for i, s in enumerate(ids)}
    return values, set(ids), cov


def anchor_reps(ids, n_train, values, near, cov, shared):
    """Codes from the anchors' own parts: with shared, each 2 mm code reads wmh's own part from both views; the 3 mm
    codes and the images hold noise."""
    rows_tr, rows_he, u_tr, u_he, _ = R.O.anchor_targets(values, near, cov, ids[:n_train], ids[n_train:])
    assert len(rows_tr) == n_train and len(rows_he) == len(ids) - n_train
    u = np.concatenate([u_tr, u_he])
    rng = np.random.default_rng(5)
    n = len(ids)
    reps = {}
    for label in R.CODES + (R.IMAGE3, R.IMAGE2):
        parts = [0.3 * rng.normal(size=(n, 4))]
        if shared and label in R.TWO:
            parts.insert(0, u[:, [C.STRUCTURES.index("wmh")]])
        x0 = np.column_stack(parts)
        x = np.stack([x0 + 0.05 * rng.normal(size=x0.shape) for _ in range(2)])
        reps[label] = ("code", x.shape[2], None, x[:, :n_train], x[:, n_train:])
    return reps


class Difference(unittest.TestCase):
    def test_medians_apart_and_interval(self):
        point = {**dict(zip(R.TWO, (0.30, 0.20, 0.25))), **dict(zip(R.THREE, (0.10, 0.12, 0.05)))}
        rng = np.random.default_rng(0)
        samples = {lab: point[lab] + 0.01 * rng.normal(size=400) for lab in point}
        d = R.difference(point, samples)
        self.assertAlmostEqual(d["point"], 0.25 - 0.10)
        self.assertEqual(d["apart"], "above")
        self.assertLess(d["lo"], d["point"])
        self.assertGreater(d["hi"], d["point"])
        point[R.THREE[0]] = 0.22  # one 3 mm seed above a 2 mm seed
        self.assertEqual(R.difference(point, None)["apart"], "no")
        self.assertNotIn("lo", R.difference(point, None))
        below = {lab: -x for lab, x in point.items()}
        below[R.THREE[0]] = -0.10
        self.assertEqual(R.difference(below, None)["apart"], "below")


def w_with(t2, point, lo, apart):
    return {"t2": t2, "t3": t2 - point, "delta": {"point": point, "lo": lo, "hi": point + 0.05, "apart": apart}}


def r_with(point, lo, hi, apart, readable=25):
    return {"readable": [f"m{i}" for i in range(readable)], "D2": {"point": point, "lo": lo, "hi": hi, "apart": apart}}


class Rules(unittest.TestCase):
    def test_w(self):
        self.assertEqual(R.verdict_w(w_with(0.12, 0.08, 0.02, "above")), "shared")
        self.assertEqual(R.verdict_w(w_with(0.12, 0.08, -0.01, "above")), "unresolved")
        self.assertEqual(R.verdict_w(w_with(0.12, 0.08, 0.02, "no")), "unresolved")
        self.assertEqual(R.verdict_w(w_with(0.09, 0.08, 0.02, "above")), "unresolved")
        self.assertEqual(R.verdict_w(w_with(0.12, 0.04, 0.02, "above")), "unresolved")
        self.assertEqual(R.verdict_w(w_with(0.04, 0.02, -0.03, "no")), "not shared")
        self.assertEqual(R.verdict_w(w_with(0.04, 0.03, 0.01, "above")), "unresolved")

    def test_r(self):
        self.assertEqual(R.verdict_r(r_with(0.04, 0.01, 0.07, "above")), "gain")
        self.assertEqual(R.verdict_r(r_with(0.04, 0.01, 0.07, "no")), "unresolved")
        self.assertEqual(R.verdict_r(r_with(0.04, -0.01, 0.07, "above")), "unresolved")
        self.assertEqual(R.verdict_r(r_with(-0.04, -0.07, -0.01, "below")), "loss")
        self.assertEqual(R.verdict_r(r_with(0.005, -0.02, 0.025, "no")), "level")
        self.assertEqual(R.verdict_r(r_with(0.005, -0.02, 0.035, "no")), "unresolved")
        self.assertEqual(R.verdict_r(r_with(0.04, 0.01, 0.07, "above", readable=19)), "unreadable")


class Representations(unittest.TestCase):
    def test_the_six_exports_and_both_images(self):
        ids_train, ids_held = np.array(["a", "b", "c"]), np.array(["d", "e"])
        seen = {}

        def fake_reps(codes, floors, charts, bank):
            seen.update(codes=codes, floors=floors, charts=charts, bank=bank)
            return {"image": ("image", 64, None, None, None)}, (ids_train, ids_held)

        def fake_scores(bank, order=("d", "e")):
            z = np.zeros((2, 1, 64))
            return {"ids_train": ids_train, "ids_val": np.array(order[:1]), "ids_test": np.array(order[1:]),
                    "train": np.zeros((2, 3, 64)), "val": z, "test": z}

        with mock.patch.object(R.A, "representations", fake_reps), mock.patch.object(R.A, "image_scores", fake_scores):
            reps, ids = R.representations("EXP", "B3", "B2")
            self.assertEqual(seen["bank"], "B3")
            self.assertEqual(seen["floors"], {})
            self.assertEqual(sorted(seen["codes"]), sorted(R.CODES))
            self.assertEqual(seen["codes"]["2mm_s42"], f"EXP/{R.P2}_s42.npz")
            self.assertEqual(seen["codes"][R.PICK], f"EXP/{R.P3}_s42.npz")
            self.assertEqual(reps[R.IMAGE2][3].shape, (2, 3, 64))
            self.assertEqual(reps[R.IMAGE2][4].shape, (2, 2, 64))
        with mock.patch.object(R.A, "representations", fake_reps), \
                mock.patch.object(R.A, "image_scores", lambda bank: fake_scores(bank, ("e", "d"))):
            with self.assertRaises(SystemExit):
                R.representations("EXP", "B3", "B2")


class Anchors(unittest.TestCase):
    def test_w_reads_a_2mm_code_that_holds_wmhs_own_part(self):
        n_train, n_held = 150, 70
        ids = np.array([subject(i) for i in range(n_train + n_held)])
        values, near, cov = anchor_stand_in(ids)
        out = R.anchors(anchor_reps(ids, n_train, values, near, cov, shared=True), ids[:n_train], ids[n_train:],
                        values, near, cov, boot_n=60)
        self.assertGreater(out["W"]["t2"], 0.5)
        self.assertLess(abs(out["W"]["t3"]), 0.1)
        self.assertEqual(R.verdict_w(out["W"]), "shared")
        self.assertEqual(set(out["delta"]["FLAIR"]), set(C.STRUCTURES))
        out = R.anchors(anchor_reps(ids, n_train, values, near, cov, shared=False), ids[:n_train], ids[n_train:],
                        values, near, cov, boot_n=60)
        self.assertEqual(R.verdict_w(out["W"]), "not shared")


class EndToEnd(unittest.TestCase):
    def test_2mm_codes_holding_more_own_parts_gain(self):
        ids, raw, cols, reps, n_train = stand_in()
        report = R.run(reps, ids[:n_train], ids[n_train:], raw, cols, set(ids), ks=(0, R.RULE_K), boot_n=50)
        stats = report["k"][str(R.RULE_K)]["statistics"]
        self.assertGreaterEqual(len(stats["readable"]), R.MIN_READABLE)
        self.assertGreater(stats["readable_by"]["2mm only"], 0)
        self.assertEqual(R.verdict_r(stats), "gain")
        self.assertGreater(stats["images"]["point"], 0.05)
        values, near, cov = anchor_stand_in(ids)
        report["anchors"] = R.anchors(reps, ids[:n_train], ids[n_train:], values, near, cov, boot_n=50)
        report["anchors"]["replica"] = {"within": 5, "of": 5, "largest": 0.0}
        report["replica"] = {"within": 156, "differ": 0, "largest": 0.0}
        text = json.dumps(report)
        self.assertNotRegex(text, r"\d{3}_S_\d{4}")  # nothing per subject
        old = json.loads(json.dumps({  # a copy, as stage 139's file would be
            "k": {k: {"r2": {lab: b["r2"][lab] for lab in (R.IMAGE3, R.PICK)}} for k, b in report["k"].items()},
            "anchors": {"r2": {lab: report["anchors"]["r2"][lab] for lab in (R.IMAGE3, R.PICK)}}}))
        with tempfile.TemporaryDirectory() as tmp:
            score, old_path = Path(tmp) / "score.json", Path(tmp) / "score139.json"
            score.write_text(text)
            old_path.write_text(json.dumps(old))
            self.assertEqual(R.replica_139(report, old_path)["differ"], 0)
            v = R.rules(score, old_path, Path(tmp) / "rules.txt")
            self.assertTrue((Path(tmp) / "rules.txt").read_text().startswith("== Stage 140"))
            self.assertEqual(v["R"], "gain")
            self.assertEqual(v["gate"], "propose step 2 (a 2 mm autoencoder)")
            first = next(iter(old["k"]["0"]["r2"][R.PICK]["T1"]["kernel"]))
            old["k"]["0"]["r2"][R.PICK]["T1"]["kernel"][first] += 0.01  # one cell off: nothing is read
            old_path.write_text(json.dumps(old))
            self.assertEqual(R.replica_139(report, old_path)["differ"], 1)
            v = R.rules(score, old_path)
            self.assertEqual((v["R"], v["W"], v["gate"]), ("not read", "not read", "not read"))

    def test_the_same_codes_at_both_resolutions_are_level(self):
        ids, raw, cols, reps, n_train = stand_in(seed=4, level=True)
        report = R.run(reps, ids[:n_train], ids[n_train:], raw, cols, set(ids), ks=(R.RULE_K,), boot_n=50)
        stats = report["k"][str(R.RULE_K)]["statistics"]
        self.assertEqual(R.verdict_r(stats), "level")
        self.assertEqual(stats["D2"]["point"], 0.0)


if __name__ == "__main__":
    unittest.main()
