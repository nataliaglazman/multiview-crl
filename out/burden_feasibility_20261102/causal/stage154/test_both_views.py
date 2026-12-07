"""Tests for stage 154's both_views.py, on stand-in codes, images and labels (no ADNI data, no bundles). Run from the
repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage154/test_both_views.py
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
import both_views as B  # noqa: E402

T, N, S = B.T, B.N, B.S
NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
SMALL = (  # four seeds per width keep the tests quick; the rules use stage 123's seeds
    ("10", "ae10", "AE10", "p10", "P10", (1, 2, 3, 4)),
    ("16", "ae16", "AE16", "c16", "C16", (5, 6, 7, 8)),
)
DROPS = {"both": ([2], [2]), "none": ([], []), "each": ([2], [3])}  # factors the autoencoder lacks in T1, in FLAIR


def stand_in_synthetic(n=300, seed=0, misses="both"):
    """Seven independent factors (their own parts are themselves). Each contrastive code holds all seven in both
    views. The autoencoder lacks burden in both views (misses="both"), nothing ("none"), or burden in T1 and thickness
    in FLAIR ("each", so both views together hold every factor); it adds two style columns."""
    rng = np.random.default_rng(seed)
    own, style = rng.normal(size=(n, 7)), rng.normal(size=(n, 2))
    loaded = {}
    for w, ae_label, _, c_label, _, seeds in SMALL:
        codes = {}
        for s in seeds:
            for label in (c_label, ae_label):
                codes[f"{label}_s{s}"] = {}
                for view, drop in zip(T.VIEWS, DROPS[misses]):
                    x = own if label == c_label else np.column_stack([np.delete(own, drop, 1), style])
                    rot = np.linalg.qr(rng.normal(size=(x.shape[1], x.shape[1])))[0]
                    codes[f"{label}_s{s}"][view] = np.tanh(0.5 * x @ rot) + 0.05 * rng.normal(size=x.shape)
        loaded[w] = (codes, NAMES, own, {"n_rows": n})
    return loaded


def stand_in_adni(n_train=300, n_held=150, misses="both", seed=0, h=None):
    """Eight shared factors f: the three 20-unit seeds hold them all in both views (each its own rotation, plus noise
    units). Each autoencoder seed (ae64, ae64_s1, ae64_s2, ae16) lacks f0 in both views (misses="both") or f0 in T1 and
    f1 in FLAIR ("each"), and holds two style columns: h (the same for every autoencoder seed: what they share and the
    contrastive codes lack) and its own. The image holds f, h and noise."""
    rng = np.random.default_rng(seed)
    n = n_train + n_held
    f = rng.normal(size=(n, 8))
    h = rng.normal(size=(n, 1)) if h is None else h
    reps = {}

    def put(label, kind, xs):
        views = np.stack([np.tanh(0.5 * x) + 0.05 * rng.normal(size=x.shape) for x in xs])
        reps[label] = (kind, views.shape[2], None, views[:, :n_train], views[:, n_train:])

    for t in T.TARGETS:
        x = np.column_stack([f, 0.3 * rng.normal(size=(n, 12))]) @ np.linalg.qr(rng.normal(size=(20, 20)))[0]
        put(t, "code", [x, x])
    drop = {"both": ([0], [0]), "each": ([0], [1])}[misses]
    for ae in ("ae64", "ae64_s1", "ae64_s2", "ae16"):
        xs = []
        for d in drop:
            x = np.column_stack([np.delete(f, d, 1), 1.5 * h, rng.normal(size=(n, 1))])
            xs.append(np.column_stack([x, 0.3 * rng.normal(size=(n, 14 - x.shape[1]))]))
        put(ae, "code", xs)
    put("image", "image", [np.column_stack([f, h, rng.normal(size=(n, 20))])] * 2)
    return reps, f, h


class Helpers(unittest.TestCase):
    def test_both_crossed_and_joined(self):
        rng = np.random.default_rng(0)
        rep = ("code", 3, None, rng.normal(size=(2, 10, 3)), rng.normal(size=(2, 4, 3)))
        b = B.both(rep)
        self.assertEqual(b[1], 6)
        for v in range(2):
            np.testing.assert_array_equal(b[3][v], np.hstack([rep[3][0], rep[3][1]]))
            np.testing.assert_array_equal(b[4][v], np.hstack([rep[4][0], rep[4][1]]))
        c = B.crossed(rep)
        np.testing.assert_array_equal(c[3][0], rep[3][1])
        np.testing.assert_array_equal(c[4][1], rep[4][0])
        j = B.joined({"a": rep, "b": B.crossed(rep)}, ["a", "b"])
        self.assertEqual(j[3].shape, (2, 10, 12))
        np.testing.assert_array_equal(j[3][1][:, 6:9], rep[3][1])
        x = {"T1": rep[3][0], "FLAIR": rep[3][1]}
        np.testing.assert_array_equal(B.side_by_side(x), b[3][0])

    def test_tasks(self):
        tasks = B.tasks_of(T.WIDTHS[2])  # 16 units, five seeds
        self.assertEqual(len(tasks), 5 * 2 * (T.PARTNERS + 3 * T.PREDICTORS))
        self.assertIn(("both", 76, "partner", "c16_s76", "c16_s77", None), tasks)
        self.assertIn(("same", 76, "other+own", "c16_s76", "ae16_s76", "own"), tasks)
        self.assertFalse([t for t in tasks if t[3].startswith("ae")])  # side C only


class Synthetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with mock.patch.object(T, "WIDTHS", SMALL):
            cls.runs = {m: B.synthetic_run(stand_in_synthetic(seed=i, misses=m), jobs=2)
                        for i, m in enumerate(DROPS)}

    def test_side_c_is_code_to_codes_block(self):
        rng = np.random.default_rng(1)
        results = []
        for t in T.tasks_of(SMALL[0]):
            results.append((t, {v: {ro: float(rng.uniform()) for ro in T.READOUTS} for v in T.VIEWS}))
        c_only = [(("same",) + t[1:], r) for t, r in results if t[0] == "C"]
        self.assertEqual(B.side_c(c_only), T.width_statistics(results)["C"])

    def test_the_same_mode_is_stage_141s_run(self):
        loaded = stand_in_synthetic(n=200, seed=9)
        with mock.patch.object(T, "WIDTHS", SMALL[:1]):
            old = T.synthetic_run(loaded, jobs=2)
            new = B.synthetic_run(loaded, jobs=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.json"
            path.write_text(json.dumps(old))
            r0 = B.replica_a0(new, path)
        self.assertTrue(r0["ok"])
        self.assertEqual(r0["of"], 4 * 3)  # four seeds, three kinds
        self.assertLess(r0["largest"], 1e-12)

    def test_a_gap_in_both_views_is_seen_and_closed_by_the_own_parts(self):
        rep = self.runs["both"]
        for w in ("10", "16"):
            c = rep["widths"][w]["both"]
            self.assertGreater(c["median_gap"], 0.05)
            self.assertTrue(c["all_above_zero"])
            self.assertGreater(c["closed_other+own"], 0.5)
        self.assertEqual(B.verdict_p2(rep), "sees it")
        json.dumps(rep)

    def test_a_gap_one_view_closes_is_seen_only_per_view(self):
        rep = self.runs["each"]
        for w in ("10", "16"):
            same, both = rep["widths"][w]["same"]["median_gap"], rep["widths"][w]["both"]["median_gap"]
            self.assertGreater(same, 0.05)
            self.assertLess(both, 0.5 * same)
        self.assertNotEqual(B.verdict_p2(rep), "sees it")

    def test_no_gap_is_blind(self):
        rep = self.runs["none"]
        for w in ("10", "16"):
            self.assertLess(rep["widths"][w]["both"]["median_gap"], 0.02)

    def test_verdict_p2(self):
        def rep(g10, g16, close=0.8, above=True):
            block = lambda g: {"both": {"median_gap": g, "all_above_zero": above, "closed_other+own": close}}  # noqa
            return {"widths": {"10": block(g10), "16": block(g16)}}

        self.assertEqual(B.verdict_p2(rep(0.03, 0.02)), "sees it")
        self.assertEqual(B.verdict_p2(rep(0.03, 0.019)), "partly")
        self.assertEqual(B.verdict_p2(rep(0.03, 0.03, close=0.4)), "partly")
        self.assertEqual(B.verdict_p2(rep(0.03, 0.03, above=False)), "partly")
        self.assertEqual(B.verdict_p2(rep(0.009, 0.005)), "blind")
        self.assertEqual(B.verdict_p2(rep(0.011, 0.005)), "partly")


class PartA(unittest.TestCase):
    def test_v_reads_per_scan_only_when_the_other_view_holds_it(self):
        reps, *_ = stand_in_adni(misses="each")
        rep = B.part_a(reps, boot_n=60)
        g141 = {ae: rep["same"][ae]["G"]["point"] for ae in T.AES}
        for ae in T.AES:
            self.assertGreater(g141[ae], 0.05)  # each view alone misses a factor
            self.assertLess(rep["both"][ae]["G"]["point"], 0.02)
        self.assertEqual(B.verdict_v(rep, g141), "per scan only")
        self.assertNotRegex(json.dumps(rep), r"\d{3}_S_\d{4}")

    def test_v_reads_survives_when_neither_view_holds_it(self):
        reps, *_ = stand_in_adni(misses="both", seed=1)
        rep = B.part_a(reps, boot_n=60)
        g141 = {ae: rep["same"][ae]["G"]["point"] for ae in T.AES}
        self.assertEqual(B.verdict_v(rep, g141), "survives")
        d = rep["described"]
        self.assertEqual(set(d), {"per_view", "both_autoencoders", "crossed", "image"})
        self.assertIn(f"{T.TARGETS[0]} <- {B.JOINED}", rep["P"])
        self.assertGreater(d["per_view"]["both"]["ae64"]["T1"]["G"]["point"], 0.05)

    def test_the_same_mode_is_stage_141s_part_b(self):
        reps, *_ = stand_in_adni(seed=2)
        old = T.adni_run(dict(reps), boot_n=40)
        new = B.part_a(dict(reps), boot_n=40)
        r = B.replica_a(new, old)
        self.assertTrue(r["ok"])
        self.assertEqual(r["of"], 2 * (1 + 3))
        self.assertLess(r["largest"], 1e-12)

    def test_gap_view_on_both_views_is_gap_block(self):
        rng = np.random.default_rng(3)
        labels = ["t", "p1", "p2", "x"]
        pairs = {("t", x): {v: {"kernel": rng.uniform(), "linear": rng.uniform()} for v in T.VIEWS} for x in labels[1:]}
        boots = {k: {v: rng.uniform(size=5) for v in T.VIEWS} for k in pairs}
        same = {k: {v: p["T1"] for v in T.VIEWS} for k, p in pairs.items()}
        same_b = {k: {v: b["T1"] for v in T.VIEWS} for k, b in boots.items()}
        self.assertEqual(B.gap_view(pairs, boots, ["t"], {"t": ["p1", "p2"]}, "x", "T1"),
                         T.gap_block(same, same_b, ["t"], {"t": ["p1", "p2"]}, "x"))

    def test_verdict_v(self):
        def rep(p64, lo64, hi64, p16, lo16, hi16):
            return {"both": {"ae64": {"G": {"point": p64, "lo": lo64, "hi": hi64}},
                             "ae16": {"G": {"point": p16, "lo": lo16, "hi": hi16}}}}

        g141 = {"ae64": 0.140, "ae16": 0.103}
        self.assertEqual(B.verdict_v(rep(0.08, 0.06, 0.10, 0.06, 0.04, 0.08), g141), "survives")
        self.assertEqual(B.verdict_v(rep(0.069, 0.06, 0.10, 0.06, 0.04, 0.08), g141), "partly")  # under half of .140
        self.assertEqual(B.verdict_v(rep(0.08, 0.06, 0.10, 0.06, -0.01, 0.08), g141), "partly")
        self.assertEqual(B.verdict_v(rep(0.01, -0.01, 0.04, 0.02, 0.00, 0.05), g141), "per scan only")
        self.assertEqual(B.verdict_v(rep(0.01, -0.01, 0.06, 0.02, 0.00, 0.05), g141), "partly")


class PartB(unittest.TestCase):
    def test_a1_content_is_stage_148s_arm_and_holds_what_the_autoencoders_share(self):
        reps, f, h = stand_in_adni(seed=4)
        n = len(f)
        reps = T.with_reduced(dict(reps), [S.YC], k=T.WIDTH)
        a1 = B.a1_content(reps, T.fold_list(n))
        _, _, shares, _ = S.arm_content(reps, "A1", n)
        for view in T.VIEWS:
            self.assertEqual(a1[view]["share"], shares[view])
            self.assertGreater(a1[view]["share"], 0.01)  # h is one of the autoencoder's 14 units
            first = a1[view]["scores"][:, 0]
            self.assertGreater(abs(np.corrcoef(first, h[:, 0])[0, 1]), 0.8)  # the left-over is h

    def test_x_separates_a_scan_specific_left_over_from_a_shared_one(self):
        rng = np.random.default_rng(5)
        n = 500
        t1, fl, shared = (rng.normal(size=(n, 3)) for _ in range(3))
        image = np.stack([np.column_stack([own, shared, rng.normal(size=(n, 10))])
                          @ np.linalg.qr(rng.normal(size=(16, 16)))[0] for own in (t1, fl)])
        rows = np.arange(0, n, 1)[rng.uniform(size=n) < 0.9]  # the subjects with acquisition
        acq = np.eye(3)[rng.integers(0, 3, len(rows))]  # unrelated to the scores
        noise = lambda: 0.3 * rng.normal(size=(n, 3))  # noqa: E731
        x_a1 = B.x_block({"T1": t1 + noise(), "FLAIR": fl + noise()}, image, rows, acq)
        x_c = B.x_block({"T1": shared + noise(), "FLAIR": shared + noise()}, image, rows, acq)
        for view in T.VIEWS:
            self.assertGreater(x_a1[view]["residual"]["own"]["kernel"], 0.5)
            self.assertLess(x_a1[view]["residual"]["other"]["kernel"], 0.05)
        self.assertGreater(x_a1["S"], 0.4)
        self.assertLess(abs(x_c["S"]), 0.05)
        self.assertEqual(B.verdict_x(x_a1, x_c), "scan-specific")
        self.assertEqual(B.verdict_x(x_c, x_c), "not scan-specific")

    def test_x_takes_acquisition_out(self):
        rng = np.random.default_rng(6)
        n = 500
        level = rng.integers(0, 4, n)
        onehot = np.eye(4)[level]
        effect = onehot @ rng.normal(size=(4, 3)) * 2
        image = np.stack([np.column_stack([onehot @ rng.normal(size=(4, 6)), rng.normal(size=(n, 10))])
                          for _ in range(2)])
        scores = {view: effect + 0.2 * rng.normal(size=(n, 3)) for view in T.VIEWS}
        rows = np.arange(n)
        x = B.x_block(scores, image, rows, onehot)
        for view in T.VIEWS:
            self.assertGreater(x[view]["raw"]["own"]["kernel"], 0.5)
            self.assertLess(x[view]["residual"]["own"]["kernel"], 0.1)
        self.assertEqual(B.verdict_x(x, x), "unreadable")
        resid = B.residualized(scores["T1"], onehot)
        self.assertLess(np.abs(np.corrcoef(resid[:, 0], effect[:, 0])[0, 1]), 0.2)

    def test_verdict_x(self):
        def blk(own, s):
            return {"T1": {"residual": {"own": {"kernel": own}}}, "FLAIR": {"residual": {"own": {"kernel": own}}}, "S": s}

        self.assertEqual(B.verdict_x(blk(0.3, 0.12), blk(0.3, 0.04)), "scan-specific")
        self.assertEqual(B.verdict_x(blk(0.3, 0.12), blk(0.3, 0.06)), "partly")
        self.assertEqual(B.verdict_x(blk(0.3, 0.05), blk(0.3, 0.0)), "not scan-specific")
        self.assertEqual(B.verdict_x(blk(0.3, 0.08), blk(0.3, 0.0)), "partly")
        self.assertEqual(B.verdict_x(blk(0.09, 0.3), blk(0.3, 0.0)), "unreadable")

    def test_part_b_end_to_end(self):
        reps, f, h = stand_in_adni(seed=7)
        n = len(f)
        rng = np.random.default_rng(7)
        idx = np.arange(n)
        fams = {"anatomy": (idx[:350], np.column_stack([f[:350, :3], rng.normal(size=(350, 2))])),
                "clinical": (idx[20:], rng.normal(size=(n - 20, 4))),
                "acquisition": (idx[10:], np.eye(3)[rng.integers(0, 3, n - 10)]),
                "scan statistics": (idx, np.column_stack([h, rng.normal(size=(n, 3))])),
                "geometry": (idx, rng.normal(size=(n, 8)))}
        plasma = (idx[:200], rng.normal(size=(200, 4)))
        block, a1 = B.part_b(reps, n, fams, plasma, N.stacked(reps["image"]))
        text = json.dumps(block)
        self.assertNotRegex(text, r"\d{3}_S_\d{4}")
        for view in T.VIEWS:
            self.assertEqual(len(block["A1"][view]["directions"]), N.TOP)
            self.assertIn("named by scan statistics", block["A1"][view]["directions"][0]["name"])
            self.assertEqual(a1[view]["scores"].shape, (n, N.TOP))
        self.assertEqual(set(block["contrastive"]), {B.C143, "ae64"})
        self.assertEqual(set(block["X"]["whole"]), set(B.WHOLE))
        self.assertEqual(block["X"]["subjects"], n - 10)
        self.assertGreater(block["X"]["A1"]["T1"]["residual"]["own"]["kernel"], 0.15)  # the image holds h (one of three
        # directions; the other two are noise)


class Rules(unittest.TestCase):
    def test_the_replicas_gate_the_rules(self):
        with mock.patch.object(T, "WIDTHS", SMALL):
            syn = B.synthetic_run(stand_in_synthetic(n=200, seed=11), jobs=2)
        reps, f, h = stand_in_adni(seed=8)
        n = len(f)
        rng = np.random.default_rng(8)
        idx = np.arange(n)
        fams = {name: (idx, rng.normal(size=(n, 3))) for name in N.FAMILIES}
        fams["acquisition"] = (idx, np.eye(3)[rng.integers(0, 3, n)])
        block, _ = B.part_b(reps, n, fams, (idx[:10], rng.normal(size=(10, 4))), N.stacked(reps["image"]))
        score = {"A": B.part_a(reps, boot_n=40), "B": block}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for d in ("stage141", "stage143"):
                (tmp / d).mkdir()
            (tmp / "stage141" / "synthetic.json").write_text(json.dumps(
                {"widths": {w: {"C": b["same"]} for w, b in syn["widths"].items()}}))
            (tmp / "stage141" / "score.json").write_text(json.dumps({"M": score["A"]["same"]}))
            (tmp / "stage143" / "score.json").write_text(json.dumps(block["contrastive"]))
            (tmp / "s148.json").write_text(json.dumps(
                {"arms": {"A1": {"shares": {v: block["A1"][v]["share"] for v in T.VIEWS}}}}))
            (tmp / "syn.json").write_text(json.dumps(syn))
            (tmp / "score.json").write_text(json.dumps(score))
            paths = dict(stage141=tmp / "stage141", stage143=tmp / "stage143")
            v = B.rules(tmp / "syn.json", tmp / "score.json", stage148=tmp / "s148.json",
                        summary_path=tmp / "rules.txt", **paths)
            self.assertTrue(v["replica_A0"] and v["replica_A"] and v["replica_B"])
            self.assertNotIn("not read", v["V"] + v["D"] + v["N"] + v["X"])
            self.assertTrue((tmp / "rules.txt").read_text().startswith("== Stage 154"))
            self.assertEqual(json.loads((tmp / "rules.json").read_text()), v)
            pending = B.rules(tmp / "syn.json", tmp / "score.json", stage148=tmp / "missing.json", **paths)
            self.assertTrue(pending["D"].startswith("not read (stage 148"))
            with mock.patch.object(B, "verdict_p2", lambda r: "blind"):
                self.assertEqual(B.rules(tmp / "syn.json", tmp / "score.json", **paths)["V"], "not read (P2: blind)")
            with mock.patch.object(B, "verdict_p2", lambda r: "partly"):
                self.assertIn("caveat", B.rules(tmp / "syn.json", tmp / "score.json", **paths)["V"])
            shifted = {w: {"C": {"seeds": {}}} for w in syn["widths"]}
            for w, b in syn["widths"].items():
                for s, r in b["same"]["seeds"].items():
                    gap = {k: {"kernel": g["kernel"] + 0.01} for k, g in r["gap"].items()}
                    shifted[w]["C"]["seeds"][s] = {"gap": gap}
            (tmp / "stage141" / "synthetic.json").write_text(json.dumps({"widths": shifted}))
            off = B.rules(tmp / "syn.json", tmp / "score.json", **paths)
            self.assertFalse(off["replica_A0"])
            self.assertTrue(off["V"].startswith("not read"))


if __name__ == "__main__":
    unittest.main()
