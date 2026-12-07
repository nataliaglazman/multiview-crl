"""Tests for stage 139's own_parts.py, on stand-in data (no ADNI data). Run from the repo root:

cd /home/ng24/projects/multiview-crl && PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. \
    python -m unittest out/burden_feasibility_20261102/causal/stage139/test_own_parts.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the pinned adni_anchors.py, shared_measures.py and adni_confounding.py come first
import adni_anchors as A  # noqa: E402
import adni_confounding as C  # noqa: E402
import own_parts as O  # noqa: E402
import shared_measures as SM  # noqa: E402

FAMILY_OF = ["SV", "CV", "TA", "SA"]


def subject(i):
    return f"011_S_{i:04d}"


def stand_in(n_train=300, n_held=120, groups=8, per_group=4, seed=0):
    """Measures driven by three strong global axes and eight weaker own factors (each shared by four measures), and
    representations: the image and the charts carry both, the autoencoders only the global axes."""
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

    with_own = code([g, s], 2)
    image = code([g, s], 6)
    without = code([g], 10)
    reps = {"image": ("image", image.shape[2], None, image[:, :n_train], image[:, n_train:])}
    for label in SM.PICKS + SM.CHARTS:
        reps[label] = ("code", with_own.shape[2], None, with_own[:, :n_train], with_own[:, n_train:])
    for label in SM.AES:
        reps[label] = ("code", without.shape[2], None, without[:, :n_train], without[:, n_train:])
    noise = rng.normal(size=(2, n, 6))
    reps["ae64" + A.UNTRAINED] = ("floor", 6, "ae64", noise[:, :n_train], noise[:, n_train:])
    return ids, raw, cols, reps, n_train


class Own(unittest.TestCase):
    def test_residuals_are_orthogonal_to_the_training_components(self):
        rng = np.random.default_rng(0)
        base = rng.normal(size=(250, 3)) @ rng.normal(size=(3, 12)) + 0.3 * rng.normal(size=(250, 12))
        x_tr, x_he = base[:200] * 5 + 7, base[200:] * 5 + 7
        r_tr, r_he, share, own_share = O.own(x_tr, x_he, 3)
        z_tr = (x_tr - x_tr.mean(0)) / x_tr.std(0)
        z_he = (x_he - x_tr.mean(0)) / x_tr.std(0)
        _, sv, vt = np.linalg.svd(z_tr, full_matrices=False)
        v = vt[:3].T
        self.assertLess(np.abs(r_tr @ v).max(), 1e-8)  # nothing left along the top three axes
        np.testing.assert_allclose(r_he, z_he - z_he @ v @ v.T, atol=1e-10)  # held-out: the training loadings
        self.assertAlmostEqual(share, (sv[:3] ** 2).sum() / (sv**2).sum())
        self.assertGreater(share, 0.8)
        self.assertTrue(((own_share > 0) & (own_share < 0.5)).all())
        z0_tr, z0_he, share0, own0 = O.own(x_tr, x_he, 0)
        np.testing.assert_allclose(z0_tr, z_tr, atol=1e-8)
        self.assertEqual(share0, 0.0)
        self.assertTrue((own0 == 1).all())


class Table(unittest.TestCase):
    def test_the_subjects_every_family_shares(self):
        ids, raw, cols, reps, n_train = stand_in(n_train=80, n_held=40)
        for i in (0, 1, 85):  # fail one family each, as a QC fail would
            icv, values, passed = raw[ids[i]]
            family = "SV" if i != 1 else "TA"
            passed = dict(passed, **{family: False})
            values = {c: (np.nan if f == family else values[c]) for c, f in cols}
            raw[ids[i]] = (icv, values, passed)
        names, rows_tr, rows_he, x_tr, x_he, meta, dropped = O.table(raw, cols, ids[:n_train], ids[n_train:], set(ids))
        self.assertNotIn(SM.ICV, names)
        self.assertEqual(sorted(names), sorted(c for c, _ in cols))
        self.assertEqual(len(rows_tr), n_train - 2)
        self.assertEqual(len(rows_he), len(ids) - n_train - 1)
        self.assertNotIn(0, rows_tr.tolist())
        self.assertNotIn(5, rows_he.tolist())  # subject 85 is held-out row 5
        groups, _, _ = SM.targets(raw, cols, ids[:n_train], ids[n_train:], set(ids))
        for g_names, tr, he, y_tr, y_he in groups:  # the same values as stage 138's targets on those rows
            for j, name in enumerate(g_names):
                if name == SM.ICV:
                    continue
                at = {r: i for i, r in enumerate(tr.tolist())}
                np.testing.assert_allclose(x_tr[:, names.index(name)], y_tr[[at[r] for r in rows_tr.tolist()], j])
        self.assertEqual(x_he.shape, (len(rows_he), len(names)))


def stats_with(points, intervals, readable=25):
    stats = {"readable": [f"m{i}" for i in range(readable)], "D": {}}
    for ae, p, (lo, hi) in zip(SM.AES, points, intervals):
        stats["D"][ae] = {O.CHART14: {"point": p, "lo": lo, "hi": hi}}
    return stats


class Rules(unittest.TestCase):
    def test_verdicts(self):
        self.assertEqual(O.verdict_o(stats_with((-0.05, -0.04), ((-0.08, -0.02), (-0.07, -0.01)))), "falls behind")
        self.assertEqual(O.verdict_o(stats_with((-0.05, -0.04), ((-0.08, 0.01), (-0.07, -0.01)))), "partly")
        self.assertEqual(O.verdict_o(stats_with((-0.05, -0.02), ((-0.08, -0.02), (-0.04, -0.01)))), "partly")
        self.assertEqual(O.verdict_o(stats_with((0.04, 0.05), ((0.01, 0.07), (0.02, 0.08)))), "better")
        self.assertEqual(O.verdict_o(stats_with((0.005, -0.008), ((-0.02, 0.03), (-0.03, 0.01)))), "no difference")
        self.assertEqual(O.verdict_o(stats_with((0.005, -0.008), ((-0.02, 0.04), (-0.03, 0.01)))), "partly")
        self.assertEqual(O.verdict_o(stats_with((-0.05, -0.04), ((-0.08, -0.02), (-0.07, -0.01)), 19)), "unreadable")


class Anchors(unittest.TestCase):
    def test_stage_112s_own_parts_split_back_and_replicated(self):
        rng = np.random.default_rng(3)
        n_train, n_held = 120, 50
        ids = np.array([subject(i) for i in range(n_train + n_held)])
        values, cov = {}, {}
        for i, s in enumerate(ids):
            v = rng.normal(size=len(A.ANCHORS))
            if i == 7:
                v[A.ANCHORS.index("wmh")] = np.nan  # left out, as stage 112 leaves out a missing anchor
            values[s] = v
            if i != 9:  # no covariates: left out
                cov[s] = np.array([70 + 5 * rng.normal(), float(i % 2), 16.0, float(i % 3)])
        near = set(ids)
        rows_tr, rows_he, u_tr, u_he, share = O.anchor_targets(values, near, cov, ids[:n_train], ids[n_train:])
        self.assertEqual(len(rows_tr), n_train - 2)
        self.assertEqual(len(rows_he), n_held)
        z_tr, z_he = C.anatomy(values, ids[:n_train], ids[n_train:], rows_tr, rows_he)
        w = np.stack([cov[ids[i]] for i in rows_tr] + [cov[ids[n_train + i]] for i in rows_he])
        u, expected = C.own_parts(np.concatenate([z_tr, z_he]), w)
        np.testing.assert_allclose(np.concatenate([u_tr, u_he]), u)
        self.assertEqual(list(share.values()), expected)
        reps = {"image": ("image", 4, None, rng.normal(size=(2, n_train, 4)), rng.normal(size=(2, n_held, 4)))}
        for label in (O.CHART14,) + SM.AES:
            reps[label] = ("code", 4, None, rng.normal(size=(2, n_train, 4)), rng.normal(size=(2, n_held, 4)))
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "score122.json"
            old.write_text(json.dumps({"describe": {"all": {"own share of each structure": share}}}))
            out = O.anchors(reps, ids[:n_train], ids[n_train:], values, near, cov, old, boot_n=30)
        self.assertEqual(out["replica"]["within"], 5)
        self.assertEqual(set(out["d"]), set(SM.AES))
        self.assertEqual(set(out["d"]["ae64"]["T1"]), set(C.STRUCTURES))


class EndToEnd(unittest.TestCase):
    def test_an_autoencoder_without_the_own_parts_falls_behind(self):
        ids, raw, cols, reps, n_train = stand_in()
        report = O.run(reps, ids[:n_train], ids[n_train:], raw, cols, set(ids), ks=(0, O.RULE_K), boot_n=50)
        stats = report["k"][str(O.RULE_K)]["statistics"]
        self.assertGreaterEqual(len(stats["readable"]), O.MIN_READABLE)
        self.assertEqual(O.verdict_o(stats), "falls behind")
        self.assertLess(stats["D"]["ae64"][O.CHART14]["point"], -0.2)
        self.assertGreater(report["k"][str(O.RULE_K)]["share"], 0.3)
        self.assertIn("ae64", stats["gain"])
        report["anchors"] = {"subjects": {"train": 0, "heldout": 0}, "own_share": {s: 0.5 for s in C.STRUCTURES},
                             "r2": {}, "d": {}}
        text = json.dumps(report)
        self.assertNotRegex(text, r"\d{3}_S_\d{4}")  # nothing per subject
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "score.json"
            path.write_text(text)
            v = O.rules(path, Path(tmp) / "rules.txt")
            self.assertTrue((Path(tmp) / "rules.txt").read_text().startswith("== Stage 139"))
        self.assertEqual(v["O"], "falls behind")

    def test_level_codes_show_no_difference(self):
        ids, raw, cols, reps, n_train = stand_in(seed=4)
        for label in SM.AES:  # the autoencoders now carry what the charts carry
            reps[label] = reps[O.CHART14]
        report = O.run(reps, ids[:n_train], ids[n_train:], raw, cols, set(ids), ks=(O.RULE_K,), boot_n=50)
        self.assertEqual(O.verdict_o(report["k"][str(O.RULE_K)]["statistics"]), "no difference")


if __name__ == "__main__":
    unittest.main()
