"""Tests for stage 314 (ways314.py). Made-up data only: no ADNI data."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import bias304 as L
import both304 as B
import breakdown312 as D
import code_to_code as T
import core281 as C
import score260
import test_both304 as Q
import ways314 as W

N_TRAIN, N, UNITS = 260, 400, 60
R = np.random.default_rng(3)
S = R.standard_normal((N, 4))


def rep(t1, flair):
    x = np.stack([t1, flair])
    return ("code", x.shape[2], None, x[:, :N_TRAIN], x[:, N_TRAIN:])


def code(mix, noise=2.0):
    return S @ mix + noise * R.standard_normal((N, UNITS))


def ways(r, y, groups=None):
    """Every way's R2 on new people, averaged over the columns of y."""
    W.G.codes, W.G.n_train = {"X": {42: r}}, N_TRAIN
    W.G.groups = {"fs": (np.arange(N), y, None, C.BOOT_SEED_FS, groups or {"whole": (np.arange(y.shape[1]),) * 2})}
    got = W.read("fs", "X", 42)
    return dict(zip(got["ways"], got["r2"].mean(1))), got


class Ways(unittest.TestCase):
    def test_left_out_formula(self):
        """The formula equals fitting the ridge again without each person, intercept included."""
        r = np.random.default_rng(0)
        x, y, pens = r.standard_normal((30, 45)), r.standard_normal((30, 3)), np.array([.5, 20., .5])
        got = W.left_out(x, y, pens)
        for i in range(30):
            keep = np.arange(30) != i
            mx, my = x[keep].mean(0), y[keep].mean(0)
            for j, p in enumerate(pens):
                b = np.linalg.solve((x[keep] - mx).T @ (x[keep] - mx) + p * np.eye(45), (x[keep] - mx).T @ (y[keep, j] - my[j]))
                self.assertAlmostEqual(got[i, j], y[i, j] - my[j] - (x[i] - mx) @ b, places=8)

    def test_averaging_needs_matched_codes(self):
        y, a, b = S + .3 * R.standard_normal((N, 4)), R.standard_normal((4, UNITS)), R.standard_normal((4, UNITS))
        same, _ = ways(rep(code(a), code(a)), y)
        self.assertGreater(same["code"], max(same["T1"], same["FLAIR"]) + .02)
        self.assertGreater(same["code"], same["side"] - .01)  # with ideal matched codes the reader finds the average by itself (see toy314.py)
        apart, _ = ways(rep(code(a), code(b)), y)
        self.assertLess(apart["code"], apart["side"])
        copies, got = ways(rep(*[code(a)] * 2), y)
        for w in ("FLAIR", "code", "code25", "code75", "votes"):
            self.assertAlmostEqual(copies[w], copies["T1"], places=6)
        self.assertAlmostEqual(copies["side"], copies["T1"], delta=.01)
        t1, flair = W.match(rep(code(a), code(b))), W.match(rep(code(a), code(a)))
        self.assertTrue(max(np.abs(t1)) < .15 < min(flair))

    def test_best_way_is_not_picked_by_the_scored_people(self):
        y, a = S[:, :2] + .3 * R.standard_normal((N, 2)), R.standard_normal((4, UNITS))
        r, tabs = rep(code(a), R.standard_normal((N, UNITS))), {"p": (np.array([0]), np.array([0])), "q": (np.array([1]), np.array([1]))}
        got = ways(r, y, tabs)[1]
        picks = json.loads(got["picks"])
        self.assertEqual({len(v) for v in picks.values()}, {5})
        self.assertNotIn(1, picks["p"] + picks["q"])  # FLAIR holds nothing here
        held = T.fold_list(N)[0]
        y2 = y.copy()
        y2[held] = 50 * R.standard_normal((len(held), 2))
        self.assertEqual([v[0] for v in json.loads(ways(r, y2, tabs)[1]["picks"]).values()], [v[0] for v in picks.values()])

    def test_useless_numbers_keep_groups_apart(self):
        t1 = np.arange(N, dtype=float)[:, None] * np.ones(2)
        x = W.useless(rep(t1, t1 + 1000), N_TRAIN, 42)
        np.testing.assert_array_equal(x[:, :2], t1)
        z = x[:, 2].astype(int) - 1000
        self.assertEqual((sorted(z[:N_TRAIN]), sorted(z[N_TRAIN:])), (list(range(N_TRAIN)), list(range(N_TRAIN, N))))
        self.assertLess((z == np.arange(N)).mean(), .05)

    def test_strength(self):
        """A feature that moves many voxels is stronger than one that moves few, chance gives about 0, and the shares are the truth."""
        r = np.random.default_rng(1)
        f, x = r.standard_normal((900, 3)), r.standard_normal((900, 3000)).astype(np.float32)
        x[:, :300] += .8 * f[:, :1].astype(np.float32)
        x[:, 300:330] += .8 * f[:, 1:2].astype(np.float32)
        s, total = W.shares(x, f), 3000 + 330 * .64
        np.testing.assert_allclose(s, [300 * .64 / total, 30 * .64 / total, 0], atol=.002)
        self.assertGreater(s[0], s[1])
        self.assertGreater(s[1], 4 * abs(s[2]))

    def test_words(self):
        w = ("up", "down", "level")
        self.assertEqual([W.word(x, *w) for x in ([.01, .001, .02], [.02, -.001, .04], [.009, .001, .02], [-.01, -.02, -.001], [-.02, -.05, .01])],
                         ["up", "level", "level", "down", "level"])

    def test_recorded_files(self):
        self.assertEqual(W.recorded_files("A1", "own", "side"), ["stage304/finer/parts/A1_own_both.npz"])
        self.assertEqual(W.recorded_files("R", "wmh", "T1"), ["stage304/quick/parts/wmh_T1_R.npz"])
        self.assertEqual(W.recorded_files("A128", "whole", "FLAIR"), ["stage304/widths/parts/w128_whole_FLAIR_A.npz"])
        self.assertEqual(W.recorded_files("R64", "wmh", "side")[1], "stage312/parts/64_wmh_ucd_both_Rstop_s1.npz")

    def test_rehearsal(self):
        """Everything from loading to the rules on stand-in codes and scans; T1, FLAIR and side by side repeat both304's own reads."""
        r, names = np.random.default_rng(5), ["ST128SV", "a", "b", "c"]
        ids = (np.array([f"t{i}" for i in range(Q.N_TRAIN)]), np.array([f"h{i}" for i in range(Q.N - Q.N_TRAIN)]))
        whole = (Q.Z @ r.standard_normal((3, 4)) + .5 * r.standard_normal((Q.N, 4)))[Q.ROWS]
        own, cov = whole[:, ::-1] + .5 * r.standard_normal(whole.shape), r.standard_normal((len(Q.ROWS), 2))
        side = {c: {int(lab.rsplit("_s", 1)[1]): Q.REPS[lab] for lab in B.CODES[c]} for c in "RA"}
        codes = {m: side[c] for m, (_, c) in W.MAIN.items()} | {m: side["A" if m == "P" else "R"] for m in W.OTHERS}
        tabs = {"whole": (whole, None, C.BOOT_SEED_FS), "own": (own, None, C.BOOT_SEED_FS), "wmh": (whole[:, :1], cov, C.BOOT_SEED)}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(W, "M", 4), mock.patch.object(W, "FAINT", 1):
            adni, bank, out = (Path(tmp) / x for x in ("adni", "bank", "out"))
            for f in ("stage304/quick/parts", "stage304/widths/parts", "stage304/finer/parts", "stage304/bias/parts", "stage312/parts"):
                (adni / f).mkdir(parents=True)
            bank.mkdir()
            for t, (y, cv, seed) in tabs.items():
                for w in ("T1", "FLAIR", "side"):
                    for c in "RA":
                        score260.RECORD.clear()
                        r2 = B.read(Q.REPS, Q.ROWS, Q.N_TRAIN, y, cv, seed, {"side": "both"}.get(w, w), B.CODES[c])[0]
                        for m in codes:
                            if codes[m] is side[c]:
                                for i, f in enumerate(W.recorded_files(m, t, w)):
                                    np.savez(adni / f, r2=r2[i] if "stage312" in f else r2)
            for c in "RA":
                e = L.estimate({s: B.block(k, "both")[Q.ROWS] for s, k in side[c].items()}, whole[:, [0]], [B.LESION], Q.ROWS >= Q.N_TRAIN, C.BOOT_SEED_FS)
                np.savez(adni / f"stage304/bias/parts/best_both_{c}_0of1.npz", names=names[:1], bias=np.array([e["bias"][s] for s in W.RUNS]))
            z = np.hstack([whole, own])
            full = np.zeros((Q.N, 8))
            full[Q.ROWS] = z
            for key in ("t1", "flair"):
                x = 100 + 5 * r.standard_normal((Q.N, 6, 6, 6))
                x[:, 1:5, 1:5, 1:3] += 4 * full[:, 4, None, None, None]  # own part of the first measure: many voxels, both scans
                if key == "flair":
                    x[:, 1, 1, 4] += 12 * full[:, 6]  # own part of the third: one voxel, FLAIR only
                x[:, 0] = 0
                for s, k in (("train", slice(0, Q.N_TRAIN)), ("val", slice(Q.N_TRAIN, Q.N_TRAIN + 25)), ("test", slice(Q.N_TRAIN + 25, None))):
                    np.save(bank / f"{s}_{key}.npy", x[k].astype(np.float16))
                    np.save(bank / f"{s}_ids.npy", np.concatenate(ids)[k])
            (Path(tmp) / "types.json").write_text(json.dumps({"White-matter lesions": names[:1], "the rest": names[1:]}))
            a = SimpleNamespace(out=str(out), procs=10, adni=str(adni), bank2=str(bank))
            readable = {"whole": np.array([True] * 4), "own": np.array([True, True, False, False])}
            loaded = (names, readable, (Q.ROWS, z, None, C.BOOT_SEED_FS), (Q.ROWS, whole[:, :1], cov, C.BOOT_SEED))
            with mock.patch.object(W, "load", return_value=(codes, ids)), mock.patch.object(W, "tables", return_value=loaded), \
                    mock.patch.object(D, "TYPES", Path(tmp) / "types.json"):
                W.read_cmd(a)
                W.read_cmd(a)  # a restarted pod reads its saved parts
            d = json.loads((out / "result.json").read_text())
            self.assertLess(max(d["gate"].values()), 1e-6)
            self.assertEqual(len(d["gate"]), 13 * 9 + 2)
            c = d["cells"]
            self.assertAlmostEqual(d["rule1"]["average"][0], c["R"]["code"]["average"][0] - c["R"]["side"]["average"][0], places=9)
            self.assertAlmostEqual(d["rule2"]["faint third"][0], c["R"]["best"]["faint third"][0] - c["A"]["best"]["faint third"][0], places=9)
            self.assertAlmostEqual(d["rule3"]["average"][0], c["mixed"]["joined"]["average"][0] - max(c[m]["joined"]["average"][0] for m in ("twoR", "twoA")), places=9)
            self.assertTrue(all(x[1] <= x[0] + .05 and x[0] - .05 <= x[2] for x in d["rule2"].values()))
            s = d["strength"]
            self.assertEqual(int(np.argmax(np.maximum(s["T1"]["own"], s["FLAIR"]["own"]))), 0)
            self.assertGreater(s["FLAIR"]["own"][2], 2 * s["T1"]["own"][2])
            self.assertEqual(sum(d["picks"]["R"]["whole"].values()), 15)
            text = json.dumps(d) + "".join(p.read_text() for p in out.glob("*.txt"))
            self.assertFalse(any(f'"{i}"' in text for k in ids for i in k))
            self.assertTrue(W.rule(out / "result.json", out / "rule.txt"))
            self.assertIn("RULE 3", (out / "rule.txt").read_text())
            d["gate"]["x"] = .01
            (out / "bad.json").write_text(json.dumps(d))
            self.assertFalse(W.rule(out / "bad.json"))


if __name__ == "__main__":
    unittest.main()
