"""Tests for stage 309 (score309.py). Made-up data only: no ADNI data."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import core287 as C
import score281 as L
import score291 as D
import score309 as M
import seed_stability as S

N, TRAIN, UNITS = 420, 300, 60


def small(seed=0):
    """E512 and R_stop hold five things more than P512 and ae512; the 10,000-step codes are the final ones with more noise."""
    r = np.random.default_rng(seed)
    z, more = r.standard_normal((N, 12)), r.standard_normal((N, 5)) * 1.5
    see = lambda h, noise: np.stack([h @ r.standard_normal((h.shape[1], UNITS)) + noise * r.standard_normal((N, UNITS)) for _ in range(2)])
    out = {lab: see(np.hstack((z, more)), .8) for arm in ("R", "E") for lab in M.ARMS[arm]}
    out.update({lab: see(z, .8) for arm in ("A", "P") for lab in M.ARMS[arm]})
    return {**out, **{lab: see(np.hstack((z, more)) if arm == "E10" else z, 1.5) for arm in ("E10", "P10") for lab in M.ARMS[arm]}}


class Stage309(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codes = small()
        cls.gap = {p: M.gap(cls.codes, TRAIN, p, boot=60, wide=25) for p in M.PAIRS}

    def test_paths_and_steps(self):
        p = {k: str(v) for k, v in M.paths("/adni").items()}
        self.assertEqual((len(p), len(set(p.values()))), (18, 18))
        self.assertEqual(p["E512_s1"], "/adni/stage251/exports/adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s1.npz")
        self.assertEqual(p["P51210_s42"], "/adni/stage251/exports_10k/adni_n4_96_codebatch_predict0_c512_20k_j3_aerecon_s42_step10k.npz")
        self.assertEqual(set(M.wanted_steps()), set(p) - set(L.LABS["A"]))

    def test_gap_is_stage_287s(self):
        labs, train, new = M.ARMS["R"] + M.ARMS["A"], np.arange(TRAIN), np.arange(TRAIN, N)
        ys, preds = C.cross_fits({k: self.codes[k] for k in labs}, {p: [t for t in labs if t != p] for p in labs}, C.targets({k: self.codes[k] for k in labs}, train, 25), S.fold_list(N))
        counts = S.counts_of(len(new), 60, C.BOOT_SEED)
        for k in (C.K, 25):
            means = C.view_mean(C.pair_a(ys, preds, new, k))
            for x, y in (("R", "A"), ("A", "R")):
                want = C.g_summary(C.g_point(means, M.ARMS[x], M.ARMS[y])[0], C.g_boot(ys, preds, new, counts, M.ARMS[x], M.ARMS[y], k))
                for key, v in want.items():
                    self.assertAlmostEqual(self.gap["RA"][f"{x}_k{k}"][key], v, places=9)

    def test_planted_content_is_found(self):
        ep = self.gap["EP"]
        self.assertGreater(ep[f"E_k{C.K}"]["lo"], .03)
        self.assertLess(ep[f"P_k{C.K}"]["G"], M.MIRROR)
        self.assertGreater(ep[f"on_R_k{C.K}"]["lo"], .03)

    def test_old_cut_is_stage_291s(self):
        named = {k: self.codes[k] for k in L.LABS["R"] + L.LABS["A"]}
        parts, _ = D.decompose(named, TRAIN)
        want = np.mean([D.transfer(parts["A", "residual", s], None)["X"][0] for s in range(3)])
        self.assertAlmostEqual(M.cut(self.codes, TRAIN, "RA", "old", draws=5)["A"]["X"]["r2"], want, places=9)

    def test_same_cut_treats_aligned_scans_alike(self):
        for w in M.aligned(draws=1):
            self.assertLess(abs(w["same"][0] - w["same"][1]), .02)
            self.assertGreater(w["old"][0] - w["old"][1], .05)

    def test_words(self):
        q = lambda s, x, lo=.01: {"S": {"r2": s}, "X": {"r2": x, "ci": [lo, 1]}}
        self.assertEqual([M.carries(x) for x in (q(.04, .04), q(.2, .1), q(.2, .1, -.01), q(.2, .049), q(.2, .05), q(.09, .046))],
                         ["nothing to test", "yes", "partly", "tied to one scan type", "partly", "partly"])
        g = lambda v, lo: {"G": v, "lo": lo, "hi": 1}
        self.assertEqual([M.yes(g(.03, .01)), M.yes(g(.029, .01)), M.yes(g(.2, -.01)), M.yes(g(.05, .01), M.MIRROR)], ["yes", "not shown", "not shown", "not shown"])

    def test_join_and_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rename = lambda g: {k.replace("_k25", f"_k{C.K_WIDE}"): v for k, v in g.items()}
            gaps = {p: rename(g) for p, g in self.gap.items()}
            for x, v in M.G287.items():
                gaps["RA"][f"{x}_k{C.K}"]["G"] = v
            cuts = {(p, h): M.cut(self.codes, TRAIN, p, h, draws=20) for p in ("RA", "EP") for h in ("old", "same")}
            for x, q in M.X291.items():
                for k, v in q.items():
                    cuts["RA", "old"][x][k]["r2"] = v
            for p, g in gaps.items():
                (tmp / f"gap_{p}.json").write_text(json.dumps(g))
            for (p, h), c in cuts.items():
                (tmp / f"cut_{p}_{h}.json").write_text(json.dumps(c))
            (tmp / "aligned.json").write_text(json.dumps([{"world": [0, 1, 1], "same": [.1, .11], "old": [.3, .1]}]))
            M.join(tmp / "score.json", tmp)
            self.assertTrue(M.rule(tmp / "score.json", tmp / "rule.txt"))
            self.assertIn("RULE 1, E512's gap against P512", (tmp / "rule.txt").read_text())
            d = json.loads((tmp / "score.json").read_text())
            d["aligned_miss"] = .03
            (tmp / "bad.json").write_text(json.dumps(d))
            self.assertFalse(M.rule(tmp / "bad.json"))


if __name__ == "__main__":
    unittest.main()
