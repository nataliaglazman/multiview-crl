"""Tests of agree305.py on made-up codes. python test_agree305.py [Truth|Same|Whole]"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage222"), str(HERE.parent / "stage288"), str(HERE.parent / "stage236")]
import agree305 as A  # noqa: E402
import score305 as P  # noqa: E402
import seed_stability as S  # noqa: E402

ADNI = (1121, 275, 156)  # the real counts of people


def world(rng, n, scales, units=32, seeds=P.SEEDS, bend=0.0):
    """{seed: (2, n, units)}. scales: the sizes of the sources every seed and scan holds (content), those every seed holds but
    one scan shows (scan), those one seed holds in both scans (own), and those only one code holds (alone)."""
    content = rng.normal(size=(n, len(scales["content"])))
    scan = rng.normal(size=(2, n, len(scales["scan"])))
    out = {}
    for s in seeds:
        own = rng.normal(size=(n, len(scales["own"])))
        views = []
        for v in range(2):
            z = np.hstack([content * scales["content"], scan[v] * scales["scan"], own * scales["own"],
                           rng.normal(size=(n, len(scales["alone"]))) * scales["alone"]])
            x = z @ rng.normal(size=(z.shape[1], units))
            views.append(x + bend * np.tanh(x) * x.std())
        out[s] = np.stack(views)
    return out


class Truth(unittest.TestCase):
    """What the measure reads at ADNI's counts when the answer is known."""

    def test_known_shares(self):
        """The part no seed shares scores a little below 0 when a readout has few people to fit on, so a reads low at ADNI's
        counts. With more people the gap must close; a mistake in the measure would stay."""
        gaps = {}
        for counts in (ADNI, (1121, 800, 400)):
            x = world(np.random.default_rng(1), sum(counts), {"content": [1] * 10, "scan": [1] * 4, "own": [1] * 4, "alone": [1] * 2})
            r = A.agreement(x, counts)
            got = {k: r[k]["a_all"]["median"] for k in A.KINDS}
            gaps[counts] = [got[k] - want for k, want in (("a_new", 0.70), ("s", 0.50), ("w", 0.70))]
            print(f"known shares .70, .50, .70 on {counts[1] + counts[2]} new people: read " + ", ".join(f"{k} {v:.3f}" for k, v in got.items())
                  + f"; validation {r['a_new']['a_val']['median']:.3f}, test {r['a_new']['a_test']['median']:.3f}")
        few, many = gaps.values()
        self.assertTrue(all(-0.07 < g < 0.01 for g in few), few)
        self.assertTrue(all(abs(m) < abs(g) / 1.5 for m, g in zip(many, few)), (few, many))

    def test_small_components(self):
        rng = np.random.default_rng(2)
        x = world(rng, sum(ADNI), {"content": [1] * 10, "scan": [], "own": [0.03] * 10, "alone": []})
        r = A.agreement(x, ADNI)
        c = r["a_new"]["components"]
        print(f"half the components shared, the rest .1% of the variance: a {r['a_new']['a_all']['median']:.3f}, weighted "
              f"{r['a_new']['weighted']['median']:.3f}; components 1-10 {min(c[:10]):.2f} or more, 11-20 {max(c[10:]):.2f} or less")
        self.assertAlmostEqual(r["a_new"]["a_all"]["median"], 0.5, delta=0.05)
        self.assertGreater(r["a_new"]["weighted"]["median"], 0.98)
        self.assertGreater(min(c[:10]), 0.95)
        self.assertLess(max(c[10:]), 0.1)
        self.assertAlmostEqual(sum(r["share"]), 1, delta=0.01)

    def test_same_code_bent(self):
        rng = np.random.default_rng(3)
        x = world(rng, sum(ADNI), {"content": [1] * 20, "scan": [], "own": [], "alone": []}, bend=0.5)
        r = A.agreement(x, ADNI)
        print(f"the same 20 sources, bent differently per seed: a_new {r['a_new']['a_all']['median']:.3f} (ridge "
              f"{r['a_new']['a_ridge']['median']:.3f}), s {r['s']['a_all']['median']:.3f}")
        self.assertGreater(r["a_new"]["a_all"]["median"], 0.9)


class Same(unittest.TestCase):
    """In raw units it is stage 236's measure, number for number."""

    def test_equals_stage_236(self):
        import recon_check as R
        import rescore236 as R236

        rng = np.random.default_rng(4)
        counts = (300, 130, 80)
        x = world(rng, sum(counts), {"content": [1] * 8, "scan": [1] * 3, "own": [1] * 3, "alone": [0.5] * 6}, units=20)
        got = A.agreement(x, counts, raw=True)
        new = {f"C_s{s}": v[:, counts[0]:] for s, v in x.items()}
        n = counts[1] + counts[2]
        rows = {"all": np.arange(n), "val": np.arange(counts[1]), "test": np.arange(counts[1], n)}
        fits = R236.plan_split(R.with_swaps(new), R.cross_plan(list(new), ("C",)), S.fold_list(n), {k: (v, None) for k, v in rows.items()})
        for name, (pairs, boots) in fits.items():
            for kind, (p, _) in R.cross_sets(pairs, boots, "C").items():
                d = R.described(p)
                for key, want in (("median", d["median"]), ("min", d["min"]), ("max", d["max"])):
                    self.assertAlmostEqual(got[kind][f"a_{name}"][key], want, delta=1e-10)
                if name == "all":
                    self.assertAlmostEqual(got[kind]["a_ridge"]["median"], d["linear"], delta=1e-10)


def tree(root, counts, skip=(), wrong_order=False):
    """A made-up adni/ folder with every file agree305 reads."""
    rng = np.random.default_rng(5)
    ids = dict(zip(P.SPLITS, np.split(np.array([f"p{i:04d}" for i in range(sum(counts))]), np.cumsum(counts)[:2])))

    def save(path, x, order=ids):
        path.parent.mkdir(parents=True, exist_ok=True)
        parts = dict(zip(P.SPLITS, np.split(x.astype(np.float32), np.cumsum(counts)[:2], axis=1)))
        np.savez(path, **{f"code_{s}": parts[s] for s in P.SPLITS}, **{f"ids_{s}": order[s] for s in P.SPLITS})

    n = sum(counts)
    good = {"content": [1] * 8, "scan": [0.5] * 4, "own": [0.3] * 4, "alone": [0.1] * 4}
    poor = {"content": [1] * 4, "scan": [0.5] * 2, "own": [0.7] * 6, "alone": [0.5] * 8}
    for name, scales in ((P.ER, good), (P.FLOOR, poor)):
        blocks = [world(rng, n, scales) for _ in P.PARCELS]
        for s in P.SEEDS:
            if s not in skip:
                save(root / "stage305" / "joined" / f"{name}_s{s}.npz", np.concatenate([b[s] for b in blocks], axis=2))
    wide, narrow, old = world(rng, n, good, 512), world(rng, n, good), world(rng, n, good, 20)
    import score288 as W

    for s in P.SEEDS:
        save(root / P.R_STOP.format(s=s, k=P.R_STOPS[s] // 1000), wide[s])
        save(root / A.C20.format(s=s), old[s])
        curve = [{"step": t, "heldout_loss": abs(t - 14000) / 1e4 + 1} for t in (0, *W.CKPT_STEPS)]
        path = W.curve_path(root, 32, s)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"curve": curve}))
        other = {**ids, "val": ids["val"][::-1]} if wrong_order else ids
        save(W.ckpt_export(root, 32, s, 14000), narrow[s], other)


class Whole(unittest.TestCase):
    """The two commands on a made-up adni/ folder."""

    def run_on(self, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            tree(Path(tmp), (150, 70, 40), **kw)
            out = Path(tmp) / "agree.json"
            A.measure(out, tmp)
            r = json.loads(out.read_text())
            known = {x: {k: r["check"][k][f"a_{x}"]["median"] for k in A.KINDS} for x in A.SETS}
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                refused = A.table(out)
                with mock.patch.object(A, "CHECK", known):
                    read = A.table(out, Path(tmp) / "agree.txt")
            return r, refused, read, text.getvalue(), out.read_text()

    def test_whole(self):
        r, refused, read, text, raw = self.run_on()
        print(text[text.rindex("== Stage 305"):])
        self.assertFalse(refused)  # made-up codes are not stage 131's
        self.assertIn("NOT READ: the check fails", text)
        self.assertTrue(read)
        self.assertIn("above untrained in 16 of 16", text)
        self.assertEqual(set(r["blocks"]), set(P.PARCELS))
        self.assertNotIn("p0", raw)

    def test_two_seeds(self):
        r, _, read, text, _ = self.run_on(skip=(2,))
        self.assertTrue(read)
        self.assertEqual(r["blocks"]["g00"]["seeds"], [42, 1])
        self.assertIn("missing: ER s2, U s2", text)

    def test_refusals(self):
        with self.assertRaisesRegex(SystemExit, "another order"):
            self.run_on(wrong_order=True)
        with self.assertRaisesRegex(SystemExit, "fewer than two"):
            self.run_on(skip=(1, 2))


if __name__ == "__main__":
    unittest.main()
