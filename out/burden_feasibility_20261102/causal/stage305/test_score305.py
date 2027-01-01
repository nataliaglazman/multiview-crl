"""Stage 305's scorer on made-up codes (no real person). Classes run apart: python test_score305.py [Units|More|Same]."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE.parent / s) for s in ("stage260", "stage222", "stage251", "stage281", "stage187", "stage288")]
sys.path += [str(HERE.parents[1]), str(HERE.parents[2] / "regional_pilot_20261028" / "shim"), str(HERE.parents[3])]
import score305 as P  # noqa: E402

N = {"train": 300, "val": 60, "test": 40}
IDS = {s: np.array([f"made_up_{s}_{i:03d}" for i in range(n)]) for s, n in N.items()}
LOCAL, SHARED, MEASURES = 16, 6, 32


def split(x):
    a, b = N["train"], N["train"] + N["val"]
    return {"train": x[:, :a], "val": x[:, a:b], "test": x[:, b:]}


def write(path, x, step, run, ids=IDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f"code_{s}": v.astype(np.float32) for s, v in split(x).items()}, **{f"ids_{s}": ids[s] for s in P.SPLITS},
             meta=json.dumps({"step": step, "run": run}))


def box_exports(folder, codes):
    """Stage 256's exports for {seed: (2, people, 5 boxes x 32 units)}, written by stage 256's own writer in a process of its
    own (job_s256x.sh's path), so that its layout is not assumed here. (The first scoring job stopped because score305.py and
    this file shared a wrong guess of the array names.)"""
    folder.mkdir(parents=True)
    np.savez(folder / "in.npz", ids=np.concatenate([IDS[s] for s in P.SPLITS]), sizes=[N[s] for s in P.SPLITS],
             **{str(s): x.reshape(2, -1, 5, 32).transpose(0, 2, 1, 3) for s, x in codes.items()})
    path = [HERE.parent / f"stage{s}" for s in (256, 252, 235, 225, 223, 221, 218, 214, 213, 212, 190, 179, 156, 90)]
    path += [HERE.parents[1], HERE.parents[2] / "regional_pilot_20261028" / "shim", HERE.parents[3]]
    code = """
import sys
from pathlib import Path
import numpy as np, export256 as X
folder = Path(sys.argv[1]); d = np.load(folder / "in.npz")
for s in (k for k in d.files if k.isdigit()):
    X.write(folder, s, d[s], dict.fromkeys(("w", "mean", "sd"), 0), d["ids"], d["sizes"], {})
    (folder / (X.PENDING + X.NPZ.format(s))).rename(folder / X.NPZ.format(s))
"""
    subprocess.run([sys.executable, "-c", code, str(folder)], env={**os.environ, "PYTHONPATH": ":".join(map(str, path))}, check=True)


def world(root, regional_holds_local, skip=()):
    """People with 6 shared factors and 16 local ones. Every measure mixes the shared factors with one local factor. R_stop
    holds the shared factors, and the local ones only if regional_holds_local is False; parcel p's code holds the shared
    factors and local factor p."""
    rng = np.random.default_rng(3)
    n = sum(N.values())
    shared, local = rng.standard_normal((n, SHARED)), rng.standard_normal((n, LOCAL))

    def code(signal, units, noise=0.6):
        views = []
        for _ in range(2):
            w = rng.standard_normal((signal.shape[1], units)) / np.sqrt(signal.shape[1])
            views.append(np.tanh(signal @ w) + noise * rng.standard_normal((n, units)))
        return np.stack(views)

    whole = shared if regional_holds_local else np.hstack([shared, 1.5 * local])
    adni = Path(root) / "adni"
    boxes = {}
    for s in P.SEEDS:
        k = P.R_STOPS[s]
        write(adni / P.R_STOP.format(s=s, k=k // 1000), code(whole, 512), k, "r_stop")
        write(adni / P.AE512.format(s=s), code(shared[:, :3], 512), 0, "ae")
        box = split(code(np.hstack([shared, local]), 160))
        boxes[s] = np.concatenate([box[x] for x in P.SPLITS], axis=1)
        for i, p in enumerate(P.PARCELS):
            if (p, s) in skip:
                continue
            stop = 2000 * (1 + (i + s) % 10)
            curve = [{"step": t, "heldout_loss": 0.1 + abs(t - stop) / 1e5, "effective_rank": 9} for t in P.STEPS]
            folder = adni / "stage305"
            (folder / "curves").mkdir(parents=True, exist_ok=True)
            (folder / "curves" / f"{p}_s{s}.json").write_text(json.dumps(
                {"parcel": p, "seed": s, "stop": stop, "curve": curve, "training_loss": {"first": 6.0, "last": 0.01 if p != "g03" else 4.0}}))
            trained = code(np.hstack([shared, 1.5 * local[:, [i]]]), P.UNITS)
            for step, x in ((stop, trained), (P.LAST, trained), (0, code(shared[:, :1], P.UNITS, 2.0))):
                run = f"{P.RUN.format(p=p, s=s)}_step{step:05d}"
                write(folder / "exports" / f"{run}.npz", x, step, run)
    box_exports((adni / P.BOX).parent, boxes)
    table = shared @ rng.standard_normal((SHARED, MEASURES)) * 0.5 + np.repeat(local, 2, axis=1) + 0.4 * rng.standard_normal((n, MEASURES))
    names = ["ST29SV", "ST88SV", "ST61SV", "ST37SV"] + [f"ST{900 + j}SV" for j in range(MEASURES - 4)]
    rows_tr, rows_he = np.arange(0, N["train"], 1)[:240], np.arange(80)
    image = split(np.stack([np.hstack([shared, local])] * 2) + 0.3 * rng.standard_normal((2, n, SHARED + LOCAL)))
    scores = {**image, **{f"ids_{s}": IDS[s] for s in P.SPLITS}}
    return adni, scores, (names, rows_tr, rows_he, table[rows_tr], table[N["train"] + rows_he], {}, [])


def run(root, regional_holds_local, skip=()):
    import adni_anchors as A

    adni, scores, table = world(root, regional_holds_local, skip)
    everyone = np.concatenate(list(IDS.values()))
    args = SimpleNamespace(adni=str(adni), bank="made up", anchors=None, freesurfer=None, manifest=None)
    with mock.patch.object(P, "BOX_K", 64), mock.patch.object(A, "image_scores", lambda bank: scores), \
            mock.patch.object(A, "load_anchors", lambda *a, **k: ({s: 0 for s in everyone}, set(everyone), None)), \
            mock.patch("shared_measures.raw_measures", lambda *a: ({}, [], {})), mock.patch("own_parts.table", lambda *a: table):
        P.join(adni)
        P.score(Path(root) / "score.json", args)
    return Path(root) / "score.json", adni


def with_gates(path):
    """This world's own reference numbers in place of ADNI's, so that the rule can be read."""
    sc = json.loads(Path(path).read_text())
    found = {r: {x: {t: sc["anatomy"]["tables"][t][r]["all"]["M"][x]["point"] for t in P.TABLES} for x in (P.RS, P.AE)} for r in ("old", "wide")}
    return mock.patch.multiple(P, GATE_OLD=found["old"], GATE_WIDE=found["wide"])


class Units(unittest.TestCase):
    def test_words_and_readings(self):
        d = lambda p, lo, hi: {"point": p, "lo": lo, "hi": hi}
        for want, x in (("gains", d(.03, .001, .06)), ("costs", d(-.03, -.06, -.001)), ("level", d(.01, -.029, .029)), ("level", d(-.004, -.01, .002)),
                        ("unresolved", d(.029, .02, .04)), ("unresolved", d(.05, -.001, .1)), ("unresolved", d(.005, -.031, .02)), ("unresolved", d(-.02, -.03, -.01))):
            self.assertEqual(P.word(x), want, x)
        for want, w in (("the regional code reads more", ("gains", "level")), ("the regional code reads more", ("gains", "unresolved")), ("mixed", ("gains", "costs")),
                        ("the regional code reads less", ("costs", "unresolved")), ("the regional code reads as much", ("level", "level")),
                        ("no clear difference", ("level", "unresolved")), ("no clear difference", ("unresolved", "unresolved"))):
            self.assertEqual(P.reading(w), want)

    def test_reader(self):
        import core281 as C
        import score260

        rng = np.random.default_rng(0)
        x = rng.standard_normal((900, 160))
        y = np.column_stack([(x[:, 70:76] ** 2).sum(1), rng.standard_normal(900), x[:, 5] + x[:, 90]])
        tr, te = np.arange(600), np.arange(600, 900)
        score260.CURRENT["label"] = "t"
        r2 = lambda p: 1 - ((y[te] - p) ** 2).mean(0) / y[te].var(0)
        wide, blocks = r2(C.predict_k("wide")(x[tr], x[te], y[tr])["kernel"]), r2(P.predict_blocks()(x[tr], x[te], y[tr])["kernel"])
        print("curved signal in one block, noise, a line: wide", wide.round(3), "with block kernels", blocks.round(3))
        self.assertGreater(blocks[0], wide[0] + 0.02)
        self.assertLess(blocks[1], 0.02)
        self.assertGreater(blocks[2], 0.97)
        few = C.predict_k("wide")(x[tr, :32], x[te, :32], y[tr])
        same = P.predict_blocks()(x[tr, :32], x[te, :32], y[tr])
        for k in ("linear", "kernel"):
            self.assertLess(np.abs(few[k] - same[k]).max(), 1e-9)  # one block: stage 281's reader
        with self.assertRaises(ValueError):
            P.predict_blocks()(x[tr, :40], x[te, :40], y[tr])

    def test_join_keeps_the_order_and_refuses_other_people(self):
        ids = {s: IDS[s] for s in P.SPLITS}
        a = split(np.full((2, 400, 2), 1.0))
        b = split(np.stack([np.tile(np.arange(400)[:, None], (1, 3))] * 2).astype(float))
        out = P.side_by_side([("a", a, ids), ("b", b, ids)], ids)
        self.assertEqual(out["val"].shape, (2, 60, 5))
        self.assertEqual(out["val"][1, 0].tolist(), [1, 1, 300, 300, 300])
        with self.assertRaises(SystemExit):
            P.side_by_side([("a", a, {**ids, "val": ids["val"][::-1]})], ids)


class World(unittest.TestCase):
    holds_local, skip = True, ()

    @classmethod
    def setUpClass(cls):
        if cls is World:
            raise unittest.SkipTest("the worlds are its subclasses")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path, cls.adni = run(cls.tmp.name, cls.holds_local, cls.skip)
        cls.sc = json.loads(cls.path.read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_other_numbers_fail_gate_r(self):
        self.assertIsNone(P.rules(self.path))

    def test_no_person_in_the_report(self):
        self.assertNotIn("made_up", self.path.read_text())


class More(World):
    def test_reads_more(self):
        with with_gates(self.path):
            self.assertEqual(P.rules(self.path), "the regional code reads more")
        m = self.sc["anatomy"]["tables"]["own"]["blocks"]["all"]["M"]
        self.assertEqual(set(m), set(P.SIDES))
        self.assertGreater(m[P.ER]["point"], m[P.FLOOR]["point"] + 0.1)
        self.assertEqual(self.sc["anatomy"]["tables"]["whole"]["blocks"]["medial temporal"]["measures"], 2)
        self.assertEqual(set(self.sc["memorisation"]), {P.RS, P.ER})
        self.assertEqual(len(self.sc["memorisation"][P.ER]), 3)

    def test_joined_codes(self):
        d = np.load(self.adni / "stage305/joined/R512_s1.npz")
        self.assertEqual(d["code_train"].shape, (2, 300, 512))
        stop = self.sc["join"]["stops"]["1"]["g07"]
        part = np.load(self.adni / "stage305/exports" / f"{P.RUN.format(p='g07', s=1)}_step{stop:05d}.npz")
        self.assertTrue(np.array_equal(d["code_test"][:, :, 7 * 32:8 * 32], part["code_test"]))


class Same(World):
    holds_local, skip = False, (("g05", 2),)

    def test_does_not_read_more_and_says_two_seeds(self):
        with with_gates(self.path):
            verdict = P.rules(self.path)
        self.assertIn("(two seeds)", verdict)
        self.assertNotIn("reads more", verdict)
        self.assertNotIn("R512_s2", self.sc["loaded"])

    def test_a_wrong_step_is_refused(self):
        f = self.adni / "stage305/exports" / f"{P.RUN.format(p='g00', s=42)}_step20000.npz"
        d = dict(np.load(f))
        d["meta"] = json.dumps({**json.loads(str(d["meta"])), "step": 18000})
        np.savez(f, **d)
        with mock.patch.object(P, "BOX_K", 64), self.assertRaises(SystemExit):
            P.join(self.adni)


if __name__ == "__main__":
    unittest.main()
