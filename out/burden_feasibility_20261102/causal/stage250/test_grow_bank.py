"""Tests for stage 250's grow_bank.py with a stand-in renderer (8^3 images, no rendering, a few seconds).

PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. python -m unittest discover \
    -s out/burden_feasibility_20261102/causal/stage250 -p 'test_*.py'
"""

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bank as B  # noqa: E402
import grow_bank as G  # noqa: E402
import residual_bank as RB  # noqa: E402

RES = 8
GRID = np.indices((RES,) * 3) - (RES - 1) / 2
BRAIN = np.linalg.norm(GRID, axis=0) < 3.9
PATTERNS = np.random.default_rng(0).normal(size=(16, int(BRAIN.sum())))
CALLS = "calls.txt"


def subject(split, i, offset=0.0):
    """A subject that depends on its split and number only: 16 shared patterns plus noise, like anatomy plus detail."""
    rng = np.random.default_rng([B.SPLITS.index(split), i])
    shared, zc, load = rng.normal(size=16) * 3, rng.normal(size=9), rng.gamma(4.0)
    images = []
    for _ in range(2):
        volume = np.zeros((RES,) * 3)
        volume[BRAIN] = 5 + shared @ PATTERNS / 4 + 0.5 * rng.normal(size=int(BRAIN.sum())) + offset
        images.append(volume)
    return images, zc, load


def fake_chunk(job, offset=0.0):
    root, split, start, stop, options = job
    assert options["position"] == "fixed" and options["causal"] and options["field"] == "off"
    out = B.arrays(root, split, options["sizes"][split], options["t1_values"])
    for i in range(start, stop):
        (t1, flair), zc, load = subject(split, i, offset)
        out["t1_04"][i], out["flair"][i], out["zc"][i], out["vox"][i] = t1, flair, zc, load
    for array in out.values():
        array.flush()
    with open(Path(root).parent / CALLS, "a") as f:
        f.write(f"{Path(root).name} {split} {start} {stop}\n")
    return split, start, stop


def other_generator(job):
    return fake_chunk(job, offset=np.linspace(0, 2, int(BRAIN.sum())))


def make(root, train, frozen_from=None, val=10, test=20):
    root.mkdir()
    options = G.options(train, val, test)
    np.save(root / "causal_adj.npy", np.zeros((9, 9), dtype=bool))
    for split, n in options["sizes"].items():
        B.arrays(str(root), split, n, [0.4], "w+")
        fake_chunk((str(root), split, 0, n, options))
    extra = [] if frozen_from is None else ["--frozen-from", str(frozen_from)]
    RB.main([str(root), "t1_04", "flair", *extra])


def digest(root):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(root).iterdir()) if p.is_file()}


class Grow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for patch in (
            mock.patch.object(B, "RES", RES),
            mock.patch.object(B, "chunk", fake_chunk),
            mock.patch.object(RB, "WORKERS", 2),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)
        self.log = io.StringIO()
        with contextlib.redirect_stdout(self.log):
            make(self.root / "main", 400)

    def build(self, out="more", train=460, chunk=20):
        with contextlib.redirect_stdout(self.log):
            return G.build(self.root / "main", self.root / out, train, 2, chunk)

    def test_equals_a_bank_rendered_in_one_go_and_leaves_the_reference_alone(self):
        before = digest(self.root / "main")
        self.assertTrue(self.build())
        self.assertEqual(digest(self.root / "main"), before)
        with contextlib.redirect_stdout(self.log):
            make(self.root / "direct", 460, frozen_from=self.root / "main")
        for name in ("t1_04", "flair", "zc", "vox", "t1_04_res", "flair_res"):
            grown, direct = (np.load(self.root / d / f"train_{name}.npy") for d in ("more", "direct"))
            self.assertEqual(grown.shape[0], 460)
            np.testing.assert_allclose(grown, direct, atol=2e-3, err_msg=name)
        for name in ("t1_04", "flair", "zc", "vox", "t1_04_res", "flair_res"):  # the first 400: the stored files' own
            np.testing.assert_array_equal(
                np.load(self.root / "more" / f"train_{name}.npy")[:400], np.load(self.root / "main" / f"train_{name}.npy")
            )
        held = [p for p in (self.root / "more").iterdir() if p.name.startswith(("val_", "test_", "basis_"))]
        self.assertEqual(len(held), 2 * 7 + 2)
        for p in held:
            self.assertTrue(p.is_symlink())
            self.assertEqual(p.resolve(), (self.root / "main" / p.name).resolve())
        ready = json.loads((self.root / "more" / "READY.json").read_text())
        self.assertEqual((ready["train"], ready["copied"]), (460, 400))
        self.assertFalse((self.root / "more" / "again").exists())

    def test_a_restart_renders_only_what_is_missing(self):
        self.assertTrue(self.build())
        whole = np.load(self.root / "more" / "train_flair.npy").copy()
        residual = np.load(self.root / "more" / "train_flair_res.npy").copy()
        (self.root / "more" / "READY.json").unlink()
        (self.root / "more" / "parts" / "420_440").unlink()
        for name in ("train_flair.npy", "train_flair_res.npy"):
            np.load(self.root / "more" / name, mmap_mode="r+")[420:440] = 0
        (self.root / CALLS).unlink()
        self.assertTrue(self.build())
        self.assertEqual((self.root / CALLS).read_text(), "more train 420 440\n")
        np.testing.assert_array_equal(np.load(self.root / "more" / "train_flair.npy"), whole)
        np.testing.assert_array_equal(np.load(self.root / "more" / "train_flair_res.npy"), residual)

    def test_another_generator_stops_at_the_first_gate(self):
        with mock.patch.object(B, "chunk", other_generator):
            self.assertFalse(self.build())
        self.assertFalse((self.root / "more" / "READY.json").exists())
        self.assertFalse((self.root / "more" / "train_flair.npy").exists())
        self.assertFalse(json.loads((self.root / "more" / "FAILED.json").read_text())["G1"]["passes"])
        self.assertIn("gate G1", self.log.getvalue())

    def test_refuses_a_folder_it_did_not_make(self):
        (self.root / "more").mkdir()
        with self.assertRaises(SystemExit):
            self.build()
        with self.assertRaises(SystemExit):
            self.build(out="main")
        with self.assertRaises(SystemExit):
            self.build(out="fewer", train=400)


class Gates(unittest.TestCase):
    def test_new_subjects(self):
        factors = np.random.default_rng(0).normal(size=(50, 7))
        self.assertTrue(G.gate_new(factors)["passes"])
        self.assertFalse(G.gate_new(np.vstack([factors, factors[3]]))["passes"])

    def test_population(self):
        rng = np.random.default_rng(0)
        old, new = rng.normal(size=(2000, 2)), rng.normal(size=(18000, 2))
        result = G.gate_population(old, new, ["a", "b"])
        self.assertTrue(result["passes"])
        self.assertEqual(result["columns"]["a"]["sd_bound"], G.SD_TOL)  # the rules' 10% at the real sizes
        self.assertFalse(G.gate_population(old, new + [0.2, 0], ["a", "b"])["passes"])
        self.assertFalse(G.gate_population(old, new * [1, 1.15], ["a", "b"])["passes"])

    def test_the_stored_subjects_are_the_rules(self):
        chosen = G.stored_subjects({"train": 2000, "val": 400, "test": 1000})
        named = [f"{split} {i + 1}" for split, i in chosen]
        self.assertEqual(
            named, ["train 1", "train 2", "train 65", "train 1000", "train 2000", "val 1", "val 400", "test 1", "test 1000"]
        )


if __name__ == "__main__":
    unittest.main()
