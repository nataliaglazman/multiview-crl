"""Tests for gates326.compare and mask326 (from the repository root: python test_scans326.py FOLDER, an empty scratch folder).
Known answer: stage 302's scans against the main bank's differ only inside the spot's cube, at stage 302's own places. Planted:
one voxel changed outside the cube, one person's spot missing. The region cutter runs on a small bank of ten people."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gates326 as G  # noqa: E402
import mask326 as K  # noqa: E402

scratch = Path(sys.argv[1])
known = json.loads((HERE.parent / "stage302" / "gates" / "a" / "gates.json").read_text())
bank = G.D / "bank_causal_nofield_fixedpos_s302a"
G.SIZES = {"val": 400}
got = G.compare(bank, G.MAIN, G.places())
assert got["voxels_changed_outside_the_cube"] == 0 and got["person_views_unchanged"] == 0 and got["largest_centre_offset"] <= known["largest_centre_offset"] + 1e-4, got
print("stage 302's scans, 400 people: only the cube changed;", got)
# planted faults, on ten people
G.SIZES = {"val": 10}
a, b = scratch / "bad", scratch / "good"
for folder, source in ((a, bank), (b, G.MAIN)):
    folder.mkdir()
    for v in G.VIEWS:
        np.save(folder / f"val_{v}.npy", np.load(source / f"val_{v}.npy", mmap_mode="r")[:10])
x, main = np.load(a / "val_t1_04.npy"), np.load(b / "val_t1_04.npy")
x[3, 5, 5, 5] += 0.5
x[7] = main[7]
np.save(a / "val_t1_04.npy", x)
got = G.compare(a, b, G.places())
assert got["voxels_changed_outside_the_cube"] == 1 and got["person_views_unchanged"] == 1, got
print("planted: one voxel outside and one missing spot are both found")
# the region cutter
source = scratch / "bank_causal_nofield_fixedpos_s326a40"
source.mkdir()
for s, n in (("train", 10), ("val", 4), ("test", 6)):
    for v in G.VIEWS:
        np.save(source / f"{s}_{v}.npy", np.load(bank / f"{s}_{v}.npy", mmap_mode="r")[:n])
    for k in ("vox", "zc", "cells"):
        np.save(source / f"{s}_{k}.npy", np.load(bank / f"{s}_{k}.npy", mmap_mode="r")[:n])
np.save(source / "causal_adj.npy", np.load(bank / "causal_adj.npy"))
(source / "bank326.json").write_text("{}\n")
K.write(source, ["g09", "g01"])
assert K.check(source, "g09") == [] and K.check(source, "g01") == []
labels = np.load(K.M.PARCELS)["geometric"]
full, cut = np.load(source / "test_flair.npy"), np.load(K.folder(source, "g09") / "test_flair.npy")
assert np.array_equal(cut[:, labels == 9], full[:, labels == 9]) and not cut[:, labels != 9].any() and cut.any()
(K.folder(source, "g09") / "test_zc.npy").unlink()
assert K.check(source, "g09")
one = np.load(K.folder(source, "g01") / "test_flair.npy")
assert np.array_equal(one[:, labels == 1], full[:, labels == 1]) and not one[:, labels != 1].any() and one.any()
print("region cutter: equal inside, zero outside; a missing link is found")
