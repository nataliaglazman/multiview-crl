"""Stage 335: is the builder right? A few people of each split, drawn twice into a scratch folder: with nothing hidden they must be stage 326's scans bit
for bit; with six features hidden the true values must stay. Validation people 24 and 28 have small brains: the averaged anatomy alone would have replaced them.

    python test335.py SCRATCH_FOLDER"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build335 as B335  # noqa: E402

FULL, PEOPLE = HERE.parents[1] / "bank_causal_nofield_fixedpos_s326a40", {"train": (0, 3), "val": (24, 29), "test": (0, 6)}
B, out = B335.B, Path(sys.argv[1])
spot = {"gain": B335.S2.RUNGS["a"], "radius": B335.S2.RADIUS, "centre": list(B335.S2.CENTRE)}
base = {**B335.B279.options_for({"sulcal": 0.4}, None, 0.4), "spot": spot}
for name, hidden in (("all", {}), ("hidden", B335.HIDDEN)):
    (out / name).mkdir(parents=True)
    for split, (a, b) in PEOPLE.items():
        B.arrays(str(out / name), split, base["sizes"][split], base["t1_values"], "w+")
        B335.chunk((str(out / name), split, a, b, {**base, "hidden": dict(hidden)}))
load = lambda folder, key, a, b: np.load(folder / f"{key}.npy", mmap_mode="r")[a:b]
for split, (a, b) in PEOPLE.items():
    for key in ("t1_04", "flair", "zc", "vox", "cells"):
        full, shown, hidden = (load(f, f"{split}_{key}", a, b) for f in (FULL, out / "all", out / "hidden"))
        assert np.array_equal(full, shown), f"{split} {key}: nothing hidden, but not stage 326's"
        assert np.array_equal(full, hidden) == (key == "zc"), f"{split} {key}: hidden"
names = {c: n for c, n in enumerate(("brain", "ventricle", "burden", "", "", "thickness", "temporal", "lr", "sulcal")) if n}
assert {n: c for c, n in names.items() if n != "brain"} == {n: c for n, (c, _) in B335.HIDDEN.items()}, "the hidden columns"
vox = np.concatenate([load(out / "hidden", f"{s}_vox", a, b) for s, (a, b) in PEOPLE.items()])
print(f"stage 335's builder: nothing hidden gives stage 326's scans; hidden keeps the people and their true values; burden's voxels now {vox.min():.0f} to {vox.max():.0f}")
