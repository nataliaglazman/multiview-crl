"""Rehearsal: made-up people, codes (stage 491's rehearsal) and small made-up scans in the place of the real ones.
  python trial495.py FOLDER"""
import os
import runpy
import sys
from pathlib import Path

import numpy as np

O, r, SIDE = Path(sys.argv[1]), np.random.default_rng(1495), 48
os.environ["S495_PRIVATE"] = os.environ["S491_PRIVATE"] = os.environ["S489_PRIVATE"] = str(O)
os.environ["S489_TRIAL"] = "1"
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "stage491"), str(here.parent / "stage489")]
runpy.run_path(str(here.parent / "stage491/trial491.py"))
from scipy.ndimage import gaussian_filter  # noqa: E402

with np.load(O / "trial_people.npz") as d:
    y, held = d["y"], d["held"]
extra = 40  # training people without measures
order = np.concatenate([np.flatnonzero(~held), np.full(extra, -1), np.flatnonzero(held)])
at = np.empty(len(held), int)
at[order[order >= 0]] = np.flatnonzero(order >= 0)
np.savez(O / "trial_rows.npz", n=int((~held).sum()) + extra, at=at)
grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, SIDE)] * 3, indexing="ij"))
ball = (grid**2).sum(0) < .7
z = np.where(order[:, None] >= 0, y[np.maximum(order, 0)][:, ::8][:, :30] / y.std(), r.normal(size=(len(order), 30))).astype(np.float32)
bumps = np.stack([gaussian_filter(r.normal(size=(SIDE,) * 3), 2.0) for _ in range(30)])
bumps /= bumps.std((1, 2, 3), keepdims=True)
for v, view in enumerate(("t1", "flair")):
    seen = np.tensordot(z, bumps * (.25 if v == 0 else -.2) * r.uniform(.3, 1, (30, 1, 1, 1)), 1)
    scan = (ball * (1.5 + seen + .5 * r.normal(size=(len(order), SIDE, SIDE, SIDE)))).astype(np.float16)
    np.save(O / f"trial_scan_{view}.npy", scan)
print("MADE-UP SCANS READY", len(order), "people", flush=True)
