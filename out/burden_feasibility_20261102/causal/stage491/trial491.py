"""Rehearsal: made-up people and codes in the place of the real ones, the real last layers of the three networks (they hold nothing of any person).
  python trial491.py FOLDER"""
import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np

O, r = Path(sys.argv[1]), np.random.default_rng(1491)
os.environ["S489_PRIVATE"] = os.environ["S491_PRIVATE"] = str(O)
os.environ["S489_TRIAL"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stage489"))
runpy.run_path(str(Path(__file__).resolve().parent.parent / "stage489/trial489.py"))  # stage 489's people, usual network and LD
import new491 as N  # noqa: E402
import look471  # noqa: E402,F401
import torch  # noqa: E402

with np.load(O / "trial_people.npz") as d:
    held = d["held"]
for s in N.SEEDS:
    with np.load(O / f"local/detail_{s}.npz") as d, np.load(O / f"local/one_{s}.npz") as e:
        a, b = d["clean"], e["clean"]
    near = (.5 * a + .5 * a.mean(0) + .1 * r.normal(size=a.shape)).astype(np.float32)  # better aligned than LD
    np.savez(O / f"local/aligned_{s}.npz", clean=near)
    np.savez(O / f"local/plain_{s}.npz", clean=(b + .5 * r.normal(size=b.shape)).astype(np.float32))
    small = torch.load(N.NEW[s][0], map_location="cpu", weights_only=True)["small"]
    np.savez(O / f"local/answers_{s}.npz", clean=np.stack([N.answers(y, np.flatnonzero(~held), small) for y in near]))
np.savez(O / "local/agnostic_42.npz", clean=(a + .3 * r.normal(size=a.shape)).astype(np.float32))
print("MADE-UP CODES READY", json.dumps({f.stem: f.stat().st_size // 2**20 for f in sorted((O / "local").glob("a*.npz"))}))
