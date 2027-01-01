"""Stage 479: made-up people, volumes, codes and changed codes with known contents (no real data), after stage 463's world463.py.   python world479.py ADNI O holds|small|loses
holds: LD holds more than the usual network, NP takes the change out and costs nothing, the contrastive network is ahead of the autoencoder. small: LD holds no more than the usual one. loses: NP costs signals and leaves the change in."""
import json
import os
import sys
from pathlib import Path

import numpy as np

import netlist as N
import score425 as S
import score460 as B

A, O, world = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
n, r, q = int(os.environ.get("W479", 450)), np.random.default_rng(0), 24
study = np.repeat(np.arange(4), (708, 351, 230, 65) if n == 1354 else (225, 115, 75, 35))
hidden = r.normal(size=(n, q))
names = [x for g in S.GROUPS for x in S.LIST[g]]
y = hidden @ (r.normal(size=(q, len(names))) / np.sqrt(q)) + .6 * r.normal(size=(n, len(names))) + r.normal(size=(4, len(names)))[study]
head, use, rows = .1 * r.normal(size=n), np.ones(len(names), bool), r.permutation(3000)[:n]
S.put(A / "stage425/people.npz", rows=rows, study=study, y=y + head[:, None], head=head, use=use, more=np.ones((n, 2)) + r.normal(size=(n, 2)) * .01, who_file="made up")
old = A / "stage460"
(old / "parts").mkdir(parents=True, exist_ok=True)
(old / "people.npz").unlink(missing_ok=True)
(old / "people.npz").symlink_to((A / "stage425/people.npz").resolve())
(old / "way.json").write_text('{"way": "left out"}')
HOLDS = {"holds": dict(n=20, l=20, p=12, w=12, c=16, a=16, o=20, r=20, s=18, v=18), "small": dict(n=12, l=12, p=12, w=12, c=12, a=12, o=20, r=20, s=18, v=18), "loses": dict(n=15, l=20, p=12, w=9, c=12, a=16, o=20, r=16, s=18, v=14)}[world]
truth = {"curve": np.random.default_rng(1).uniform(-.3, .3, (2, n)), "moved": np.random.default_rng(2).uniform(-1, 1, (2, n, 6)) * np.r_[3, 3, 3, 1.5, 1.5, 1.5]}
S.put(O / "changed/truth.npz", **truth)
for i, k in enumerate(N.NAME):
    out = k in N.AFTER and world != "loses"   # the change taken out
    for j, s in enumerate(N.COPIES[k]):
        z, part = np.random.default_rng(100 * i + j), np.arange(q) < HOLDS[k]
        x = np.stack([(hidden * part) @ z.normal(size=(q, 512)) + .7 * np.sqrt(q) * z.normal(size=(n, 512)) + 5 * z.normal(size=(4, 512))[study] for _ in range(2)])
        size = .02 if out else 1
        curve = x + size * np.stack([truth["curve"][v][:, None] / .17 @ z.normal(size=(1, 512)) for v in (0, 1)])
        moved = x + size * np.stack([truth["moved"][v] / truth["moved"][v].std(0) @ z.normal(size=(6, 512)) for v in (0, 1)])
        x, curve, moved = (v.astype(np.float32) for v in (x, curve, moved))
        S.put(O / f"changed/{k}{s}.npz", clean=x, curve=curve, moved=moved, rows=rows, study=study, who_file="made up")
        if k in N.SAVED:
            more = np.random.default_rng(9).permutation(n)
            S.put(A / N.SAVED[k] / f"{k}{s}.npz", code=x[:, more], rows=rows[more], study=study[more], who_file="made up")
        else:
            S.put(O / f"codes/{k}{s}.npz", code=x, rows=rows, study=study, who_file="made up")
from joblib import Parallel, delayed

known = [f"{k}{s}" for k in N.SAVED for s in N.THREE]
Parallel(n_jobs=int(os.environ.get("JOBS", 3)))([delayed(B.read)(old, A, x) for x in known] + [delayed(B.bias)(old, A, x) for x in known if x[0] == "o"])
(O / "report.json").write_text('{\n  "E6 finite": true\n}\n')
(O / "DONE_export").touch()
print("WORLD DONE", world)
