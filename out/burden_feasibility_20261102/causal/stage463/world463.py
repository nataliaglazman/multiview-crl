"""Stages 463 and 464: made-up people, volumes and codes with known contents (no real data).   python world463.py ADNI O WORLD
Writes ADNI/stage425 (people; codes of kinds saved there) and ADNI/stage460 (codes, and readings and bias by stage 460's own program), and O/codes as export463.py writes them.
WORLDS, in netlist.py's order of letters: how many of 24 signals each kind holds (a part of one: the last signal weaker)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

import netlist as N
import score425 as S
import score460 as B

A, O, world = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
WORLDS = json.loads((Path(N.__file__).parent / "worlds.json").read_text())
n, r, q = int(os.environ.get("W463", 1354)), np.random.default_rng(0), 24
study = np.repeat(np.arange(4), (708, 351, 230, 65) if n == 1354 else (225, 115, 75, 35))
hidden = r.normal(size=(n, q))
names = [x for g in S.GROUPS for x in S.LIST[g]]
y = hidden @ (r.normal(size=(q, len(names))) / np.sqrt(q)) + .6 * r.normal(size=(n, len(names))) + r.normal(size=(4, len(names)))[study]
head, use, rows = .1 * r.normal(size=n), np.ones(len(names), bool), r.permutation(3000)[:n]
S.put(A / "stage425/people.npz", rows=rows, study=study, y=y + head[:, None], head=head, use=use, more=np.ones((n, 2)) + r.normal(size=(n, 2)) * .01, who_file="made up")
old = A / "stage460"
old.mkdir(parents=True, exist_ok=True)
(old / "people.npz").unlink(missing_ok=True)
(old / "people.npz").symlink_to((A / "stage425/people.npz").resolve())
(old / "way.json").write_text('{"way": "left out"}')


def code(keep, seed):
    z, part = np.random.default_rng(seed), np.clip(keep - np.arange(q), 0, 1)
    x = np.stack([(hidden * part) @ z.normal(size=(q, 512)) + .7 * np.sqrt(q) * z.normal(size=(n, 512)) + 5 * z.normal(size=(4, 512))[study] for _ in range(2)])
    at = z.choice(512, 25, replace=False)
    for v in (0, 1):  # a few far values, 10 to 30 spreads
        x[v, z.integers(0, n, 25), at] += z.choice((-1, 1), 25) * z.uniform(10, 30, 25) * x[v][:, at].std(0)
    return x.astype(np.float32)


for i, (k, keep) in enumerate(zip(N.NAME, WORLDS[world])):
    for j, s in enumerate(N.COPIES[k]):
        x = code(keep, 100 * i + j)
        if k in N.SAVED:
            S.put(A / N.SAVED[k] / f"{k}{s}.npz", code=x, rows=rows, study=study, who_file="made up")
            B.read(old, A, f"{k}{s}")
            if os.environ.get("BIAS", "1") == "1":
                B.bias(old, A, f"{k}{s}")
        else:  # another order, and people without volumes, as in the real files
            more, order = np.r_[np.arange(n), np.zeros(97, int)], np.random.default_rng(9).permutation(n + 97)
            S.put(O / f"codes/{k}{s}.npz", code=x[:, more][:, order], rows=np.r_[rows, np.setdiff1d(np.arange(3000), rows)[:97]][order], study=study[more][order], who_file="made up")
(O / "report.json").write_text('{\n  "E5 finite": true\n}\n')
print("WORLD DONE")
