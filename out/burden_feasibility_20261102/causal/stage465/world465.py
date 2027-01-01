"""Stage 465: made-up people, volumes, layers and codes with known contents (no real data).   python world465.py ADNI O WORLD
Writes ADNI/stage425 (people), ADNI/stage460 (codes; readings and bias of t and u by its own program), ADNI/stage431 (1 mm layers and their readings by its own program) and O/layers as export465.py writes them.
WORLDS: how many of 24 signals t, u, p, q, z hold inside, then in the code."""
import os
import sys
from pathlib import Path

import numpy as np

import netlist as N
import score425 as S
import score431 as M
import score460 as B

A, O, world = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
WORLDS = {"clear": ((22, 16, 20, 14, 12), (18, 7, 12, 10, 4)), "same": ((18, 18, 18, 14, 12), (12, 12, 12, 10, 4)), "other": ((14, 20, 16, 14, 12), (6, 18, 12, 10, 4))}
n, r, q = int(os.environ.get("W465", 450)), np.random.default_rng(0), 24
study = np.repeat(np.arange(4), (708, 351, 230, 65) if n == 1354 else (225, 115, 75, 35))
hidden = r.normal(size=(n, q))
names = [x for g in S.GROUPS for x in S.LIST[g]]
y = hidden @ (r.normal(size=(q, len(names))) / np.sqrt(q)) + .5 * r.normal(size=(n, len(names))) + r.normal(size=(4, len(names)))[study]
head, use, rows = .1 * r.normal(size=n), np.ones(len(names), bool), r.permutation(3000)[:n]
S.put(A / "stage425/people.npz", rows=rows, study=study, y=y + head[:, None], head=head, use=use, more=np.ones((n, 2)) + r.normal(size=(n, 2)) * .01, who_file="made up")
for x in ("stage460", "stage431"):
    (A / x).mkdir(parents=True, exist_ok=True)
    (A / x / "people.npz").unlink(missing_ok=True)
    (A / x / "people.npz").symlink_to((A / "stage425/people.npz").resolve())
    (A / x / "way.json").write_text('{"way": "left out"}')


def numbers(keep, wide, seed):
    z = np.random.default_rng(seed)
    if wide == 512:
        return np.stack([hidden[:, :keep] @ z.normal(size=(keep, wide)) + .7 * np.sqrt(q) * z.normal(size=(n, wide)) + 5 * z.normal(size=(4, wide))[study] for _ in range(2)]).astype(np.float32)
    x = np.stack([hidden[:, :keep] @ z.normal(size=(keep, wide)) + 2 * np.sqrt(q) * z.standard_t(2, size=(n, wide)) + 5 * z.normal(size=(4, wide))[study] for _ in range(2)])  # heavy tails
    at = z.choice(np.arange(10, wide), wide // 10, replace=False)
    x[:, :, at] *= .01  # flat in nearly everybody, with a few far values
    for v in (0, 1):
        for _ in range(2):
            x[v, z.integers(0, n, len(at)), at] += 200 * z.random(len(at))
    x[:, :, 5] = 1  # a number that never changes
    return x.astype(np.float32)


for i, k in enumerate(N.NAME):
    for j, s in enumerate(N.SEEDS):
        seed = 100 * i + 10 * j
        p8, code = numbers(WORLDS[world][0][i], 8192, seed), numbers(WORLDS[world][1][i], 512, seed + 1)
        S.put(O / f"layers/{k}{s}.npz", p8=p8, code=code, rows=rows, study=study, who_file="made up", name=f"{k}{s}")
        if k != "z":  # another order and people without volumes, as in the real files
            more, order = np.r_[np.arange(n), np.zeros(97, int)], np.random.default_rng(9).permutation(n + 97)
            S.put(A / f"stage460/codes/{k}{s}.npz", code=code[:, more][:, order], rows=np.r_[rows, np.setdiff1d(np.arange(3000), rows)[:97]][order], study=study[more][order], who_file="made up")
        if k in "tu":
            B.read(A / "stage460", A, f"{k}{s}")
            if os.environ.get("BIAS", "1") == "1":
                B.bias(A / "stage460", A, f"{k}{s}")
for i, k in enumerate("cau"):
    for s in N.SEEDS:
        S.put(A / f"stage431/layers/{k}{s}.npz", p8=numbers(18 - 3 * i, 16384, 900 + 10 * i + int(s)), rows=rows, study=study, who_file="made up")
        M.read(A / "stage431", A, f"p8_{k}{s}")
(O / "report.json").write_text('{\n  "E5 finite": true\n}\n')
print("WORLD DONE")
