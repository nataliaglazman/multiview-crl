"""Stage 431: made-up people, volumes and layers with known contents (no real data).   python world431.py ADNI O WORLD      WORLD: leads | same
Writes ADNI/stage425/{people.npz,codes,parts,bias} by stage 425's own programs, and O/layers as export431.py writes them. leads: the inside of c holds more signals than a's, the codes hold the same."""
import os
import sys
from pathlib import Path

import numpy as np

import score425 as S
from export384 import put

A, O, world = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
old = A / "stage425"
n = int(os.environ.get("W431", 1354))  # as many people as in AMIGO; 450 for a quick look
r, q = np.random.default_rng(0), 12
study = np.repeat(np.arange(4), (708, 351, 230, 65) if n == 1354 else (225, 115, 75, 35))
hidden = r.normal(size=(n, q))
names = [x for g in S.GROUPS for x in S.LIST[g]]
y = hidden @ (r.normal(size=(q, len(names))) / np.sqrt(q)) + .3 * r.normal(size=(n, len(names))) + r.normal(size=(4, len(names)))[study]
head = .1 * r.normal(size=n)
use, rows = np.ones(len(names), bool), r.permutation(3000)[:n]
use[3] = False
S.put(old / "people.npz", rows=rows, study=study, y=y + head[:, None], head=head, use=use, more=np.zeros((n, 2)), who_file="made up")
(old / "people.json").write_text("{}")


def numbers(keep, wide, seed, noise):
    z = np.random.default_rng(seed)
    if wide > 512:  # an inner layer: heavy tails, and numbers that are flat in nearly everybody with a few far values; the reader cuts both at 20 spreads
        x = np.stack([hidden[:, :keep] @ z.normal(size=(keep, wide)) + noise * np.sqrt(keep) * z.standard_t(2, size=(n, wide)) + 5 * z.normal(size=(4, wide))[study] for _ in range(2)])
        at = z.choice(np.arange(10, wide), wide // 10, replace=False)
        x[:, :, at] *= .01
        for v in (0, 1):
            for _ in range(2):
                x[v, z.integers(0, n, len(at)), at] += 200 * z.random(len(at))
        return x.astype(np.float32)
    return np.stack([hidden[:, :keep] @ z.normal(size=(keep, wide)) + noise * np.sqrt(keep) * z.normal(size=(n, wide)) + 5 * z.normal(size=(4, wide))[study] for _ in range(2)]).astype(np.float32)


deep = {"c": q, "a": 6, "u": 4} if world == "leads" else {"c": 8, "a": 8, "u": 8}
(O / "layers").mkdir(parents=True)
for j, kind in enumerate("cau"):
    for i, s in enumerate(S.SEEDS):
        seed = 100 * j + 10 * i
        full = {"code": numbers(6, 512, seed, .5), "last": numbers(deep[kind], 13824, seed + 1, 4), "p4": numbers(deep[kind], 8192, seed + 2, 4), "p8": numbers(deep[kind], 16384, seed + 3, 4)}
        full["p8"][:, :, 5] = 1  # a number that never changes
        put(O / f"layers/{kind}{s}.npz", rows=rows, study=study, who_file="made up", **full)
        if kind != "u":
            S.put(old / f"codes/{kind}{s}.npz", code=full["code"], rows=rows, study=study, who_file="made up")
        else:
            S.put(old / f"codes/n{s}.npz", code=numbers(9, 512, seed + 4, .5), rows=rows, study=study, who_file="made up")
for s in S.SEEDS:
    S.put(old / f"codes/r{s}.npz", code=numbers(8, 512, 900 + s, .5), rows=rows, study=study, who_file="made up")
for c in S.CODES:
    S.read(old, c)
    if c[0] in "ca":
        S.bias(old, c)
print("WORLD DONE")
