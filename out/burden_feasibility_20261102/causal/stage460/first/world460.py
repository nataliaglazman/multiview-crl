"""Stage 460: made-up people, volumes and codes with known contents (no real data).   python world460.py ADNI O WORLD
Writes ADNI/stage425/{people.npz,codes,parts,bias} by stage 425's own programs, and O/codes as export460.py writes them. WORLD: leads (contrastive holds more signals in all three pairs) | same (as many) |
other (question 1 the autoencoder holds more, 2 a little less, 3 as many). Every code carries its study strongly, has a few far values (10 to 30 spreads), and its own noise."""
import os
import sys
from pathlib import Path

import numpy as np

import nets460 as N
import score425 as S

A, O, world = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
old = A / "stage425"
n = int(os.environ.get("W460", 1354))
r, q = np.random.default_rng(0), 24
study = np.repeat(np.arange(4), (708, 351, 230, 65) if n == 1354 else (225, 115, 75, 35))
hidden = r.normal(size=(n, q))
names = [x for g in S.GROUPS for x in S.LIST[g]]
y = hidden @ (r.normal(size=(q, len(names))) / np.sqrt(q)) + .6 * r.normal(size=(n, len(names))) + r.normal(size=(4, len(names)))[study]
head, use, rows = .1 * r.normal(size=n), np.ones(len(names), bool), r.permutation(3000)[:n]
S.put(old / "people.npz", rows=rows, study=study, y=y + head[:, None], head=head, use=use, more=np.ones((n, 2)) + r.normal(size=(n, 2)) * .01, who_file="made up")
(old / "people.json").write_text("{}")


def code(keep, seed):
    z = np.random.default_rng(seed)
    x = np.stack([hidden[:, :keep] @ z.normal(size=(keep, 512)) + .7 * np.sqrt(q) * z.normal(size=(n, 512)) + 5 * z.normal(size=(4, 512))[study] for _ in range(2)])
    at = z.choice(512, 25, replace=False)
    for v in (0, 1):
        x[v, z.integers(0, n, 25), at] += z.choice((-1, 1), 25) * z.uniform(10, 30, 25) * x[v][:, at].std(0)
    return x.astype(np.float32)


HOLD = {"leads": dict(n=22, b=18, o=20, e=16, t=20, u=16), "same": dict(n=20, b=20, o=20, e=20, t=20, u=20), "other": dict(n=16, b=20, o=18, e=17.5, t=20, u=20)}[world] | dict(c=16, a=14, s=20, p=16, q=14)
for i, k in enumerate(N.ORDER):
    for j, s in enumerate(N.SEEDS):
        x = code(int(np.ceil(HOLD[k])) if HOLD[k] != 17.5 else 17, 100 * i + j)
        if k in N.OLD:
            S.put(old / f"codes/{k}{s}.npz", code=x, rows=rows, study=study, who_file="made up")
        else:  # another order, and people without volumes, as in the real files
            more = np.r_[np.arange(n), np.zeros(97, int)]
            order = np.random.default_rng(9).permutation(n + 97)
            spare = np.setdiff1d(np.arange(3000), rows)[:97]
            S.put(O / f"codes/{k}{s}.npz", code=x[:, more][:, order], rows=np.r_[rows, spare][order], study=study[more][order], who_file="made up")
for k in N.OLD:
    for s in N.SEEDS:
        S.read(old, f"{k}{s}")
for s in N.SEEDS:
    S.bias(old, f"n{s}")
(O / "report.json").write_text('{\n  "E5 finite": true\n}\n')
print("WORLD DONE")
