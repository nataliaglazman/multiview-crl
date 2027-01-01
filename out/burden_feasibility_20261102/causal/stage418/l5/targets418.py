"""Stage 418, attempt L (rules: RULES_L.md): what the network's extra aim is made with. Processor only.
  python targets418.py local|plain --adni A --out FILE.npz       local: the 128 loudest patterns of RULES_LOCAL.md's seven maps, per scan type; plain: of the scans as they are
The file holds, per scan type, the fixed averages, spreads and matrix learned on the training people (no person's values), and everybody's numbers from the unmoved scans (one row a person: it stays on the cluster)."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

import fly418
import layers409 as L
import local418 as D
import look418 as K

MOST = int(os.environ.get("S418_PATTERNS", 128))   # a scan type; only a test on few made-up people sets it
q = argparse.ArgumentParser()
q.add_argument("kind", choices=("local", "plain"))
q.add_argument("--adni", type=Path, required=True)
q.add_argument("--out", type=Path, required=True)
a = q.parse_args()
K.free()
K.N_FIT = L.N
ids = {s: np.load(a.adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in L.SPLITS}
if len(ids["train"]) != L.N:
    L.stop("another number of training people")
scans = [np.concatenate([np.load(a.adni / f"bank_n4_96/{s}_{v}.npy", mmap_mode="r") for s in L.SPLITS]) for v in L.VIEWS]
shape, out, far, fixed, scaled = scans[0].shape[1:], [], [], {}, D.T.scaled


def noted(x):
    """levels418.scaled, whose averages and spreads are kept."""
    mean, sd = x[:L.N].mean(0, dtype=np.float64), x[:L.N].std(0, dtype=np.float64)
    seen.append((mean, np.maximum(sd, np.percentile(sd, K.LOW))))
    return scaled(x)


for v, (at, x) in enumerate(K.flat(scans)):
    seen, D.T.scaled = [], noted
    y = D.seven(at, x, shape, own=False) if a.kind == "local" else x
    D.T.scaled = scaled
    got = K.patterns(y)
    z = got["numbers"].double().numpy()[:, :MOST]
    mean, sd = z[:L.N].mean(0), z[:L.N].std(0)
    out.append((z - mean) / sd)
    here = dict(kind=a.kind, shape=np.array(shape), matrix=got["patterns"][:MOST].T.numpy(), middle=y[:L.N].mean(0, dtype=np.float64).astype(np.float32), mean=mean, sd=sd)
    if a.kind == "local":
        here |= dict(brain=at[K.spreads(x)[0]], average=np.concatenate([m for m, _ in seen]), spread=np.concatenate([s for _, s in seen]))
    else:
        here |= dict(at=at)
    # RULES_L.md's check: the version that runs on the card gives these numbers, on 20 training scans that are not moved
    few = np.linspace(0, L.N - 1, 20).astype(int)
    mine = fly418.Fly(here)(torch.from_numpy(np.asarray(scans[v][few], np.float32))[:, None]).numpy()
    r = [float(np.corrcoef(mine[:, k], out[-1][few, k])[0, 1]) for k in range(MOST)]
    far.append({"lowest r": min(r), "largest gap": float(np.abs(mine - out[-1][few]).max())})
    fixed |= {f"{k}_{v}": x for k, x in here.items()}
out = np.hstack(out)
if out.shape != (sum(map(len, ids.values())), 2 * MOST) or not np.isfinite(out).all():
    L.stop("targets of another size, or not finite")
note = {"kind": a.kind, "numbers": out.shape[1], "spread in the others": float(out[L.N:].std()), "largest": float(np.abs(out).max()), "the card's version, T1 and FLAIR": far}
print(json.dumps(note), flush=True)
if not min(x["lowest r"] for x in far) >= .99:
    L.stop("the version for the card gives other numbers")
new = a.out.with_name(f".{a.out.name}")
np.savez(new, train=out[:L.N].astype(np.float32), rest=out[L.N:].astype(np.float32), aim=a.kind, ids=hashlib.sha256("\n".join(ids["train"]).encode()).hexdigest(), **fixed)
new.rename(a.out)
print("TARGETS DONE", flush=True)
