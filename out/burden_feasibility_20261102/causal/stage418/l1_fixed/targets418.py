"""Stage 418, attempt L (rules: RULES_L.md): the numbers that the code must say. Processor only; one row a person, so they stay on the cluster.
  python targets418.py local|plain --adni A --out FILE.npz       local: the 128 loudest patterns of RULES_LOCAL.md's seven maps, per scan type; plain: of the scans as they are"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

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
shape, out = scans[0].shape[1:], []
for at, x in K.flat(scans):
    y = D.numbers(D.seven(at, x, shape, own=False) if a.kind == "local" else x, MOST)
    out.append((y - y[:L.N].mean(0)) / y[:L.N].std(0))
out = np.hstack(out)
if out.shape != (sum(map(len, ids.values())), 2 * MOST) or not np.isfinite(out).all():
    L.stop("targets of another size, or not finite")
note = {"kind": a.kind, "numbers": out.shape[1], "spread in the others": float(out[L.N:].std()), "largest": float(np.abs(out).max())}
new = a.out.with_name(f".{a.out.name}")
np.savez(new, train=out[:L.N].astype(np.float32), rest=out[L.N:].astype(np.float32), kind=a.kind, ids=hashlib.sha256("\n".join(ids["train"]).encode()).hexdigest())
new.rename(a.out)
print(json.dumps(note) + "\nTARGETS DONE", flush=True)
