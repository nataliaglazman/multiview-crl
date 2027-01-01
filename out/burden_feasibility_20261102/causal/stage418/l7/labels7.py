"""Stage 418, yardstick 3 (rules: RULES_L7.md): who has labels, and who is put aside. Processor only.   python labels7.py --adni A --out FILE.npz
One row a person: the file stays on the cluster."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

q = argparse.ArgumentParser()
q.add_argument("--adni", type=Path, required=True)
q.add_argument("--out", type=Path, required=True)
a = q.parse_args()
import all371 as X

with np.load(a.adni / "stage384/local/people.npz") as d:
    rows, y, held, n = d["rows"], d["y"].astype(np.float64), d["held"].astype(bool), int(d["n_train"])
ids = np.load(a.adni / "bank_n4_96/train_ids.npy", allow_pickle=True).astype(str)
every = np.load(a.adni / "stage384/ids.npy").astype(str)
at = np.flatnonzero(~held)
if len(ids) != n or not np.array_equal(every[:n], ids) or rows[at].max() >= n or rows[held].min() < n:
    raise SystemExit("the measured people are not where they should be")
twins = set()
for v in ("t1", "flair"):
    x = np.concatenate([np.load(a.adni / f"bank_n4_96/{s}_{v}.npy", mmap_mode="r") for s in ("train", "val", "test")])
    twins |= set(X.alike(x)[0].ravel().tolist())
can = np.array([i for i in at if rows[i] not in twins])
aside = np.sort(np.random.default_rng(4187).permutation(can)[:round(len(at) / 10)])
fit = np.setdiff1d(at, aside)
mean, sd = np.nanmean(y[fit], 0), np.nanstd(y[fit], 0)
z = (y - mean) / sd
labels, there = np.zeros((n, y.shape[1]), np.float32), np.zeros((n, y.shape[1]), np.float32)
labels[rows[fit]], there[rows[fit]] = np.nan_to_num(z[fit]), np.isfinite(z[fit])
if not np.isfinite(labels).all() or (there.sum(1) > 0).sum() != len(fit):
    raise SystemExit("labels missing or not finite")
new = a.out.with_name(f".{a.out.name}")
np.savez(new, labels=labels, there=there, mean=mean, sd=sd, fit=fit, aside=aside, ids=hashlib.sha256("\n".join(ids).encode()).hexdigest())
os.replace(new, a.out)
print(json.dumps({"measured training people": len(at), "with labels": len(fit), "put aside": len(aside), "people with a near-twin": len(twins), "measures": y.shape[1], "missing": int((~np.isfinite(z[fit])).sum())}))
print("LABELS DONE", flush=True)
