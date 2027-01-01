"""Stage 477 (RULES.md), arm C: the 384 loudest patterns of stage 418's three levels, per scan type, learned on the training people's scans as they are. targets418.py's way for the local patterns.
  python targets477.py --adni A --out FILE.npz        A holds bank_n4_96 (the job links the scans with spots, or without, under that name). Processor only.
The file holds the fixed averages, spreads and matrix (no person's values), and everybody's numbers (one row a person: it stays on the cluster)."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

import layers409 as L
import levelfly477
import levels418 as T
import look418 as K

MOST = int(os.environ.get("S477_LEVELS", 384))   # a scan type; only a test on few made-up people sets it


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    a = q.parse_args()
    K.free()
    K.N_FIT = L.N
    ids = {s: np.load(a.adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in L.SPLITS}
    if len(ids["train"]) != L.N:
        L.stop("another number of training people")
    scans = [np.concatenate([np.load(a.adni / f"bank_n4_96/{s}_{v}.npy", mmap_mode="r") for s in L.SPLITS]) for v in L.VIEWS]
    shape, out, far, fixed, scaled = scans[0].shape[1:], [], [], {}, T.scaled
    for v, (at, x) in enumerate(K.flat(scans)):
        seen = []

        def noted(y):
            """levels418.scaled, whose averages and spreads are kept."""
            mean, sd = y[:L.N].mean(0, dtype=np.float64), y[:L.N].std(0, dtype=np.float64)
            seen.append((mean, np.maximum(sd, np.percentile(sd, K.LOW))))
            return scaled(y)

        T.scaled = noted
        y = np.concatenate(T.levels(at, x, shape), axis=1)
        T.scaled = scaled
        brain, mean, sd = K.spreads(x)
        got = K.patterns(y)
        z = got["numbers"].double().numpy()[:, :MOST]
        m, s = z[:L.N].mean(0), z[:L.N].std(0)
        out.append((z - m) / s)
        here = dict(kind="levels", shape=np.array(shape), matrix=got["patterns"][:MOST].T.numpy(), middle=y[:L.N].mean(0, dtype=np.float64).astype(np.float32), mean=m, sd=s, brain=at[brain],
                    centre=mean, size=np.maximum(sd, np.percentile(sd, K.LOW)), average=np.concatenate([p for p, _ in seen]), spread=np.concatenate([p for _, p in seen]))
        del y, got
        few = np.linspace(0, L.N - 1, 20).astype(int)   # the version for the card gives these numbers, on 20 training scans that are not moved
        mine = levelfly477.Levels(here)(torch.from_numpy(np.asarray(scans[v][few], np.float32))[:, None]).numpy()
        r = [float(np.corrcoef(mine[:, k], out[-1][few, k])[0, 1]) for k in range(MOST)]
        far.append({"lowest r": min(r), "largest gap": float(np.abs(mine - out[-1][few]).max())})
        fixed |= {f"{k}_{v}": w for k, w in here.items()}
        L.say(f"{L.VIEWS[v]}: patterns learned")
    out = np.hstack(out)
    if out.shape != (sum(map(len, ids.values())), 2 * MOST) or not np.isfinite(out).all():
        L.stop("targets of another size, or not finite")
    print(json.dumps({"kind": "levels", "numbers": out.shape[1], "spread in the others": float(out[L.N:].std()), "largest": float(np.abs(out).max()), "the card's version, T1 and FLAIR": far}), flush=True)
    if not min(f["lowest r"] for f in far) >= .99:
        L.stop("the version for the card gives other numbers")
    new = a.out.with_name(f".{a.out.name}")
    np.savez(new, train=out[:L.N].astype(np.float32), rest=out[L.N:].astype(np.float32), aim="levels", ids=hashlib.sha256("\n".join(ids["train"]).encode()).hexdigest(), **fixed)
    new.rename(a.out)
    print("TARGETS DONE", flush=True)


if __name__ == "__main__":
    main()
