"""Described, no rule (coordinator's point 5, 29 Dec 2026): stage 120's rebuilding error, as warm.heldout_recon counts it on ADNI's held-out people, for plain patterns of the 1,121 training people.
Group averages only.   python patterns_adni.py WARM_FOLDER BANK..."""
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])
import torch  # noqa: E402
import warm  # noqa: E402

COUNTS = (0, 8, 32, 64, 128, 256, 512, 1000)
for root in sys.argv[2:]:
    train, held = (warm.Bank(root, s, "t1", real=True) for s in ("train", "val"))
    n, m, mean_all = len(train), len(held), {k: [] for k in COUNTS}
    few = np.arange(0, m, 50)
    shown = held.images(few, "cpu")[:, :1].numpy().astype(np.float64)
    for v, (a, b) in enumerate(((train.t1, held.t1), (train.flair, held.flair))):
        t0, edge = time.time(), a.shape[1]
        if not np.array_equal(shown[v * len(few):(v + 1) * len(few), 0], np.asarray(b[few], np.float64)):
            raise SystemExit("A CHECK FAILS: these are not the scans that the network rebuilds")
        slabs = [slice(i, min(i + 8, edge)) for i in range(0, edge, 8)]
        load = lambda x, s: np.asarray(x[:, s], np.float32).reshape(len(x), -1)
        gram, cross = np.zeros((n, n)), np.zeros((m, n))
        for s in slabs:
            x, y = load(a, s), load(b, s)
            mu = x.mean(0, dtype=np.float64).astype(np.float32)
            x -= mu
            gram += (x @ x.T).astype(np.float64)
            cross += ((y - mu) @ x.T).astype(np.float64)
        val, vec = np.linalg.eigh(gram)
        val, vec = val[::-1], vec[:, ::-1]
        # rebuilt = mean + sum over patterns of (y.p) p, p = x'vec/sqrt(val): weights on the training people
        weights = {k: ((cross @ vec[:, :k] / val[:k]) @ vec[:, :k].T).astype(np.float32) for k in COUNTS}
        top, bottom = {k: np.zeros(m) for k in COUNTS}, np.zeros(m)
        for s in slabs:
            x, y = load(a, s), load(b, s)
            mu = x.mean(0, dtype=np.float64).astype(np.float32)
            x -= mu
            w = (y != 0).astype(np.float32) + .1
            bottom += w.sum(1, dtype=np.float64)
            for k in COUNTS:
                top[k] += ((mu + weights[k] @ x - y) ** 2 * w).sum(1, dtype=np.float64)
        for k in COUNTS:
            mean_all[k].append((top[k] / bottom).mean())
        print(root.split("/")[-1], ("T1", "FLAIR")[v], f"training people {n}, held-out {m}:", " ".join(f"{k}: {mean_all[k][v]:.4f}" for k in COUNTS), f"({time.time() - t0:.0f} s)", flush=True)
    print(root.split("/")[-1], "mean of the two scans:", " ".join(f"{k}: {np.mean(q):.4f}" for k, q in mean_all.items()), flush=True)
print("PATTERNS DONE", flush=True)
