"""Level 1 on made-up codes, by smallest difference: false alarms and losses found. True factors of 1,000 training people, rotated, with noise. No saved code is opened.
python margin374.py BANK KEY N"""
import json, sys, time
from pathlib import Path
import numpy as np
import patch374 as P
from fast374 import read


def main(bank, K, n):
    t0, K, n, bank = time.time(), int(K), int(n), Path(bank); import bank as B
    cols, names = list(B.CAUSAL_FACTORS), ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
    if (bank / "bank283.json").exists():
        cols, names = cols[:3] + [3] + cols[3:], names[:3] + ["spot"] + names[3:]
    order = np.random.default_rng([3740, K]).permutation(2000); fit, use = np.sort(order[:1000]), np.sort(order[1000 : 1000 + n]); Y = {}
    for v in ("t1_04", "flair"):
        x = np.load(bank / f"train_{v}.npy", mmap_mode="r"); kept = P.brain(x); Y[v] = P.summarise(x[use], kept, P.patterns(x[fit], kept)).astype(np.float64)
    z = np.load(bank / "train_zc.npy").astype(np.float64)[use][:, cols]; z = (z - z.mean(0)) / z.std(0); k, w = z.shape[1], P.weights(n)
    def code(base, *key):
        q = np.random.default_rng([374, K, *key]); return base @ np.linalg.qr(q.standard_normal((k, k)))[0] + 0.36 * q.standard_normal((n, k))
    def sc(c):
        return [P.scores(Y[v], read(c, Y[v].reshape(n, -1)).reshape(Y[v].shape), w) for v in Y]
    S = np.array([sc(code(z, 0, i)) for i in range(10)]); rng = np.random.default_rng(1); M = (0.005, 0.01, 0.015, 0.02, 0.03)
    split = [(lambda q: (q[:3], q[3:]))(rng.permutation(10)[:6]) for _ in range(100)]
    say = lambda what, prs, L: print(what, {v: {m: round(float(np.mean([P.judge(S[a, i], L[b, i], "off", margin=m)[0].any() for a, b in prs])), 2) for m in M} for i, v in enumerate(Y)}, "%.0f s" % (time.time() - t0), flush=True)
    print(bank.name, K, n, "reads", np.round([[s[0].max() for s in S[:, i]] for i in (0, 1)], 2).tolist()); say("complete against complete", split, S)
    for f in range(k):
        y = z.copy(); y[:, f] = read(np.delete(z, f, 1), z[:, [f]])[:, 0]; L = np.array([sc(code(y, 1, f, i)) for i in range(4)])
        say("lost " + names[f], [(rng.choice(10, 3, replace=False), rng.choice(4, 3, replace=False)) for _ in range(40)], L)


if __name__ == "__main__":
    main(*sys.argv[1:])
