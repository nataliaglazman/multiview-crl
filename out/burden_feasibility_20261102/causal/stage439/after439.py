"""Stage 439, added after the results were seen (described only): the cleaning by one direction, done again with recount439.py's code, and what F cannot see: how much single people's readings still change.
One direction, movement, T1: found in half of the people, everything below in the other half; halves swapped, three random splits.   python after439.py"""
import numpy as np
import torch
from joblib import Parallel, delayed
from scipy.stats import ttest_ind

import recount439 as C


def one(kind, seed):
    torch.set_num_threads(2)
    state = torch.load(f"/data/natalia/stage442/nets/{kind}_s{seed}.pt" if kind in ("CF", "AF") else C.R / f"nets/{kind}_{seed}.pt", map_location="cpu")["model"]
    p = np.load(C.R / "local/people.npz")
    y, held = p["y"].astype(float), p["held"]
    a, at = C.adni("t1")
    x, names = C.code(state, "t1", (a[i] for i in at)), [n for n in C.volumes("t1") if n[0] == "B"]
    pub = dict(zip([n[1:3] for n in names], C.code(state, "t1", (np.load(n[3])["x"] for n in names))))
    who = [s for s in sorted({k[0] for k in pub}) if (s, "headmotion2") in pub]
    sd = x[~held].std(0) + 1e-9
    x, still, moved = x / sd, np.array([pub[s, "standard"] for s in who]) / sd, np.array([pub[s, "headmotion2"] for s in who]) / sd
    out = []
    for n in range(3):
        o = np.random.default_rng([4392, n]).permutation(len(who))
        for find, use in ((o[::2], o[1::2]), (o[1::2], o[::2])):
            row = []
            for k in (0, 1):
                d = moved[find] - still[find]
                e, v = np.linalg.eigh(d.T @ d)
                u = v[:, -k:] if k else np.zeros((x.shape[1], 1))
                off = lambda z: z - (z @ u) @ u.T
                q, r2 = C.readings(off(x), y, held, off(np.vstack([still[use], moved[use]])))
                s, m = q[: len(use)], q[len(use):]
                h = len(use) // 2
                wrong = (ttest_ind(s[:h], m[h:], equal_var=False).pvalue < 0.05).sum()
                row.append([np.sqrt(max(C.square(m - s), 0)), np.sqrt(np.mean((m - s) ** 2)), (m - s).std(0).mean(), wrong, r2])
            out.append(row)
    return kind, seed, np.mean(out, axis=0)


got = Parallel(n_jobs=4)(delayed(one)(k, s) for k in ("contrastive", "tuned", "CF", "AF") for s in (42, 1, 2))
print("each: F, root mean square change of single people, its part that differs between people, measures of 253 called different (36 or 37 against 37 people), ADNI R2")
for k in ("contrastive", "tuned", "CF", "AF"):
    m = np.mean([g[2] for g in got if g[0] == k], axis=0)
    print(k, "before", np.round(m[0], 3).tolist(), "one direction out", np.round(m[1], 3).tolist(), flush=True)
