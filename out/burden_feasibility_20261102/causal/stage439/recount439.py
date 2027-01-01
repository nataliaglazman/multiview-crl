"""Stages 439 and 442, the second program, written separately from score439.py: F of every network a rule names, from the scans and the saved weights alone. Its own forward pass, second channel, ridge (scikit-learn) and F (every pair of
different people written out).   python recount439.py [--jobs 5]   compares with scores/ and prints the largest difference; passes at .002 of F and of R2"""
import csv
import sys
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import Ridge

R = Path("/data/natalia/stage439")
NETS = ["contrastive", "tuned", "moderate", "strong", "twin", "tunedcon", "CF", "AF"]


def adni(view):
    order, rows = np.load(R / "local/scan_rows.npy").tolist(), np.load(R / "local/people.npz")["rows"]
    a = np.load(R / f"local/scan_{view}.npy", mmap_mode="r")
    return a, [order.index(r) for r in rows]


def volumes(view):
    out = []
    for r in csv.DictReader(open(R / "scans.csv")):
        f = R / "prep" / "{set}_{subject}_{condition}_{repeat}_{view}.npz".format(**r)
        if r["view"] == view and r["repeat"] == "1" and r["condition"] != "headmotion1" and f.exists():
            out.append((r["set"], r["subject"], r["condition"], f))
    return out


def second_channel(view):
    f, own = np.load(R / "local/scan_flair.npy", mmap_mode="r"), np.load(R / f"local/scan_{view}.npy", mmap_mode="r")
    inside = sum((np.asarray(f[i]) != 0).astype(int) for i in range(200)) >= 100
    b = np.load(R / f"nets/basis_{view}.npz")
    v = b["basis"][:, :16].astype(np.float64)

    def left(x):
        x = np.asarray(x, np.float64)
        z = (x[inside] - x[x != 0].mean()) / x[x != 0].std() - b["mean"]
        return z - v @ (v.T @ z)

    size = np.concatenate([left(own[i]) for i in range(200)]).std()

    def channel(x):
        y = np.zeros((96, 96, 96))
        y[inside] = left(x) / size
        return y

    return channel


def code(state, view, scans):
    p = {"t1": "encoder.net.", "flair": "encoder_v1.net."}[view]
    w = {k[len(p):]: v.float() for k, v in state.items() if k.startswith(p)}
    extra = second_channel(view) if w["0.weight"].shape[1] == 2 else None
    out = []
    with torch.no_grad():
        for x in scans:
            x = np.asarray(x, np.float32)
            h = torch.tensor(np.stack([x] + ([extra(x)] if extra else [])), dtype=torch.float32)[None]
            for n in (0, 2, 4, 6):
                h = torch.nn.functional.gelu(torch.conv3d(h, w[f"{n}.weight"], w[f"{n}.bias"], stride=2, padding=1))
            last = max(int(k.split(".")[0]) for k in w)
            out.append((w[f"{last}.weight"] @ h.reshape(-1) + w[f"{last}.bias"]).numpy())
    return np.array(out, np.float64)


def readings(x, y, held, new):
    x0, y0 = x[~held], y[~held]
    grid, loss = [10 ** (-3 + k / 2) for k in range(17)], np.zeros((17, y.shape[1]))
    n = np.arange(len(x0)) % 10
    for f in range(10):
        a, b = n != f, n == f
        m, s = x0[a].mean(0), x0[a].std(0) + 1e-9
        for g, r in enumerate(grid):
            loss[g] += ((Ridge(alpha=r * x.shape[1]).fit((x0[a] - m) / s, y0[a]).predict((x0[b] - m) / s) - y0[b]) ** 2).sum(0)
    m, s, best = x0.mean(0), x0.std(0) + 1e-9, loss.argmin(0)
    p, q = np.zeros((held.sum(), y.shape[1])), np.zeros((len(new), y.shape[1]))
    for g in set(best):
        fit = Ridge(alpha=grid[g] * x.shape[1]).fit((x0 - m) / s, y0[:, best == g])
        p[:, best == g], q[:, best == g] = fit.predict((x[held] - m) / s).reshape(len(p), -1), fit.predict((new - m) / s).reshape(len(q), -1)
    t = y[held]
    return q / p.std(0), (1 - ((t - p) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)).mean()


def square(d):
    return np.mean([d[a] * d[b] for a, b in permutations(range(len(d)), 2)])


def one(kind, seed):
    torch.set_num_threads(2)
    f = f"/data/natalia/stage442/nets/{kind}_s{seed}.pt" if kind in ("CF", "AF") else R / f"nets/{kind}_{seed}.pt"
    state = torch.load(f, map_location="cpu")["model"]
    p = np.load(R / "local/people.npz")
    y, held, c = p["y"].astype(float), p["held"], {}
    for v in ("t1", "flair"):
        a, at = adni(v)
        names = volumes(v)
        c[v] = code(state, v, (a[i] for i in at)), dict(zip([n[:3] for n in names], code(state, v, (np.load(n[3])["x"] for n in names))))
    keys = sorted(k for k in c["t1"][1] if k[0] == "B")
    q, r_move = readings(c["t1"][0], y, held, np.array([c["t1"][1][k] for k in keys]))
    q = dict(zip(keys, q))
    move = np.sqrt(max(square(np.array([q["B", s, "headmotion2"] - q["B", s, "standard"] for s in sorted({k[1] for k in keys}) if ("B", s, "headmotion2") in q and ("B", s, "standard") in q])), 0))
    keys = sorted(k for k in c["t1"][1] if k[0] == "A" and k in c["flair"][1])
    q, r_scan = readings(np.hstack([c["t1"][0], c["flair"][0]]), y, held, np.array([np.hstack([c["t1"][1][k], c["flair"][1][k]]) for k in keys]))
    q, got = dict(zip(keys, q)), []
    for a, b in combinations(sorted({k[2] for k in keys}), 2):
        d = [q["A", s, b] - q["A", s, a] for s in sorted({k[1] for k in keys}) if ("A", s, a) in q and ("A", s, b) in q]
        if len(d) >= 8:
            got.append(square(np.array(d)))
    return kind, seed, move, np.sqrt(max(np.mean(got), 0)), r_move, r_scan


def main():
    import score439 as S

    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    worst = 0
    for kind, seed, *mine in Parallel(n_jobs=jobs)(delayed(one)(k, s) for k in NETS for s in (42, 1, 2)):
        z = np.load(R / f"scores/{kind}_{seed}.npz")
        theirs = []
        for s, pairs in (("B", S.movement), ("A", S.scanners)):
            who, d = pairs(z[f"keys{s}"], z[f"code_{s}"][:, :253])
            theirs.append(float(S.fake(d, np.ones((1, len(who))))[0]))
        theirs += [z["code_B_r2"][:253].mean(), z["code_A_r2"][:253].mean()]
        gap = np.abs(np.subtract(mine, theirs))
        worst = max(worst, gap.max())
        print(kind, seed, "largest difference", f"{gap.max():.1e}", flush=True)
    print("RECOUNT", "PASSES" if worst < 0.002 else "FAILS", f"{worst:.1e}")


if __name__ == "__main__":
    main()
