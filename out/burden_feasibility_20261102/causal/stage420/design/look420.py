"""Stage 420, made-up test of the check that changes no scan (no real data).   python look420.py WORLD SHARED SEED
Stage 412's made-up boxes: 256 boxes, patterns in both scans (S), patterns in one scan alone (O), 32 further patterns E that are in both scans (shared) or in T1 alone (t1own).
Codes whose true share of one-scan patterns is known by construction; neutral features are another mix of the same patterns with their own noise. LEARNED adds a part learned by heart. Counts each of the first 64 whitened directions alike."""
import json
import sys

import numpy as np

world, k, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
LEARNED = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0  # learned by heart: a part that both scans of a TRAINING person share and nothing predicts, with this share of the variance
B, N, TR, OWN, C = 256, 1552, 1121, 6, 64
r = np.random.default_rng([420, seed])
glob = r.standard_normal((N, 12))
def patterns(n):
    m = np.einsum("np,bpk->nbk", glob, r.standard_normal((B, 12, n))) / 12**.5
    return (.5 * m + .75**.5 * r.standard_normal((N, B, n))).reshape(N, -1)
S, O = patterns(k), [patterns(OWN), patterns(OWN)]
E = r.standard_normal((N, 32))
def features(v):
    out = []
    for b in range(B):
        x = .5 * S[:, b * k:(b + 1) * k] @ r.standard_normal((k, C)) + .5 * O[v][:, b * OWN:(b + 1) * OWN] @ r.standard_normal((OWN, C)) + 1.5 * r.standard_normal((N, C))
        if world == "shared" or v == 0:
            x += .5 * E[:, b // 16 * 2:b // 16 * 2 + 2] @ r.standard_normal((2, C))
        out.append(x)
    return np.hstack(out)
neutral, net = [features(v) for v in (0, 1)], [features(v) for v in (0, 1)]
def std(z):
    return (z - z[:TR].mean(0)) / (z[:TR].std(0) + 1e-9)
gram = [std(x) @ std(x).T / x.shape[1] for x in neutral]
eig = [np.linalg.eigh(g[:TR, :TR]) for g in gram]
def white(z, n=64):
    z = std(z); u, s, vt = np.linalg.svd(z[:TR], full_matrices=False)
    n = min(n, int((s > s[0] * 1e-6).sum()))
    return z @ (vt[:n].T / s[:n]) * TR**.5, s[:n] ** 2
def ridge(v, y):
    s, u = eig[v]; s = np.maximum(s, 0); ut, best = u.T @ y[:TR], None
    for lam in np.logspace(-4, 3, 22):
        h = u**2 @ (s / (s + lam)); e = (((y[:TR] - u @ ((s / (s + lam))[:, None] * ut)) / (1 - h)[:, None])**2).sum(0)
        p = gram[v][TR:, :TR] @ (u @ (ut / (s + lam)[:, None]))
        if best is None: best = [e, p]
        else:
            on = e < best[0]; best[0][on], best[1][:, on] = e[on], p[:, on]
    t = y[TR:]; return 1 - ((t - best[1])**2).sum(0) / ((t - t.mean(0))**2).sum(0)
def score(parts, v):
    z = sum(parts.values()); y, size = white(z)
    zs = z[:TR].std(0) + 1e-9; _, s, vt = np.linalg.svd(std(z)[:TR], full_matrices=False); m = y.shape[1]
    own = ((parts["own"] - parts["own"][:TR].mean(0)) / zs @ (vt[:m].T / s[:m]) * TR**.5).var(0) / y.var(0)
    a, b = ridge(1 - v, y), ridge(v, y); w = size / size.sum()
    return {"own share": own.mean(), "other scan": a.mean(), "same scan": b.mean(), "ratio": a.mean() / b.mean(), "by size": (a @ w) / (b @ w)}
out = {"world": world, "shared": k, "seed": seed}
for width in (40, 512):
    for share in (0, .05, .1, .25, .5):
        got = []
        for v in (0, 1):
            q = lambda x, n: x @ r.standard_normal((x.shape[1], n)) / x.shape[1]**.5 @ (r.standard_normal((n, 512)) / n**.5)
            both = q(S, width) + (.5 * q(E, 32) if world == "shared" else 0)
            own = q(np.hstack([O[v], *([E * 4] if world == "t1own" and v == 0 else [])]), width)
            if LEARNED:
                by_heart = by_heart if v else r.standard_normal((TR, 512))
                both[:TR] = (1 - LEARNED)**.5 * both[:TR] + LEARNED**.5 * both.std() * by_heart
            got.append(score({"both": (1 - share)**.5 * both, "own": share**.5 * own, "noise": .2 * q(r.standard_normal((N, 512)), 512)}, v))
        out[f"width {width}, own {share}"] = {n: round(float(np.mean([g[n] for g in got])), 3) for n in got[0]}
# stage 412's pair that fooled the older check: the plain squeeze (keeps T1's own) against two matched numbers a box
def cca(b):
    x = [std(net[v][:, b * C:(b + 1) * C]) for v in (0, 1)]; w = []
    for a in x:
        s, u = np.linalg.eigh(a[:TR].T @ a[:TR] / TR + .1 * np.eye(C)); w.append(u / s**.5 @ u.T)
    u, _, vt = np.linalg.svd(w[0] @ x[0][:TR].T @ x[1][:TR] @ w[1]); return x[0] @ w[0] @ u[:, :2], x[1] @ w[1] @ vt[:2].T
pairs = [cca(b) for b in range(B)]
for name, codes in (("plain squeeze", net), ("two matched numbers a box", [np.hstack([p[v] for p in pairs]) for v in (0, 1)])):
    got = [score({"own": np.zeros(x.shape), "all": x}, v) for v, x in enumerate(codes)]
    out[name] = {n: round(float(np.mean([g[n] for g in got])), 3) for n in got[0] if n != "own share"}
print(json.dumps(out))
