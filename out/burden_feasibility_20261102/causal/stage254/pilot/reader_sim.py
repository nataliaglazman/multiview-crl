"""Made-up data only. Same reader skeleton as stage 234 (5 outer / 3 inner folds, PCA fitted on separate training
subjects, box chosen on training folds). Asks what each reader choice costs when the truth is known."""
import sys, json
import numpy as np
from joblib import Parallel, delayed
from scipy import linalg
from sklearn.model_selection import KFold
N, NT, VOX, BOXES = 1014, 1112, 1000, 16
A_OLD, G_OLD = [1e-3, 1e-2, 1e-1, 1.0], [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
A_ALL = A_OLD + [3.0, 10.0, 30.0, 100.0]
G_ALL = [3e-4, 1e-3, 0.003, 0.01]

def world(rng):
    n = N + NT
    glob = rng.standard_normal((n, 6)); side = rng.standard_normal((n, 4))   # 2 left columns, 2 right columns
    vox = []
    for b in range(BOXES):
        x = 1.0 * glob @ rng.standard_normal((6, VOX)) * np.linspace(1, .4, 6).mean()
        loc = rng.standard_normal((n, 60)) * (np.arange(1, 61) ** -0.5)      # local variation, decaying
        x += loc @ rng.standard_normal((60, VOX))
        if b in (0, 8):                                                       # left box 0, right box 8 (other branch)
            x += .35 * side[:, (0, 1) if b == 0 else (2, 3)] @ rng.standard_normal((2, VOX))
        x += 1.5 * rng.standard_normal((n, VOX))
        vox.append(x.astype(np.float32))
    y = 0.45 * side[:N] + rng.standard_normal((N, 4))
    return vox, y

def pcs(x, k):
    tr, ro = x[N:], x[:N]; m = tr.mean(0); tr = tr - m
    v, u = np.linalg.eigh((tr @ tr.T).astype(np.float64)); o = np.argsort(v)[::-1][:k]
    return ((ro - m) @ ((tr.T @ u[:, o]) / np.sqrt(v[o]))).astype(np.float64)

def sq(a): s = (a * a).sum(1); return np.maximum(s[:, None] + s[None] - 2 * a @ a.T, 0)

def read(kernels, t, sets):
    """kernels: {key: full N x N kernel}; sets: {reader: (keys, alphas)}. Out-of-fold predictions, inner scores, picks."""
    m = t.shape[1]; out = {r: (np.zeros_like(t), np.zeros((5, m)), []) for r in sets}
    for f, (tr, te) in enumerate(KFold(5, shuffle=True, random_state=0).split(t)):
        sc, fits = {}, {}
        for key, K in kernels.items():
            s = np.zeros((3, len(A_ALL), m))
            for i, (a, b) in enumerate(KFold(3).split(tr)):
                a, b = tr[a], tr[b]; w, U = linalg.eigh(K[np.ix_(a, a)], driver="evd"); P = U.T @ t[a]; Q = K[np.ix_(b, a)] @ U
                yb = t[b]; tot = ((yb - yb.mean(0)) ** 2).sum(0)
                for j, al in enumerate(A_ALL): s[i, j] = 1 - ((yb - Q @ (P / (w + al)[:, None])) ** 2).sum(0) / tot
            sc[key] = s.mean(0)
            w, U = linalg.eigh(K[np.ix_(tr, tr)], driver="evd"); fits[key] = (w, U.T @ t[tr], K[np.ix_(te, tr)] @ U)
        for r, (keys, als) in sets.items():
            ai = [A_ALL.index(a) for a in als]
            g = np.stack([sc[k][ai] for k in keys])
            for c in range(m):
                ki, aj = np.unravel_index(g[:, :, c].argmax(), g.shape[:2])
                w, P, Q = fits[keys[ki]]
                out[r][0][te, c] = Q @ (P[:, c] / (w + als[aj])); out[r][1][f, c] = g[ki, aj, c]
                out[r][2].append((keys[ki], als[aj]))
    return out

def r2(t, p): return 1 - ((t - p) ** 2).mean(0) / t.var(0)

def family(cands, t, per_column):
    folds = [te for _, te in KFold(5, shuffle=True, random_state=0).split(t)]; p = np.zeros_like(t)
    for f, te in enumerate(folds):
        S = np.stack([c[1][f] for c in cands])
        pick = S.argmax(0) if per_column else np.full(t.shape[1], S.mean(1).argmax())
        for c in range(t.shape[1]): p[te, c] = cands[pick[c]][0][te, c]
    return float(r2(t, p).mean())

def one(seed):
    rng = np.random.default_rng([7, seed]); vox, y = world(rng); t = (y - y.mean(0)) / y.std(0)
    box = {b: pcs(vox[b], 128) for b in (0, 8, 3)}; whole = pcs(np.hstack(vox), 64)
    z = lambda a: a / a.std(0); u = lambda a: a / np.sqrt(a.var(0).mean())
    res, edges = {}, {}
    cand = {}
    for b, f in box.items():
        for arm, parts in (("box64", [f[:, :64]]), ("box128", [f]), ("box64+whole64", [f[:, :64], whole])):
            d = sum(p.shape[1] for p in parts)
            Dz, Du = sq(np.hstack([z(p) for p in parts])), sq(np.hstack([u(p) for p in parts]))
            K = {("z", g): np.exp(-g * Dz) for g in G_ALL}; K.update({("u", g): np.exp(-g * Du) for g in G_ALL})
            sets = {"now": ([("z", g) for g in (0.003, 0.01)], A_OLD), "wide grid": ([("z", g) for g in G_ALL], A_ALL),
                    "wide grid, PCA scale kept": ([("u", g) for g in G_ALL], A_ALL)}
            o = read(K, t, sets)
            if len(parts) == 2:
                a, c = sq(u(parts[0])), sq(u(parts[1])); K2 = {}
                for g in (1e-3, 3e-3):
                    ka, kc = np.exp(-g * a), np.exp(-g * c)
                    for wt in (1.0, .8, .5, .2): K2[(wt, g)] = wt * ka + (1 - wt) * kc
                o.update(read(K2, t, {"kernel per level": (list(K2), A_ALL)}))
            for r, v in o.items(): cand.setdefault((arm, r), []).append(v)
            if b in (0, 8):
                for k, al in o["now"][2]: edges.setdefault(arm, []).append((k[1] == .003, al == 1.0))
    for (arm, r), c in cand.items():
        res[f"{arm} | {r} | one box per group"] = family(c, t, False); res[f"{arm} | {r} | box per measure"] = family(c, t, True)
    return res, {a: np.mean(e, 0).tolist() for a, e in edges.items()}

if __name__ == "__main__":
    R = Parallel(n_jobs=6)(delayed(one)(s) for s in range(int(sys.argv[1])))
    keys = list(R[0][0]); M = np.array([[r[0][k] for k in keys] for r in R])
    for k, m, s in zip(keys, M.mean(0), M.std(0)): print(f"{m:.3f} (sd {s:.3f})  {k}")
    for arm in R[0][1]: print("share at the old grid's edge (smallest gamma, largest alpha)", arm, np.mean([r[1][arm] for r in R], 0).round(2))
    print("best possible", round(.45**2 / (1 + .45**2), 3))
    np.savez(sys.argv[2], keys=keys, M=M)
