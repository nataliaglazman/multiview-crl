"""Made-up data: does pairing T1 at one visit with FLAIR at a far visit (F), in place of the same visit (S), change what a small
InfoNCE-trained network keeps, at ADNI's numbers? 432 people, five folds, about 300 trained on per fold. Real changes set from FreeSurfer."""
import sys, time, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
torch.set_num_threads(1)
FOLDS = int(os.environ.get('FOLDS', 5)); T, ST, SE = 16, 8, 2   # latents: fixed in a person, slowly changing, of the session only
def world(seed, r_state, n=432, extra=900, session=.3):
    g = np.random.default_rng([317, seed]); N = n + extra
    trait = g.standard_normal((N, T)); s1 = g.standard_normal((N, ST))
    s2 = r_state * s1 + np.sqrt(1 - r_state**2) * g.standard_normal((N, ST))
    t2 = .995 * trait + np.sqrt(1 - .995**2) * g.standard_normal((N, T))
    amp = np.r_[np.linspace(1.2, .5, T), np.linspace(1.2, .5, ST), np.full(SE, session)]
    Z = [np.c_[trait, s1, g.standard_normal((N, SE))] * amp, np.c_[t2, s2, g.standard_normal((N, SE))] * amp]
    D = amp.size + 10; X = {}
    for view in range(2):
        A = g.standard_normal((D, 150)) / np.sqrt(D); B = g.standard_normal((150, 160)) / np.sqrt(150)
        for v in range(2):
            nuis = .7 * g.standard_normal((N, 10))
            X[view, v] = (np.tanh(1.5 * np.c_[Z[v], nuis] @ A) @ B + .25 * g.standard_normal((N, 160)) / 1.).astype(np.float32)
    sd = np.concatenate([X[0, 0], X[0, 1]]).std()
    return torch.stack([torch.stack([torch.from_numpy(X[m, v] / sd) for v in range(2)]) for m in range(2)]), s1, s2, trait, n
def net(seed):
    torch.manual_seed(seed); return nn.Sequential(nn.Linear(160, 160), nn.GELU(), nn.Linear(160, 64))
def nce(a, b, tau=.1):
    a, b = ((z - z.mean(0)) / (z.std(0) + 1e-8) for z in (a, b)); a, b = Fn.normalize(a, dim=1), Fn.normalize(b, dim=1)
    s = a @ b.T / tau; y = torch.arange(len(a)); return (Fn.cross_entropy(s, y) + Fn.cross_entropy(s.T, y)) / 2
def train(X, tr, va, arm, seed, steps=1500, every=75, lr=2e-3):
    e = [net(seed), net(seed)]; opt = torch.optim.AdamW([p for m in e for p in m.parameters()], lr=lr)
    g = np.random.default_rng(seed); gv = np.random.default_rng(seed + 9); best = (9e9, 0, None); sets = [np.random.default_rng(j).choice(len(va), 32, replace=False) for j in range(8)]
    for step in range(1, steps + 1):
        i = tr[g.choice(len(tr), 32, replace=False)]; v = gv.integers(0, 2, 32); w = v if arm == "S" else 1 - v
        i, v, w = (torch.as_tensor(q) for q in (i, v, w)); a, b = X[0][v, i], X[1][w, i]
        loss = nce(e[0](a), e[1](b)); opt.zero_grad(); loss.backward(); opt.step()
        if step % every == 0:
            with torch.no_grad():
                z = {(m, q): e[m](X[m, q][va]) for m in range(2) for q in range(2)}
                L = np.mean([float(nce(z[0, q][s], z[1, q if arm == "S" else 1 - q][s])) for s in sets for q in range(2)])
            if L < best[0]: best = (L, step, [ {k: t.clone() for k, t in m.state_dict().items()} for m in e])
    for m, st in zip(e, best[2]): m.load_state_dict(st)
    with torch.no_grad(): return {(m, q): e[m](X[m, q]).numpy() for m in range(2) for q in range(2)}, best[1], best[0]
def ridge(x, y, a):
    mx, my, sx = x.mean(0), y.mean(0), x.std(0) + 1e-8; q = (x - mx) / sx; w = np.linalg.solve(q.T @ q + a * np.eye(q.shape[1]), q.T @ (y - my)); return lambda z: (z - mx) / sx @ w + my
def measure(C, te, un, s1, s2, trait):
    """per held-out person: steadiness terms, reading of the state at both visits; readouts and gauges from people never trained on"""
    out = {}
    for m in range(2):
        u = C[m, 0][un]; mu = u.mean(0); U, S, V = np.linalg.svd(u - mu, full_matrices=False); P = V[:20].T; sd = ((u - mu) @ P).std(0)
        z1, z2 = (((C[m, q][te] - mu) @ P) / sd for q in range(2)); out["steady", m] = (z1, z2)
        half = len(un) // 2; f = ridge(C[m, 0][un], np.c_[s1[un], trait[un]], 30.); p1, p2 = f(C[m, 0][te]), f(C[m, 1][te])
        fh = ridge(C[m, 0][un[:half]], np.c_[s1[un[:half]], trait[un[:half]]], 30.); yh = np.c_[s1[un[half:]], trait[un[half:]]]; r2 = 1 - ((fh(C[m, 0][un[half:]]) - yh)**2).sum(0) / ((yh - yh.mean(0))**2).sum(0)
        out["read", m] = (p1[:, :ST], p2[:, :ST]); out["level", m] = r2
    return out
def experiment(seed, r_state, arms="SF", session=.3):
    X, s1, s2, trait, n = world(seed, r_state, session=session); un = np.arange(n, len(s1)); g = np.random.default_rng(seed); order = g.permutation(n); res = {}
    for k, arm in enumerate(arms):
        rows = []; stops = []; losses = []
        for f in range(FOLDS):
            te = order[f::5]; rest = np.setdiff1d(order, te); rest = g.permutation(rest) if False else np.random.default_rng([seed, f]).permutation(rest); va, tr = rest[:43], rest[43:]
            C, st, L = train(X, tr, va, arm.upper(), 1000 * seed + f + (500 if arm.islower() else 0)); stops.append(st); losses.append(L)
            rows.append((te, measure(C, te, un, s1, s2, trait)))
        res[arm + str(k)] = (rows, stops, losses)
    d = s2 - s1; out = {}
    for name, (rows, stops, losses) in res.items():
        te = np.concatenate([r[0] for r in rows]); st = np.mean([np.mean([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(20)]) for r in rows for a, b in (r[1]["steady", 0], r[1]["steady", 1])])
        slope, r2c = [], []
        for m in range(2):
            p = np.concatenate([r[1]["read", m][1] - r[1]["read", m][0] for r in rows]); t = d[te]
            for j in range(ST):
                slope.append(np.cov(p[:, j], t[:, j])[0, 1] / t[:, j].var(ddof=1)); r2c.append(np.corrcoef(p[:, j], t[:, j])[0, 1]**2)
        lev = np.mean([r[1]["level", m] for r in rows for m in range(2)], 0)
        out[name] = dict(steady=st, slope=np.mean(slope), r2c=np.mean(r2c), level_state=lev[:ST].mean(), level_trait=lev[ST:].mean(), stop=int(np.median(stops)), loss=np.mean(losses))
    return out
if __name__ == "__main__":
    from joblib import Parallel, delayed
    t0 = time.time(); r, worlds, arms = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; ses = float(sys.argv[4]) if len(sys.argv) > 4 else .3
    R = Parallel(n_jobs=int(os.environ.get('JOBS', 2)))(delayed(experiment)(s, r, arms, ses) for s in range(worlds)); names = list(R[0])
    print(f"state r between visits {r}, session strength {ses}, {worlds} worlds, {time.time()-t0:.0f} s")
    for n in names: print("  ", n, " ".join(f"{k} {np.mean([q[n][k] for q in R]):.3f}" for k in R[0][n]))
    a, b = names[:2]; print(f"   {b} minus {a}: " + ", ".join(f"{k} {np.mean([q[b][k] - q[a][k] for q in R]):+.3f} (sd over worlds {np.std([q[b][k] - q[a][k] for q in R]):.3f})" for k in ("steady", "slope", "r2c", "level_state", "level_trait")))
