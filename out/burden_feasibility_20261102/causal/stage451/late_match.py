"""Same people, same made-up study as late_scan.py (stage 449). Can a MATCH between a person's early and late scan repair a study that only has late scans?
The match is contrastive (InfoNCE) on the measures of the two visits, no outcome, no label of who is seen late. Two ways:
  one encoder   : the same encoder reads both visits. What changes on average can only be dropped.
  two encoders  : one encoder for early, one for late scans. The late encoder can learn to say what the scan looked like before.
In the study, early scans go through the early encoder and late scans through the late one (that is known: it is the exposure).
Score: the study's estimate as a share of the true change (100% is right) = kept + confounding left x (confounding with nothing adjusted / true change)."""
import sys, time, warnings, numpy as np, torch; warnings.filterwarnings("ignore")
import late_scan as L
torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", "1")))
torch.set_flush_denormal(True); UNITS, FOLDS, STEPS = 64, 5, 600

def match(A, B, two, seed, units=UNITS, steps=None, lr=1e-3, wd=1e-2, T=.1, drop=.2, every=50):
    """A, B: standardised measures of the training people at the early and the late visit. A tenth is held back to choose when to stop (lowest held-out matching loss)."""
    steps = steps or STEPS; torch.manual_seed(seed); A, B = (torch.tensor(x, dtype=torch.float32) for x in (A, B)); n, d = A.shape; p = torch.randperm(n); v, t = p[:n // 10], p[n // 10:]
    mk = lambda: torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.GELU(), torch.nn.Dropout(drop), torch.nn.Linear(256, units))
    E = mk(); F = mk() if two else E
    if two: F.load_state_dict(E.state_dict())
    P = list(E.parameters()) + (list(F.parameters()) if two else []); o = torch.optim.AdamW(P, lr=lr, weight_decay=wd, fused=True); nz = torch.nn.functional.normalize; ce = torch.nn.functional.cross_entropy
    def loss(i):
        s = nz(E(A[i]), dim=1) @ nz(F(B[i]), dim=1).T / T; y = torch.arange(len(i)); return (ce(s, y) + ce(s.T, y)) / 2
    best = (1e9, None, 0)
    for k in range(steps + 1):
        if k % every == 0:
            E.eval(); F.eval()
            with torch.no_grad(): l = float(loss(v))
            if l < best[0]: best = (l, [q.detach().clone() for q in P], k)
            E.train(); F.train()
        x = loss(t[torch.randint(0, len(t), (256,))]); o.zero_grad(); x.backward(); o.step()
    with torch.no_grad():
        for q, w in zip(P, best[1]): q.copy_(w)
    E.eval(); F.eval(); f = lambda net: (lambda X: nz(net(torch.tensor(X, dtype=torch.float32)), dim=1).detach().numpy().astype(float)); return f(E), f(F), best[2], best[0]

def lines(A, B, two, units=UNITS, lam=.1):
    """The same match with straight lines, in closed form (regularised). One encoder: one set of lines and one common centre."""
    if two: a, b = A.mean(0), B.mean(0)
    else: a = b = (A.mean(0) + B.mean(0)) / 2
    X, Y = A - a, B - b; n, d = X.shape; I = np.eye(d) * lam; w = lambda C: (lambda e, V: V / np.sqrt(e) @ V.T)(*np.linalg.eigh(C))
    if two:
        Wx, Wy = w(X.T @ X / n + I), w(Y.T @ Y / n + I); U, s, Vt = np.linalg.svd(Wx @ (X.T @ Y / n) @ Wy); P, Q = Wx @ U[:, :units] * np.sqrt(s[:units]), Wy @ Vt[:units].T * np.sqrt(s[:units])
    else:
        W = w((X.T @ X + Y.T @ Y) / (2 * n) + I); C = X.T @ Y / n; e, V = np.linalg.eigh(W @ (C + C.T) / 2 @ W); o = np.argsort(-e)[:units]; P = Q = W @ V[:, o] * np.sqrt(np.maximum(e[o], 0))
    return (lambda Z: (Z - a) @ P), (lambda Z: (Z - b) @ Q)

def readings(F1, F2, y1, seeds=(1, 2, 3), fold_seed=0):
    n = len(y1); g = np.random.default_rng(fold_seed).permutation(n) % FOLDS; R = {}; info = []
    def put(name, t, a, b): R.setdefault(name, (np.empty(n), np.empty(n))); R[name][0][t], R[name][1][t] = a, b
    for f in range(FOLDS):
        o, t = g != f, g == f; mu, sd = F1[o].mean(0), F1[o].std(0); sd = np.where(sd > 1e-9, sd, 1); A, B = (F1 - mu) / sd, (F2 - mu) / sd
        def read(name, e1, e2):
            Z = e1(A[o]); m, s = Z.mean(0), Z.std(0) + 1e-9; r = L.ridge((Z - m) / s, y1[o]); put(name, t, r((e1(A[t]) - m) / s), r((e2(B[t]) - m) / s))
        same = lambda Z: Z; read("all measures, as it is", same, same)
        V = np.linalg.svd(A[o] - A[o].mean(0), full_matrices=False)[2][:UNITS].T; read(f"{UNITS} main patterns, as it is", lambda Z: Z @ V, lambda Z: Z @ V)
        D = L.directions((B - A)[o], 4); c = lambda Z: Z - (Z @ D) @ D.T; read("all measures, 4 directions of change out", c, c)
        X, Y = B[o] - B[o].mean(0), A[o] - A[o].mean(0); lam = best_lam(X, Y); W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y); read("late measures translated back to early ones", same, lambda Z: A[o].mean(0) + (Z - B[o].mean(0)) @ W)
        for two in (False, True):
            k = "one encoder per visit" if two else "one encoder for both visits"; e1, e2 = lines(A[o], B[o], two); read(f"straight-line match, {k}", e1, e2)
            for s in seeds:
                e1, e2, stop, val = match(A[o], B[o], two, 100 * s + f); read(f"match {s}, {k}", e1, e2); info.append((two, stop, val))
    return R, info

def best_lam(X, Y):
    i = np.arange(len(X)) % 5 == 0; S, U = np.linalg.eigh(X[~i].T @ X[~i]); b = U.T @ (X[~i].T @ Y[~i]); lam = np.logspace(0, 5, 16); return lam[int(np.argmin([((Y[i] - X[i] @ U @ (b / (S[:, None] + l))) ** 2).sum() for l in lam]))]

def run(F1, F2, Y1, Y2, title="everybody", B=10000, seeds=(1, 2, 3), verdict=True):
    keep, y1, y2 = L.composite(Y1, Y2); F1, F2, y1, y2 = F1[keep], F2[keep], y1[keep], y2[keep]; t0 = time.time(); R, info = readings(F1, F2, y1, seeds); e = L.chance(R["all measures, as it is"][0]); n = len(y1)
    I = np.random.default_rng(1).integers(0, n, (B, n)); ci = lambda x: np.percentile(x, [2.5, 97.5]); gap = lambda e, x: (e * x).sum(-1) / e.sum(-1) - ((1 - e) * x).sum(-1) / (1 - e).sum(-1)
    truth = float((e * (y2 - y1)).sum() / e.sum()); conf = float(gap(e, y1))
    def score(e, y1, y2, m1, m2): t, k, l = L.study(e, y1, y2, m1, m2); return k, l, k + l * gap(e, y1) / t
    names = [k for k in R if not k.startswith("match ")]; groups = {k: [k] for k in names}
    for k in ("one encoder for both visits", "one encoder per visit"): groups[f"MATCH, {k} (mean of {len(seeds)})"] = [f"match {s}, {k}" for s in seeds]
    print(f"\n== {title}: {n} people, true change {truth:.3f}; nothing adjusted finds {100 * (1 + conf / truth):.0f}% of it. ({time.time() - t0:.0f} s; stopped at steps {sorted(i[1] for i in info if not i[0])} / {sorted(i[1] for i in info if i[0])}; held-out loss {np.mean([i[2] for i in info if not i[0]]):.2f} / {np.mean([i[2] for i in info if i[0]]):.2f})")
    out = {}
    for k, G in groups.items():
        p = np.array([score(e, y1, y2, *R[q]) for q in G]); b = np.zeros((3, B))
        for J, at in zip(np.array_split(I, 20), np.array_split(np.arange(B), 20)): b[:, at] = np.mean([score(e[J], y1[J], y2[J], R[q][0][J], R[q][1][J]) for q in G], 0)
        out[k] = (p, b); print(f"   {k:58s} kept {100*p[:,0].mean():4.0f}%  confounding left {100*p[:,1].mean():4.0f}%   ESTIMATE {100*p[:,2].mean():4.0f}% of the truth [{100*ci(b[2])[0]:.0f}, {100*ci(b[2])[1]:.0f}]" + (f"  each: {np.round(100*p[:,2]).astype(int).tolist()}" if len(G) > 1 else ""))
    if verdict:
        M1, M2 = (out[f"MATCH, {k} (mean of {len(seeds)})"] for k in ("one encoder for both visits", "one encoder per visit")); L1, L2 = (out[f"straight-line match, {k}"] for k in ("one encoder for both visits", "one encoder per visit")); A = out["all measures, as it is"]
        for name, one, two in (("NETWORK MATCH (main)", M1, M2), ("STRAIGHT-LINE MATCH", L1, L2)):
            k, l = two[0][:, 0], two[0][:, 1]; dk = two[1][0] - A[1][0]; d1k = two[1][0] - one[1][0]; d1l = one[1][1] - two[1][1]; fk, fl = k.mean() - one[0][:, 0].mean(), one[0][:, 1].mean() - l.mean()
            q1 = k.mean() >= .90 and k.min() >= .85 and ci(dk)[0] > 0; left = abs(l.mean()); q2 = "REPAIRS THE STUDY" if left <= .10 else "MISSES PART OF THE CONFOUNDING" if left <= .25 else "COSTS TOO MUCH"
            q3 = (fk >= .10 and ci(d1k)[0] > 0) or (fl >= .10 and ci(d1l)[0] > 0)
            print(f"   {name}: against as it is, kept {100*(k.mean()-A[0][0,0]):+.0f} [{100*ci(dk)[0]:.0f}, {100*ci(dk)[1]:.0f}]; against one encoder, kept {100*fk:+.0f} [{100*ci(d1k)[0]:.0f}, {100*ci(d1k)[1]:.0f}], left {-100*fl:+.0f} [{-100*ci(d1l)[1]:.0f}, {-100*ci(d1l)[0]:.0f}]")
            print("      Q1", "GIVES THE DECLINE BACK" if q1 else "DOESN'T GIVE THE DECLINE BACK", "| Q2", q2, "| Q3", "IT TAKES AN ENCODER FOR EACH VISIT" if q3 else "two encoders not shown to be needed")
    return out
