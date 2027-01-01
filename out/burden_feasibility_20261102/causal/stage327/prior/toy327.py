"""Made-up data, no images (stage 327, before its rules): when a code trained on far-visit pairs (F) reads a person's changes less
well than one trained on same-visit pairs (S), can the test tell "it drops what changes" from "it holds less detail in general"?

Stage 319's toy world and training (causal/stage319/prior/toy319.py) at stage 327's numbers: 264 people train, 63 choose the stop,
225 with two visits are followed over time (120 at the far gap, 105 at a shorter one), 272 with one visit are read, 680 fit the
readouts. 16 features last (r .995 between visits), 8 change (r between far visits as given). Every checkpoint is read three ways:
  L  how well the features that last are read between people          (R2, 272 people)
  K  how well the features that change are read between people        (R2, the same people)
  C  how much of a person's own change the reading follows           (slope on a noisy measurement of the change, 225 people)
Then F at its stop is compared with S on its way to its own stop, at the same L.

  python toy327.py CASE R WORLDS JOBS OUT.npz
CASE  far    F is trained on far-visit pairs (the real thing)
      fewer  F is trained on same-visit pairs of 60% of the people   (general loss only: the test must find nothing)
      noise  F is trained on same-visit pairs with noise added        (the same)
      twin   F is trained as S, from another start                    (no difference at all)
"""
import sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
torch.set_num_threads(1)
T, ST, SE = 16, 8, 2
N = dict(train=264, val=63, far=120, near=105, held=272, fit=680); STEPS, EVERY, SEEDS = 1500, 75, 3
def world(seed, r, session=.3):
    g = np.random.default_rng([327, seed]); n = sum(N.values()); at, k = {}, 0
    for name, m in N.items(): at[name] = np.arange(k, k + m); k += m
    rr = np.full(n, r); rr[at["near"]] = 1 - .35 * (1 - r)
    trait = g.standard_normal((n, T)); s1 = g.standard_normal((n, ST)); s2 = rr[:, None] * s1 + np.sqrt(1 - rr[:, None]**2) * g.standard_normal((n, ST))
    t2 = .995 * trait + np.sqrt(1 - .995**2) * g.standard_normal((n, T)); amp = np.r_[np.linspace(1.2, .5, T), np.linspace(1.2, .5, ST), np.full(SE, session)]
    Z = [np.c_[trait, s1, g.standard_normal((n, SE))] * amp, np.c_[t2, s2, g.standard_normal((n, SE))] * amp]; D = amp.size + 10; X = {}
    for view in range(2):
        A = g.standard_normal((D, 150)) / np.sqrt(D); B = g.standard_normal((150, 160)) / np.sqrt(150)
        for v in range(2): X[view, v] = (np.tanh(1.5 * np.c_[Z[v], .7 * g.standard_normal((n, 10))] @ A) @ B + .25 * g.standard_normal((n, 160))).astype(np.float32)
    sd = np.concatenate([X[0, 0], X[0, 1]]).std(); u = np.sqrt((1 - r**2) * .5 / 3)  # the measurement's error: a quarter of a measured far change
    y1, y2 = s1 + u * g.standard_normal(s1.shape), s2 + u * g.standard_normal(s1.shape)
    return torch.stack([torch.stack([torch.from_numpy(X[m, v] / sd) for v in range(2)]) for m in range(2)]), np.c_[y1, trait], y2 - y1, at
def net(seed): torch.manual_seed(seed); return nn.Sequential(nn.Linear(160, 160), nn.GELU(), nn.Linear(160, 64))
def nce(a, b, tau=.1):
    a, b = ((z - z.mean(0)) / (z.std(0) + 1e-8) for z in (a, b)); a, b = Fn.normalize(a, dim=1), Fn.normalize(b, dim=1)
    s = a @ b.T / tau; y = torch.arange(len(a)); return (Fn.cross_entropy(s, y) + Fn.cross_entropy(s.T, y)) / 2
def train(X, tr, va, far, seed, noise=0., lr=2e-3):
    e = [net(seed), net(seed)]; opt = torch.optim.AdamW([p for m in e for p in m.parameters()], lr=lr); q = torch.Generator().manual_seed(seed)
    g = np.random.default_rng(seed); gv = np.random.default_rng(seed + 9); sets = [np.random.default_rng(j).choice(len(va), 32, replace=False) for j in range(8)]; codes, losses = [], []
    for step in range(1, STEPS + 1):
        i = tr[g.choice(len(tr), 32, replace=False)]; v = gv.integers(0, 2, 32); w = 1 - v if far else v; i, v, w = (torch.as_tensor(k) for k in (i, v, w)); a, b = X[0][v, i], X[1][w, i]
        if noise: a, b = a + noise * torch.randn(a.shape, generator=q), b + noise * torch.randn(b.shape, generator=q)
        loss = nce(e[0](a), e[1](b)); opt.zero_grad(); loss.backward(); opt.step()
        if step % EVERY == 0:
            with torch.no_grad():
                z = {(m, k): e[m](X[m, k][va]) for m in range(2) for k in range(2)}
                losses.append(np.mean([float(nce(z[0, k][s], z[1, 1 - k if far else k][s])) for s in sets for k in range(2)])); codes.append(np.stack([[e[m](X[m, k]).numpy() for k in range(2)] for m in range(2)]))
    return codes, int(np.argmin(losses))
def ridge(x, y, a=30.):
    mx, my, sx = x.mean(0), y.mean(0), x.std(0) + 1e-8; q = (x - mx) / sx; w = np.linalg.solve(q.T @ q + a * np.eye(q.shape[1]), q.T @ (y - my)); return lambda z: (z - mx) / sx @ w + my
def read(code, Y, dY, at):  # per person: held-out predictions (people x features), predicted change (people x changing features); both scans averaged
    p, d = 0, 0
    for m in range(2):
        f = ridge(code[m, 0][at["fit"]], Y[at["fit"]]); two = np.r_[at["far"], at["near"]]; p = p + f(code[m, 0][at["held"]]) / 2; d = d + (f(code[m, 1][two]) - f(code[m, 0][two]))[:, :ST] / 2
    return p.astype(np.float32), d.astype(np.float32)
def one(seed, case, r, boot=400):
    X, Y, dY, at = world(seed, r); g = np.random.default_rng([1327, seed]); W = lambda n: np.vstack([np.ones(n), g.multinomial(n, np.full(n, 1 / n), boot)]).astype(np.float32)
    wh, wt = W(N["held"]), W(N["far"] + N["near"]); yh = Y[at["held"]].astype(np.float32); t = dY[np.r_[at["far"], at["near"]]].astype(np.float32); out, stops = [], []
    if case in ("fewer", "noise", "twin"): X = X.clone(); X[:, 1, :N["train"] + N["val"]] = X[:, 1, :N["train"] + N["val"]]
    for arm in "SF":
        for s in range(SEEDS):
            tr = at["train"]; tr = tr[: int(.6 * len(tr))] if arm == "F" and case == "fewer" else tr
            codes, stop = train(X, tr, at["val"], arm == "F" and case == "far", 1000 * seed + s + (500 if arm == "F" and case == "twin" else 0), .5 if arm == "F" and case == "noise" else 0.); stops.append(stop); rows = []
            for code in codes:
                p, d = read(code, Y, dY, at); sw = wh.sum(1)[:, None]; my = wh @ yh / sw; r2 = 1 - (wh @ (yh - p)**2) / (wh @ yh**2 - sw * my**2)
                sw = wt.sum(1)[:, None]; cov = wt @ (d * t) / sw - (wt @ d / sw) * (wt @ t / sw); var = wt @ (t * t) / sw - (wt @ t / sw)**2; rows.append(np.stack([r2[:, ST:].mean(1), r2[:, :ST].mean(1), (cov / var).mean(1)]))
            out.append(np.stack(rows))  # checkpoints x (L, K, C) x draws
    return np.stack(out).reshape(2, SEEDS, len(codes), 3, boot + 1), np.array(stops).reshape(2, SEEDS)
if __name__ == "__main__":
    from joblib import Parallel, delayed
    case, r, worlds, jobs, path = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; t0 = time.time()
    R = Parallel(n_jobs=jobs)(delayed(one)(s, case, r) for s in range(worlds)); np.savez_compressed(path, reads=np.stack([a for a, _ in R]).astype(np.float32), stops=np.stack([b for _, b in R]))
    print(f"{case} r {r}: {worlds} worlds, {time.time() - t0:.0f} s", flush=True)
