"""Design check for stage 503 (straight lines only, group numbers only): the other scan's fine detail in blends of two people."""
import sys, json, time
import numpy as np, torch
W = "/home/ng24/projects/multiview-crl/.claude/worktrees/stage482-biomarker-graphs/out/burden_feasibility_20261102/causal"
M = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal"
sys.path[:0] = [W + "/stage495", M + "/stage418/l9", M + "/stage418"]
import new495 as N
import fly418 as Y
t0 = time.time()
got = N.scans()
scans, train = got[0], got[1]
n0 = int(train)
# 400 training people and 200 new ones are enough for a design check
pick = np.r_[np.linspace(0, n0 - 1, 400).astype(int), n0 + np.linspace(0, len(scans[0]) - n0 - 1, 200).astype(int)]
scans = [np.stack([np.asarray(x[i], np.float32) for i in pick]) for x in scans]
n = 400
print("read", round(time.time() - t0), "s", flush=True)
print("people", len(scans[0]), "training", n, scans[0].shape, flush=True)
dev = "cuda"
fly = []
def maps_of(v):
    """A Fly whose averages, spreads and matrix are learned here from the training people."""
    x = scans[v]
    brain = np.flatnonzero((x[:n].reshape(n, -1) != 0).mean(0) >= .5)
    d = dict(kind="local", shape=np.array(x.shape[1:]), brain=brain, matrix=np.zeros((1, 1)), middle=np.zeros(1), mean=np.zeros(1), sd=np.ones(1), average=np.zeros(1), spread=np.ones(1))
    f = Y.Fly(d).to(dev)
    raw = lambda y: torch.cat([f.maps(torch.as_tensor(p).to(dev)) for p in torch.as_tensor(y).split(16)])
    with torch.no_grad():
        a = raw(x[:n])
        mean, sd = a.mean(0), a.std(0, unbiased=False)
        sd = torch.maximum(sd, torch.quantile(sd[torch.randperm(len(sd), device=dev)[:200000]], .05))
        z = ((a - mean) / sd).clamp(-5, 5); del a
        mid = z.mean(0); z -= mid
        lam, u = torch.linalg.eigh((z @ z.T).double())
        lam, u = lam.flip(0)[:256], u.flip(1)[:, :256]
        vec = (z.T @ (u / lam.sqrt()).float())
        num = z @ vec
        m0, s0 = num.mean(0), num.std(0, unbiased=False); del z
    def say(y):
        with torch.no_grad():
            return torch.cat([((((f.maps(p.to(dev)) - mean) / sd).clamp(-5, 5) - mid) @ vec - m0) / s0 for p in torch.as_tensor(y).split(16)])
    return say
say = [maps_of(v) for v in range(2)]
own = [say[v](scans[v]) for v in range(2)]
print("detail done", round(time.time() - t0), "s", flush=True)
def ridge(x, y, a):
    x0, y0 = x.mean(0), y.mean(0); xc = (x - x0).double()
    w = torch.linalg.solve(xc.T @ xc + a * torch.eye(x.shape[1], device=dev, dtype=torch.double), xc.T @ (y - y0).double())
    return lambda q: ((q - x0).double() @ w + y0).float()
r2 = lambda t, g: 1 - float(((t - g) ** 2).sum() / ((t - t.mean(0)) ** 2).sum())
# the general line, T1's detail to FLAIR's and back, fitted on normal scans of training people
best = {}
for v in range(2):
    a, b = own[v], own[1 - v]
    cut = n * 4 // 5
    score = {p: r2(b[cut:n], ridge(a[:cut], b[:cut], p)(a[cut:n])) for p in (30, 100, 300, 1000, 3000)}
    p = max(score, key=score.get); best[v] = ridge(a[:n], b[:n], p)
    print(("T1 to FLAIR", "FLAIR to T1")[v], "general line on normal scans: training", round(r2(b[:n], best[v](a[:n])), 3), "new people", round(r2(b[n:], best[v](a[n:])), 3), flush=True)
rng = np.random.default_rng(0)
near = {}
for name, lo, hi in (("training people", 0, n), ("new people", n, len(scans[0]))):
    z = torch.cat([own[0][lo:hi], own[1][lo:hi]], 1); far = torch.cdist(z, z); far.fill_diagonal_(1e9)
    near[name] = lo + far.topk(31, largest=False).indices.cpu().numpy()
for name, lo, hi in (("training people", 0, n), ("new people", n, len(scans[0]))):
    i = rng.choice(np.arange(lo, hi), 160, replace=False)
    for kind in ("any two", "look-alikes"):
        j = np.array([rng.choice(np.setdiff1d(np.arange(lo, hi), [k])) if kind == "any two" else rng.choice(near[name][k - lo]) for k in i])
        for lam in (.5, .7, .9):
            mix = [torch.from_numpy(lam * scans[v][i] + (1 - lam) * scans[v][j]) for v in range(2)]
            told = [say[v](mix[v]) for v in range(2)]
            line = f"{name}, {kind}, {lam}:"
            for v in range(2):
                recall = lam * own[1 - v][i] + (1 - lam) * own[1 - v][j]          # the same blend of the two people's answers
                real = told[1 - v] - told[1 - v].mean(0)                           # the answer of the blended scan itself
                # how well the stored answers of both people give it (one free scale), and what the general line gives for either kind of answer
                q = recall - recall.mean(0); c = float((q * real).sum() / (q * q).sum())
                g = best[v](told[v]); g = g - g.mean(0)
                s1, s2 = float((g * real).sum() / (g * g).sum()), float((g * q).sum() / (g * g).sum())
                line += f" {('T1 asked', 'FLAIR asked')[v]}: recalled {r2(real, c * q):.2f}; rule gives blend's own answer {r2(real, s1 * g):.2f}, blend of answers {r2(q, s2 * g):.2f}; shift {float((told[1 - v].mean(0) ** 2).mean() ** .5):.2f};"
            print(line, flush=True)
print("DONE", round(time.time() - t0), "s")
