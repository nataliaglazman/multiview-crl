"""The linear head on made-up features: its loss against stage 213's, and what it keeps of content only T1 shows."""
import sys, time
sys.path.insert(0, sys.argv[1])
import test_score256 as T
import numpy as np, torch
from box_infonce import infonce, top1
H, K, G, Z = T.H, T.K, T.G, T.Z
g = torch.Generator().manual_seed(0)
a, b = (torch.randn(5, 64, 32, generator=g) for _ in range(2))
b = b + 0.7 * a
a.requires_grad_(); l1, r1 = H.match(a, b); g1, = torch.autograd.grad(l1, a); l2 = infonce(a, b)[0]; g2, = torch.autograd.grad(l2, a)
print("loss", float(l1), float(l2), "gradient gap", float((g1 - g2).abs().max()), "of", float(g2.abs().max()), "match rate gap", float((r1 - top1(a, b)).abs().max()), flush=True)

def world(shared, t1only, noise, people=1200, boxes=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    d = lambda *s: torch.randn(s, generator=g)
    both, own = d(boxes, people, shared), d(boxes, people, t1only)
    x = torch.stack([both @ d(boxes, shared, 128) + own @ d(boxes, t1only, 128), both @ d(boxes, shared, 128) + d(boxes, people, t1only) @ d(boxes, t1only, 128)])
    return x + noise * d(*x.shape), both, own

fold = np.arange(0, 1000, 5); rest = np.setdiff1d(np.arange(1200), fold)
def kern(f, y):
    f = G.standardized(f.astype(np.float64)); p, _ = K.grid_fit(f[rest], y[rest], f[fold])
    return float((1 - ((y[fold] - p) ** 2).mean(0) / y[fold].var(0)).mean())
for shared, t1only, noise in ((4, 4, 1.0), (8, 4, 1.0), (16, 4, 1.0), (30, 4, 1.0), (30, 4, 3.0)):
    x, both, own = world(shared, t1only, noise)
    t0 = time.time()
    codes, _, rec = H.crossfit(x, [fold], 42, "cuda")[0]
    un = H.untrained(x, rest, 0)
    r = {k: [np.mean([kern(c[b], l[b].numpy().astype(float)) for b in range(2)]) for l in (both, own)] for k, c in (("input", np.stack([Z.components(x[0, b].numpy(), x[0, b].numpy())[0] for b in range(2)])), ("trained", codes[0]), ("untrained", un[0]))}
    print(f"{shared} shared, {t1only} T1 only, noise {noise}: loss {rec['loss']:.2f} best at {rec['step']}, match {rec['top1']:.2f}; " + "; ".join(f"{k}: shared {v[0]:.2f}, T1 only {v[1]:.2f}" for k, v in r.items()) + f" ({time.time()-t0:.0f} s)", flush=True)
print("DONE")
