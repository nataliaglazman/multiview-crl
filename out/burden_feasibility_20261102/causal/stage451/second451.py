"""Stage 451, second program, from RULES.md: own training of the network match, seeds 11, 12, 13; scored by really drawing 2,000 studies.
Shares with the first program: the loader, the split into fifths (stage 449's way of drawing it). Everything else is written again.   python second451.py [made-up]"""
import math, sys
import numpy as np, torch
import torch.nn.functional as nf
import go451
sys.path.insert(0, str(go451.H.parent / "stage449"))
from second449 import outcome, tuned

def forward(w, x, drop=None):
    h = nf.gelu(x @ w[0] + w[1])
    if drop is not None: h = h * (torch.rand(h.shape, generator=drop) >= .2) / .8
    z = h @ w[2] + w[3]; return z / z.norm(dim=1, keepdim=True)

def clip_loss(a, b):
    s = a @ b.T * 10; own = s.diagonal(); return .5 * ((s.logsumexp(1) - own).mean() + (s.logsumexp(0) - own).mean())

def train(early, late, separate, seed):
    g = torch.Generator().manual_seed(seed); early, late = torch.from_numpy(early).float(), torch.from_numpy(late).float(); n, d = early.shape
    order = torch.randperm(n, generator=g); out, use = order[:n // 10], order[n // 10:]
    u = lambda i, o: (torch.rand(i, o, generator=g) * 2 - 1) / math.sqrt(i); b = lambda i, o: (torch.rand(o, generator=g) * 2 - 1) / math.sqrt(i)  # PyTorch's usual start
    w = [u(d, 256), b(d, 256), u(256, 64), b(256, 64)]; w1 = [x.clone().requires_grad_() for x in w]; w2 = [x.clone().requires_grad_() for x in w] if separate else w1
    allw = w1 + (w2 if separate else []); opt = torch.optim.AdamW(allw, lr=.001, weight_decay=.01); best = math.inf
    for step in range(601):
        if step % 50 == 0:
            with torch.no_grad(): now = clip_loss(forward(w1, early[out]), forward(w2, late[out])).item()
            if now < best: best, kept = now, ([x.detach().clone() for x in w1], [x.detach().clone() for x in w2])
        if step == 600: break
        i = use[torch.randperm(len(use), generator=g)[:256]]; opt.zero_grad(); clip_loss(forward(w1, early[i], g), forward(w2, late[i], g)).backward(); opt.step()
    return [lambda x, k=k: forward(k, torch.from_numpy(x).float()).double().numpy() for k in kept]

def main(F1, F2, Y1, Y2):
    k, y1, y2 = outcome(Y1, Y2); F1, F2 = F1[k], F2[k]; n = len(y1); fifth = np.random.default_rng(0).permutation(n) % 5; ways = {"as it is": np.empty((2, n))}
    for sep in (False, True):
        for s in (11, 12, 13): ways[sep, s] = np.empty((2, n))
    for f in range(5):
        o, t = fifth != f, fifth == f; m, sd = F1[o].mean(0), F1[o].std(0); A, B = (F1 - m) / sd, (F2 - m) / sd
        r = tuned(A[o], y1[o]); ways["as it is"][0, t], ways["as it is"][1, t] = r(A[t]), r(B[t])
        for sep in (False, True):
            for s in (11, 12, 13):
                e, l = train(A[o], B[o], sep, 1000 * s + f); z = e(A[o]); c, w = z.mean(0), z.std(0); r = tuned((z - c) / w, y1[o])
                ways[sep, s][0, t], ways[sep, s][1, t] = r((e(A[t]) - c) / w), r((l(B[t]) - c) / w)
    S = ways["as it is"][0]; p = .1 + .8 / (1 + np.exp(-2 * (S - S.mean()) / S.std())); g = np.random.default_rng(451); tot = {a: np.zeros(2) for a in ("raw", *ways)}
    for _ in range(2000):
        late = g.random(n) < p
        for a in tot:
            m1, m2 = ways[a] if a in ways else (0, 0); base = (y1 - m1)[~late].mean(); tot[a] += (y2 - m2)[late].mean() - base, (y1 - m1)[late].mean() - base
    truth = tot["raw"][0] - tot["raw"][1]; res = {a: (100 * (v[0] - v[1]) / truth, 100 * v[1] / tot["raw"][1]) for a, v in tot.items()}
    print(f"second program, {n} people, true change {truth / 2000:.3f}; as it is: kept {res['as it is'][0]:.1f}%, left {res['as it is'][1]:.1f}%")
    for sep, name in ((False, "one encoder for both visits"), (True, "one encoder per visit")):
        q = np.array([res[sep, s] for s in (11, 12, 13)]); print(f"   MATCH, {name}: kept {q[:, 0].mean():.1f}% {q[:, 0].round(1).tolist()}, left {q[:, 1].mean():.1f}% {q[:, 1].round(1).tolist()}")

if __name__ == "__main__":
    torch.set_num_threads(4)
    d = go451.arrays(); main(*(d[k] for k in ("F1", "F2", "Y1", "Y2")))
