"""Stage 412, made-up test of the design (no real data): 256 boxes x 64 channels, 1,121 training and 431 new people, T1 and FLAIR. python sim412.py WORLD SHARED SEED [WIDTHS]
Each box shows `shared` patterns in both scans and 6 more in each scan alone. 120 made-up measures depend on both kinds. Two networks differ by world:
  32 further patterns, two for each of 16 regions of 16 boxes, carry half of what the measures depend on. The second network shows them faintly in both scans.
  shared   the first shows them clearly in T1 and FLAIR      t1own  clearly in T1 only (faintly in FLAIR)      none  no more than the second
Layers: stage 256's (heads256.train), stopped on a tenth of the training people. Reader: ridge on standardised columns, fitted on 710 training people, scored on 272 new ones."""
import json, sys
import numpy as np
import torch

sys.path.insert(0, "../stage256")
import heads256 as H

world, k, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
widths = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "2,8,32").split(",")]
dev = "cuda" if torch.cuda.is_available() else "cpu"
B, C, N, TR, OWN = 256, 64, 1552, 1121, 6
g = torch.Generator(dev).manual_seed(1000 * seed + 17)
rn = lambda *s: torch.randn(*s, generator=g, device=dev)
glob = rn(N, 12)  # what the whole brain shares: size, age and so on
mixb = lambda n: (.5 * torch.einsum("np,bpk->bnk", glob, rn(B, 12, n)) / 12**.5 + (1 - .25) ** .5 * rn(B, N, n))
S, T, F = mixb(k), mixb(OWN), mixb(OWN)
M = 120
EB = rn(16, N, 2).repeat_interleave(16, 0)  # (boxes, people, 2)
CLEAR, FAINT = .5, .1
wS, wT = (torch.zeros(B, n, M, device=dev) for n in (k, OWN))
for j in range(M):  # each measure lives in three boxes: shared patterns and T1's own count alike
    for b in torch.randperm(B, generator=g, device=dev)[:3].tolist():
        wS[b, :, j], wT[b, :, j] = rn(k) / k**.5, rn(OWN) / OWN**.5
y = torch.einsum("bnk,bkm->nm", S, wS) + torch.einsum("bnk,bkm->nm", T, wT)
ye = torch.zeros(N, M, device=dev)
for j in range(M): ye[:, j] = EB[(j % 16) * 16] @ rn(2)
y = (y - y.mean(0)) / y.std(0) + (ye - ye.mean(0)) / ye.std(0)
y = (y - y.mean(0)) / y.std(0)
y = .8 * y + .6 * rn(N, M)
def net(i):
    s = torch.full((B, k), .5, device=dev); t = torch.full((B, OWN), .5, device=dev)
    e = [CLEAR if i == 0 and world in ("shared", "t1own") else FAINT, CLEAR if i == 0 and world == "shared" else FAINT]
    x = []
    for v, own in ((0, T), (1, F)):
        o = t if v == 0 else torch.full((B, OWN), .5, device=dev)
        x.append(torch.einsum("bnk,bk,bkc->bnc", S, s, rn(B, k, C)) + torch.einsum("bnk,bk,bkc->bnc", own, o, rn(B, OWN, C)) + e[v] * torch.einsum("bnk,bkc->bnc", EB, rn(B, 2, C)) + 1.5 * rn(B, N, C))
    return torch.stack(x)
def std(z, tr): return (z - z[tr].mean(0)) / (z[tr].std(0) + 1e-6)
fit, new = torch.arange(710, device=dev), torch.arange(TR, TR + 272, device=dev)
def ridge(cols, target, fit, new):
    z = torch.cat([std(c.double(), fit) for c in cols], 1); K = z @ z.T / z.shape[1]
    t = target.double(); t = t - t[fit].mean(0); s, u = torch.linalg.eigh(K[fit][:, fit]); on = s > s[-1] * 1e-9; s, u = s[on], u[:, on]; ut = u.T @ t[fit]; best = None
    for lam in torch.logspace(-4, 3, 15).tolist():
        h = (u**2) @ (s / (s + lam)) + 1 / len(fit); r = t[fit] - u @ ((s / (s + lam))[:, None] * ut); e = ((r / (1 - h).clamp(min=1e-8)[:, None])**2).sum()
        if best is None or e < best[0]: best = (e, u @ ((1 / (s + lam))[:, None] * ut))
    p = K[new][:, fit] @ best[1]; r = t[new]
    return 1 - ((r - p)**2).sum(0) / ((r - r.mean(0))**2).sum(0), 1 - ((r - p)**2).sum() / (r**2).sum()
def squeeze(x, n):
    out = []
    for v in (0, 1):
        z = std(x[v].permute(1, 0, 2).reshape(N, -1).double(), torch.arange(TR, device=dev)); lam, vec = torch.linalg.eigh(z[:TR] @ z[:TR].T)
        lam, vec = lam.flip(0)[:n], vec.flip(1)[:, :n]
        from scipy.linalg import hadamard
        out.append(z @ (z[:TR].T @ vec) / lam.sqrt() @ torch.as_tensor(hadamard(n) / n**.5, device=dev))
    return out
own_share = lambda cols, v: None
r = np.random.default_rng(seed); p = r.permutation(TR); held, tfit = np.sort(p[:112]), np.sort(p[112:])
out = {"world": world, "shared": k, "seed": seed}
for i, name in enumerate(("first", "second")):
    x = net(i); flat = lambda z: [z[v].permute(1, 0, 2).reshape(N, -1) for v in (0, 1)]
    codes = {"uncut": flat(x), "squeeze 512": squeeze(x, 512)}
    for w in widths:
        H.UNITS = w
        c, _, rec = H.train(x, tfit, held, seed, dev)
        codes[f"layer {w}"] = flat(torch.from_numpy(c).to(dev)); zz = torch.from_numpy(c).to(dev)
        out[f"{name}; layer {w}; match in 64 fitted, 64 held back, 64 new people"] = [round(H.match(zz[0][:, q], zz[1][:, q])[1].mean().item(), 3) for q in (tfit[:64], held[:64], np.arange(TR, TR + 64))]; out[f"{name}; layer {w}; training"] = [rec["step"], round(rec["loss"], 3), round(rec["top1"], 3)]
        if w == widths[0]: codes[f"untrained layer {w}"] = flat(torch.from_numpy(H.untrained(x, tfit, seed, dev)).to(dev))
    truth = {0: torch.cat([torch.cat([S[b] for b in range(B)], 1)], 1), "T": torch.cat([T[b] for b in range(B)], 1)}
    full = codes["uncut"]
    for c, z in codes.items():
        read = [ridge(q, y, fit, new)[0].mean().item() for q in (z, z[:1], z[1:])]
        tr, nw = torch.arange(TR, device=dev), torch.arange(TR, N, device=dev)
        same = np.mean([ridge([z[1 - v]], std(z[v], tr), tr, nw)[1].item() for v in (0, 1)])
        by_uncut = np.mean([ridge([full[1 - v]], std(z[v], tr), tr, nw)[1].item() for v in (0, 1)])
        # truth, box by box with the box's own true patterns: how much of the code's variance is shared patterns, how much one scan's own
        t = []
        if z[0].shape[1] % B == 0:
            for v, O in ((0, T), (1, F)):
                q = std(z[v], tr).reshape(N, B, -1).permute(1, 0, 2).double()
                for P in ((torch.cat([S, EB], 2), O) if world != "t1own" else (S, torch.cat([O, EB], 2))):
                    P = P.double(); P = P - P.mean(1, keepdim=True); beta = torch.linalg.lstsq(P, q).solution
                    t.append(((P @ beta)**2).sum().item() / (q**2).sum().item())
        out[f"{name}; {c}"] = {"both": read[0], "T1": read[1], "FLAIR": read[2], "other scan, same code": same, "other scan, uncut": by_uncut, "true shared": np.mean(t[::2]) if t else None, "true own": np.mean(t[1::2]) if t else None}
print(json.dumps(out))
