"""Pilot for the SimCLR two-view stage (made-up scans; no ADNI data): which small head keeps what SimCLR's box averages
hold? Each head maps a box's 128 channel averages to 32 units, one view at a time, and is trained by stage 213's
InfoNCE between the T1-like and FLAIR-like scan of the same person, per box.
    shared    stage 213's head with its CNN replaced by one layer per view; every box shares it, with a box embedding
    linear    one linear map per box and view
    small     one two-layer network per box and view (64 hidden units)
Training: 1,000 people (100 of them held back to stop at the lowest held-back loss), Adam, 64 people and every box per
step. Read on 300 new people: each box's own local size from its T1-side code, kernel ridge fitted on the 1,000.

    python heads.py PAIRS.npz BOX_INFONCE_DIR OUT.json
"""
import json
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, sys.argv[2])
from box_infonce import infonce, top1  # noqa: E402

UNITS, STEPS, EVERY, BATCH = 32, 10000, 100, 64
D = "cuda"


class Shared(nn.Module):
    def __init__(self, k=256, c=128):
        super().__init__()
        self.view = nn.ModuleList([nn.Linear(c, 256), nn.Linear(c, 256)])
        self.embed = nn.Embedding(k, 32)
        self.head = nn.Sequential(nn.Linear(288, 256), nn.GELU(), nn.Linear(256, UNITS))

    def forward(self, x, v):  # x (k, n, c)
        h = nn.functional.gelu(self.view[v](x))
        return self.head(torch.cat([h, self.embed.weight[:, None].expand(-1, x.shape[1], -1)], 2))


class PerBox(nn.Module):
    def __init__(self, hidden, k=256, c=128):
        super().__init__()
        sizes = [c, *([hidden] if hidden else []), UNITS]
        self.w = nn.ParameterList([nn.Parameter(torch.randn(2, k, a, b) / a ** 0.5) for a, b in zip(sizes, sizes[1:])])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(2, k, 1, b)) for b in sizes[1:]])

    def forward(self, x, v):
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b[v].expand(-1, x.shape[1], -1), x, w[v])
            if i + 1 < len(self.w):
                x = nn.functional.gelu(x)
        return x


def train(net, x, fit, held, lr, wd, seed=0):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    g = torch.Generator(D).manual_seed(seed)
    best = (np.inf, 0, None, None)
    curve = []
    for step in range(1, STEPS + 1):
        i = fit[torch.randperm(len(fit), generator=g, device=D)[:BATCH]]
        loss = infonce(net(x[0][:, i], 0), net(x[1][:, i], 1))[0]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        if step % EVERY == 0:
            with torch.no_grad():
                a, b = net(x[0][:, held], 0), net(x[1][:, held], 1)
                h = float(infonce(a, b)[0])
            curve.append(round(h, 4))
            if h < best[0]:
                best = (h, step, {k: v.clone() for k, v in net.state_dict().items()}, float(top1(a, b).mean()))
            if step - best[1] >= 2000:
                break
    net.load_state_dict(best[2])
    return best[0], best[1], best[3], curve


@torch.no_grad()
def read(f, y, tr, te):
    """Kernel ridge per box on the GPU: f (k, n, p), y (k, n); R2 on te, settings by 3 folds of tr."""
    out = []
    folds = [tr[i::3] for i in range(3)]
    for b in range(len(f)):
        m, s = f[b][tr].mean(0), f[b][tr].std(0) + 1e-8
        z, t = ((f[b] - m) / s).double(), ((y[b] - y[b][tr].mean()) / y[b][tr].std()).double()
        d2 = torch.cdist(z, z) ** 2
        best = (-np.inf, None)
        for gam in (0.0003, 0.001, 0.003, 0.01):
            k = torch.exp(-gam * d2)
            for al in (0.003, 0.03, 0.3, 3.0, 30.0):
                sc = 0.0
                for i in range(3):
                    v = folds[i]
                    u = torch.cat([folds[j] for j in range(3) if j != i])
                    p = k[v][:, u] @ torch.linalg.solve(k[u][:, u] + al * torch.eye(len(u), device=D, dtype=torch.float64), t[u])
                    sc += 1 - float(((t[v] - p) ** 2).mean() / t[v].var())
                if sc > best[0]:
                    best = (sc, (k, al))
        k, al = best[1]
        p = k[te][:, tr] @ torch.linalg.solve(k[tr][:, tr] + al * torch.eye(len(tr), device=D, dtype=torch.float64), t[tr])
        out.append(1 - float(((t[te] - p) ** 2).mean() / t[te].var()))
    return np.array(out)


def pcs(x, tr, k):
    c = x - x[:, tr].mean(1, keepdim=True)
    return torch.stack([a @ torch.linalg.eigh((a[tr].T @ a[tr]).double())[1][:, -k:].float() for a in c])


def main(path, _, out):
    t0 = time.time()
    f = np.load(path)
    people = len(f["sizes"])
    tr, te = torch.arange(people - 300, device=D), torch.arange(people - 300, people, device=D)
    fit, held = tr[100:], tr[:100]
    raw = [torch.from_numpy(f[v].astype(np.float32)).to(D).permute(1, 0, 2) for v in ("t1", "flair")]
    x = [(a - a[:, fit].mean(1, keepdim=True)) / (a[:, fit].std(1, keepdim=True) + 1e-6) for a in raw]
    y = torch.from_numpy(f["sizes"]).to(D).T
    pick = torch.arange(0, 256, 4, device=D).tolist() + [214, 121]
    rep = {}

    def say(name, code, extra=""):
        r = read(code[pick], y[pick], tr, te)
        rep[name] = {"mean": float(r.mean()), "median": float(np.median(r)), "box 214": float(r[-2]), "box 28": float(r[pick.index(28)]), "box 121": float(r[-1])}
        print(f"{name:34s} mean {r.mean():.3f}, median {np.median(r):.3f}, box 214 {r[-2]:.3f}, 28 {r[pick.index(28)]:.3f}, 121 {r[-1]:.3f}  {extra} ({time.time() - t0:.0f} s)", flush=True)

    for v, n in ((0, "T1"), (1, "FLAIR")):
        for k in (32, 64):
            say(f"{n} features, {k} components", pcs(raw[v], tr, k))
    for name, make, lr, wd in (("shared 1e-4", Shared, 1e-4, 0.0), ("shared 1e-3", Shared, 1e-3, 0.0), ("shared 1e-3 decay .1", Shared, 1e-3, 0.1),
                               ("linear 1e-3", lambda: PerBox(0), 1e-3, 0.0), ("linear 1e-3 decay .1", lambda: PerBox(0), 1e-3, 0.1),
                               ("small 1e-3", lambda: PerBox(64), 1e-3, 0.0), ("small 1e-3 decay .1", lambda: PerBox(64), 1e-3, 0.1)):
        torch.manual_seed(0)
        net = make().to(D)
        with torch.no_grad():
            before = net(x[0], 0)
        if "decay" not in name and "1e-4" not in name:
            say(f"{name.split()[0]} untrained, T1 side", before)
        h, step, t, curve = train(net, x, fit, held, lr, wd)
        with torch.no_grad():
            say(f"{name}, T1 side", net(x[0], 0), f"held-back loss {h:.3f} at step {step}, top-1 {t:.2f}")
            if "decay" in name:
                say(f"{name}, FLAIR side", net(x[1], 1))
        rep[f"{name}, T1 side"].update(held_loss=h, step=step, top1=t, curve=curve)
    json.dump(rep, open(out, "w"), indent=1)
    print("heads DONE")


main(*sys.argv[1:4])
