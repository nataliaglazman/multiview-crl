"""Made-up data, no images (stage 321): at which size of change between two visits does a code trained on far-visit pairs
(F: T1 of one visit, FLAIR of the other) stop holding what changes, and does same-visit training (S) keep it?

The seven factors are the main bank's own (its 2,000 training and 1,000 test people, its causal links). Left-right
asymmetry and sulcal width, the two factors that cause nothing else, get a second value whose own part correlates r with
the first; the other five stay. Each view sees noisy readings of the factors (noise set so that a perfect code would read
each own part about as well as the paper's 10-unit codes do) and ten nuisance values of its own, through a fixed curved map.
The training copies the recipe: InfoNCE at temperature .1 on batch-standardized cosines, the prediction term with its
momentum copy and whitening, batches of a person and its 31 nearest in the current code rebuilt every 500 steps, 10 units.
Every (size, arm, seed) is its own network; all train side by side on the GPU.

  SIZES=".95 .8 .5 0" BEND=1.5 TAG=name python toy321.py WORLD [STEPS] [SEEDS] [PREDICTION WEIGHT] [UNITS]
from the repository root, with PYTHONPATH as in HANDOFF.md section 3 (bank.py holds the causal model).
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as Fn
D = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(D))
import bank as B
WORLD = int(sys.argv[1]); STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 6000; SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
PREDICT = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; UNITS = int(sys.argv[5]) if len(sys.argv) > 5 else 10
SIZES = [float(r) for r in os.environ.get("SIZES", ".95 .9 .8 .7 .6 .5 .4 .3 .2 .1 0").split()]; CELLS = [("S", SIZES[0]), ("S", SIZES[-1])] + [("F", r) for r in SIZES]
BEND = float(os.environ.get("BEND", 1.5)); TAG = os.environ.get("TAG", "")  # how curved each view's map is; a name for the output
NAMES = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]; COLS = [0, 1, 2, 5, 6, 7, 8]; CHANGED = [5, 6]
CEIL = np.array([.985, .88, .68, .87, .93, .94, .84])  # own part's R2 for a perfect code, a little over the paper's codes
dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(0); g = np.random.default_rng([321, WORLD])
scm = B.causal_scm(42); leaky = lambda s: np.where(s > 0, s, .2 * s)
def own_of(z):  # own parts, in their own SD
    o = z.astype(np.float64).copy()
    for d in COLS:
        if scm["parents"][d]: o[:, d] = (z[:, d] - leaky(z[:, scm["parents"][d]] @ scm["weights"][d].numpy())) / .4
    return o[:, COLS]
ztr, zte = (np.load(D / f"bank_causal_nofield_fixedpos/{s}_zc.npy").astype(np.float64) for s in ("train", "test"))
own_te = own_of(zte); assert abs(own_te.std(0) - 1).max() < .12, own_te.std(0)
e = g.standard_normal((len(ztr), 2))  # the same new values at every size
def visit2(r):
    z = ztr.copy(); own = own_of(ztr); new = r * own[:, CHANGED] + np.sqrt(1 - r * r) * e
    z[:, 7] = new[:, 0]; z[:, 8] = ztr[:, 8] + .4 * (new[:, 1] - own[:, 6]); return z
mu, sd = ztr[:, COLS].mean(0), ztr[:, COLS].std(0); own_sd = np.array([1, .4, .4, .4, .4, 1, .4]) / sd
noise = own_sd * np.sqrt((1 - CEIL) / CEIL)
maps = [(g.standard_normal((17, 96)) / np.sqrt(17) * BEND, g.standard_normal((96, 128)) / np.sqrt(96)) for _ in range(2)]
def see(z, view):
    y = (z[:, COLS] - mu) / sd + noise * g.standard_normal((len(z), 7)); A, C = maps[view]
    return (np.tanh(np.c_[y, g.standard_normal((len(z), 10))] @ A) @ C).astype(np.float32)
v1 = [see(ztr, v) for v in range(2)]; zv2 = {r: visit2(r) for r in SIZES}; state = g.bit_generator.state; v2 = {}
for r in SIZES: g.bit_generator.state = state; v2[r] = [see(zv2[r], v) for v in range(2)]  # same style and noise at every size
xte = torch.tensor(np.stack([see(zte, v) for v in range(2)]), device=dev)
X = torch.tensor(np.stack([np.stack([np.stack(v1), np.stack(v2[r])]) for _, r in CELLS]), device=dev)  # cell, visit, view, person, 128
M = len(CELLS) * SEEDS; cell = torch.arange(len(CELLS), device=dev).repeat_interleave(SEEDS); far = torch.tensor([a == "F" for a, _ in CELLS], device=dev)[cell]
def start(shape, gain=1.):  # the same first weights for a seed in every cell
    w = torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(1000 * s + sum(shape))) * gain / shape[-2] ** .5 for s in range(SEEDS)])
    return w.repeat(len(CELLS), *[1] * len(shape)).to(dev).requires_grad_()
P = dict(w1=start((2, 128, 128), 1.4), b1=torch.zeros(M, 2, 1, 128, device=dev, requires_grad=True), w2=start((2, 128, 64), 1.4), b2=torch.zeros(M, 2, 1, 64, device=dev, requires_grad=True),
         w3=start((64, 100), 1.4), b3=torch.zeros(M, 1, 100, device=dev, requires_grad=True), w4=start((100, UNITS)), d=start((2, UNITS, 64), .1), db=torch.zeros(M, 2, 1, 64, device=dev, requires_grad=True))
copy = {k: P[k].detach().clone() for k in ("w1", "b1", "w2", "b2")}; run_m = torch.zeros(M, 2, 1, 64, device=dev); run_v = torch.ones(M, 2, 1, 64, device=dev)
feat = lambda x, q: Fn.gelu(Fn.gelu(x @ q["w1"] + q["b1"]) @ q["w2"] + q["b2"])  # (M, view, n, 64)
head = lambda h: Fn.leaky_relu(h @ P["w3"][:, None] + P["b3"][:, None]) @ P["w4"][:, None]
opt = torch.optim.AdamW(P.values(), lr=1e-3); rows = torch.arange(M, device=dev)
@torch.no_grad()
def codes(x): return head((feat(x, P) - run_m) / (run_v + 1e-5).sqrt())  # as exported: running statistics
@torch.no_grad()
def whitening():
    h = torch.cat([feat(X[cell, v], copy) for v in range(2)], 2); m = h.mean(2, keepdim=True); s = h.std(2, keepdim=True) + 1e-6; z = (h - m) / s
    val, vec = torch.linalg.eigh((z.transpose(2, 3) @ z / z.shape[2]).double().cpu()); return m, s, ((vec * (val.clamp_min(0) + .1).rsqrt()[..., None, :]) @ vec.transpose(2, 3)).float().to(dev)
@torch.no_grad()
def lists():
    c = codes(X[cell, 0]); c = torch.cat([c[:, 0], c[:, 1]], -1); c = (c - c.mean(1, keepdim=True)) / (c.std(1, keepdim=True) + 1e-8)
    return torch.stack([torch.cdist(c[m], c[m]).topk(32, largest=False).indices for m in range(M)])
std = lambda c: (c - c.mean(2, keepdim=True)) / (c.std(2, keepdim=True, unbiased=False) + 1e-8)
gen = torch.Generator(device=dev).manual_seed(WORLD); T0 = time.time(); y = torch.arange(32, device=dev).repeat(M)
for step in range(1, STEPS + 1):
    if (step - 1) % 500 == 0: near = lists()
    if (step - 1) % 250 == 0: wm, ws, wh = whitening()
    a = torch.randint(0, 2000, (SEEDS,), generator=gen, device=dev).repeat(len(CELLS)); i = near[rows, a]
    v = torch.randint(0, 2, (SEEDS, 32), generator=gen, device=dev).repeat(len(CELLS), 1); w = torch.where(far[:, None], 1 - v, v)
    clean = torch.stack([X[cell[:, None], v, 0, i], X[cell[:, None], w, 1, i]], 1); x = clean + .15 * torch.randn_like(clean)
    h = feat(x, P); m, s = h.mean(2, keepdim=True), h.var(2, keepdim=True, unbiased=False); c = std(head((h - m) / (s + 1e-5).sqrt()))
    with torch.no_grad(): run_m.lerp_(m, .1); run_v.lerp_(s, .1); t = (feat(clean, copy) - wm) / ws @ wh
    u = Fn.normalize(c, dim=-1); L = u[:, 0] @ u[:, 1].transpose(1, 2) / .1
    loss = (Fn.cross_entropy(L.reshape(-1, 32), y, reduction="none") + Fn.cross_entropy(L.transpose(1, 2).reshape(-1, 32), y, reduction="none")).view(M, 32).mean(1) / 2
    pred = c @ P["d"] + P["db"]; total = loss.sum() + PREDICT * ((pred - t.flip(1)) ** 2).mean((1, 2, 3)).sum()
    opt.zero_grad(set_to_none=True); total.backward(); opt.step()
    with torch.no_grad():
        for k in copy: copy[k].lerp_(P[k], .004)
fit_s = time.time() - T0
own = torch.tensor((own_te - own_te.mean(0)) / own_te.std(0), device=dev, dtype=torch.float32); order = np.random.default_rng(0).permutation(1000); folds = np.array_split(order, 5)
@torch.no_grad()
def read(c):  # kernel ridge on part of the paper's grid (single precision), five folds: each own part's R2
    c = (c - c.mean(0)) / c.std(0); d2 = torch.cdist(c, c) ** 2; out = torch.zeros(8, 1000, 7, device=dev); K = torch.stack([torch.exp(-q * d2) for q in (.01, .03, .1, .3)])
    for f in folds:
        te = torch.as_tensor(f, device=dev); tr = torch.as_tensor(np.setdiff1d(order, f), device=dev); my = own[tr].mean(0); eye = torch.eye(len(tr), device=dev); Ktt = K[:, tr][:, :, tr]
        for j, al in enumerate((3e-2, .3)): out[j * 4:j * 4 + 4, te] = K[:, te][:, :, tr] @ torch.cholesky_solve((own[tr] - my).expand(4, -1, -1), torch.linalg.cholesky(Ktt + al * eye)) + my
    r2 = 1 - ((out - own) ** 2).mean(1); return r2[r2.mean(1).argmax()].cpu().numpy()
C = codes(xte.expand(M, -1, -1, -1)); R = np.array([[read(C[m, v]) for v in range(2)] for m in range(M)]).reshape(len(CELLS), SEEDS, 2, 7)
print(f"world {WORLD}, {STEPS} steps, {SEEDS} seeds a cell, prediction weight {PREDICT}, {UNITS} units: training {fit_s:.0f} s, all {time.time() - T0:.0f} s")
print("own part's R2, lower of the two views, mean over seeds (sd)   " + "  ".join(f"{n[:9]:>9s}" for n in NAMES))
for (a, r), q in zip(CELLS, R): print(f"   {a}  correlation between visits {r:4.2f}                          " + "  ".join(f"{m:.2f}({s:.2f})" for m, s in zip(q.min(1).mean(0), q.min(1).std(0, ddof=1))))
json.dump({"world": WORLD, "steps": STEPS, "predict": PREDICT, "units": UNITS, "cells": CELLS, "names": NAMES, "r2": R.tolist()}, open(Path(__file__).parent / f"toy321_w{WORLD}_p{PREDICT:g}_u{UNITS}{TAG}.json", "w"))
