"""Stage 271, before its rules (19 Dec): why the toy's heads leak. Made-up data only (noise271's toy model), no bank
input. For each variant: the InfoNCE on the fitting subjects and on fresh subjects, and the leak (the largest read of a
one-region factor's r target from either side's T1-view code, median over pairs) and completeness (the smallest w read
over the shared factors, median over pairs) at checkpoints.

    python toy_diag.py OUT_JSON [--jobs 12]
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core271 as K  # noqa: E402
import heads271 as H  # noqa: E402
import noise271 as N  # noqa: E402


def loss_on(model, inputs, pair_list, device, seed=0):
    names = sorted({c for p in pair_list for c in p})
    idx = {c: k for k, c in enumerate(names)}
    x_all = torch.from_numpy(np.stack([inputs[c] for c in names]).astype(np.float32)).to(device)
    n = x_all.shape[2]
    ai = torch.tensor([idx[i] for i, _ in pair_list], device=device)
    bi = torch.tensor([idx[j] for _, j in pair_list], device=device)
    g = torch.Generator(device=device).manual_seed(seed)
    v = torch.randint(0, 2, (len(pair_list), n), generator=g, device=device)
    ar = torch.arange(n, device=device)
    with torch.no_grad():
        out = model(torch.stack([x_all[ai[:, None], v, ar[None, :]], x_all[bi[:, None], 1 - v, ar[None, :]]]))
        return H.infonce(out, model.mask).cpu().numpy()


def train_variant(tr, va, te, pair_list, widths, seed, device, steps, checkpoints, noise=0.0, wd=0.0, hidden=128,
                  batch=None):
    names = sorted({c for p in pair_list for c in p})
    idx = {c: k for k, c in enumerate(names)}
    x_all = torch.from_numpy(np.stack([tr[c] for c in names]).astype(np.float32)).to(device)
    n, in_dim = x_all.shape[2], x_all.shape[3]
    ai = torch.tensor([idx[i] for i, _ in pair_list], device=device)
    bi = torch.tensor([idx[j] for _, j in pair_list], device=device)
    model = H.PairHeads(len(pair_list), in_dim, widths, seed, hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=H.LR, weight_decay=wd) if wd else torch.optim.Adam(model.parameters(), lr=H.LR)
    g = torch.Generator(device=device).manual_seed(seed + 7919)
    snaps = {}
    for step in range(1, steps + 1):
        rows = torch.arange(n, device=device) if batch is None else torch.randperm(n, generator=g, device=device)[:batch]
        m = len(rows)
        v = torch.randint(0, 2, (len(pair_list), m), generator=g, device=device)
        xa = x_all[ai[:, None], v, rows[None, :]]
        xb = x_all[bi[:, None], 1 - v, rows[None, :]]
        if noise:
            xa = xa + noise * torch.randn(xa.shape, generator=g, device=device)
            xb = xb + noise * torch.randn(xb.shape, generator=g, device=device)
        loss = H.infonce(model(torch.stack([xa, xb])), model.mask)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
        if step in checkpoints:
            snaps[step] = {"train": float(np.median(loss_on(model, tr, pair_list, device))),
                           "val": float(np.median(loss_on(model, va, pair_list, device))),
                           "emb": H.embed(model, te, pair_list, device)}
    return snaps


def leak_complete(emb, pair_list, truths, res, jobs):
    def one(p):
        shared, unique = truths[p]
        tg = np.column_stack([res.w(k, shared) for k in shared] + [res.r(k, shared) for k in unique])
        r = [K.kernel_r2_multi(emb[p][side][0], tg) for side in range(2)]
        w = min(float(min(x[: len(shared)])) for x in r)
        lk = max(float(max(x[len(shared):])) for x in r) if unique else 0.0
        return w, lk

    out = Parallel(n_jobs=jobs)(delayed(one)(p) for p in range(len(pair_list)))
    return float(np.median([o[0] for o in out])), float(np.median([o[1] for o in out])), \
        int(sum(o[1] < K.LINE for o in out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    rng = np.random.default_rng(271)
    z_tr, z_te = N.toy_factors(2000, rng), N.toy_factors(1000, rng)
    z_va = N.toy_factors(1000, np.random.default_rng(272))
    inputs = N.oracle_inputs(np.vstack([z_tr, z_va]), z_te, N.TOY_SETS, rng)
    tr = {c: v[0][:, :2000] for c, v in inputs.items()}
    va = {c: v[0][:, 2000:] for c, v in inputs.items()}
    te = {c: v[1] for c, v in inputs.items()}
    res = K.Residualizer(z_tr, z_te)
    st = K.status_from_sets(N.TOY_SETS, 6)
    pair_list = list(itertools.combinations(sorted(N.TOY_SETS), 2))
    truths = [K.pair_truth(st[i], st[j]) for i, j in pair_list]
    res.fill([g for s, u in truths for g in res.needed(s, u)], a.jobs)
    widths = [len(s) + 1 for s, _ in truths]
    cps = [100, 300, 1000, 3000]
    variants = {"plain": {}, "noise.3": {"noise": 0.3}, "wd1e-2": {"wd": 1e-2}, "hidden32": {"hidden": 32},
                "batch256": {"batch": 256}}
    report = {}
    for name, kw in variants.items():
        snaps = train_variant(tr, va, te, pair_list, widths, 0, a.device, max(cps), set(cps), **kw)
        report[name] = {}
        for s in cps:
            w, lk, clean = leak_complete(snaps[s]["emb"], pair_list, truths, res, a.jobs)
            report[name][s] = {"train": snaps[s]["train"], "val": snaps[s]["val"], "w_min_median": w,
                               "leak_median": lk, "pairs_clean": clean}
            print(f"{name:9s} step {s:5d}: InfoNCE train {snaps[s]['train']:.3f} fresh {snaps[s]['val']:.3f} | "
                  f"w min (median) {w:.2f} | leak (median) {lk:.2f} | clean {clean}/15", flush=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
