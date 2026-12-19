"""Stage 271, before its rules (19 Dec): which objective gives pairwise heads that keep the shared factors and leave
out each region's own, on made-up data only (noise271's toy model; no bank input). Each variant trains the toy's 15
pairs and is read by the stage's own verdict (four codes per pair: two sides x two views).

Variants: InfoNCE (the recipe's, tau .1); InfoNCE plus an explicit alignment term (lambda x mean squared difference of
the standardized codes); Barlow Twins (each unit standardized over the batch; (1 - C_ii)^2 + 1/d sum of C_ij^2) at
widths |S| and |S| + 1; linear CCA at |S| (no training, the plain baseline); InfoNCE on independent factors (the toy's
regions with the causal links cut), to see whether the links cause the leak.

    python toy_diag2.py OUT_JSON [--jobs 12]
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core271 as K  # noqa: E402
import heads271 as H  # noqa: E402
import noise271 as N  # noqa: E402


def barlow(out, mask, widths):
    m = mask[None, :, None, :]
    z = (out - out.mean(2, keepdim=True)) / out.std(2, keepdim=True).clamp_min(1e-6) * m
    n = z.shape[2]
    c = torch.matmul(z[0].transpose(1, 2), z[1]) / (n - 1)  # (P, d, d)
    eye = torch.diag_embed(mask)
    on = ((1 - torch.diagonal(c, dim1=1, dim2=2)) ** 2 * mask).sum(1)
    off = ((c * (1 - eye)) ** 2 * (mask[:, :, None] * mask[:, None, :])).sum((1, 2))
    d = torch.tensor(widths, dtype=c.dtype, device=c.device)
    return on + off / d


def aligned_infonce(out, mask, lam):
    m = mask[None, :, None, :]
    z = (out - out.mean(2, keepdim=True)) / out.std(2, keepdim=True).clamp_min(1e-6) * m
    d = mask.sum(1)
    return H.infonce(out, mask) + lam * ((z[0] - z[1]) ** 2).sum(-1).mean(-1) / d


def train(tr, pair_list, widths, seed, device, objective, steps=3000):
    names = sorted({c for p in pair_list for c in p})
    idx = {c: k for k, c in enumerate(names)}
    x_all = torch.from_numpy(np.stack([tr[c] for c in names]).astype(np.float32)).to(device)
    n, in_dim = x_all.shape[2], x_all.shape[3]
    ai = torch.tensor([idx[i] for i, _ in pair_list], device=device)
    bi = torch.tensor([idx[j] for _, j in pair_list], device=device)
    model = H.PairHeads(len(pair_list), in_dim, widths, seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=H.LR)
    g = torch.Generator(device=device).manual_seed(seed + 7919)
    ar = torch.arange(n, device=device)
    for _ in range(steps):
        v = torch.randint(0, 2, (len(pair_list), n), generator=g, device=device)
        out = model(torch.stack([x_all[ai[:, None], v, ar[None, :]], x_all[bi[:, None], 1 - v, ar[None, :]]]))
        loss = objective(out, model.mask)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
    return model


def cca_embed(tr, te, pair_list, widths):
    """Linear CCA per pair on the cross-modal fitting rows (both assignments stacked); side A's projection applied to
    parcel i's codes in both views, side B's to parcel j's."""
    emb = []
    for p, (i, j) in enumerate(pair_list):
        xa = np.vstack([tr[i][0], tr[i][1]])
        xb = np.vstack([tr[j][1], tr[j][0]])
        ma, mb = xa.mean(0), xb.mean(0)
        xa, xb = xa - ma, xb - mb
        ca, cb, cab = xa.T @ xa / len(xa), xb.T @ xb / len(xb), xa.T @ xb / len(xa)
        wa = np.linalg.inv(np.linalg.cholesky(ca + 1e-6 * np.eye(len(ca)))).T
        wb = np.linalg.inv(np.linalg.cholesky(cb + 1e-6 * np.eye(len(cb)))).T
        u, s, vt = np.linalg.svd(wa.T @ cab @ wb)
        pa, pb = wa @ u[:, : widths[p]], wb @ vt.T[:, : widths[p]]
        emb.append([[(te[i][v] - ma) @ pa for v in range(2)], [(te[j][v] - mb) @ pb for v in range(2)]])
    return emb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--device", default="cuda")
    p.add_argument("--gamma", type=float, default=1.0, help="the oracle inputs' flow (noise271.oracle_inputs)")
    p.add_argument("--worlds", nargs="+", default=["causal", "independent"])
    p.add_argument("--variants", nargs="+", default=None, help="names to run (default all)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = p.parse_args()
    report = {}
    for world in a.worlds:
        rng = np.random.default_rng(271)
        z_tr, z_te = N.toy_factors(2000, rng), N.toy_factors(1000, rng)
        if world == "independent":  # same marginals, links cut: each column permuted independently
            prm = np.random.default_rng(5)
            z_tr = np.column_stack([prm.permutation(z_tr[:, k]) for k in range(z_tr.shape[1])])
            z_te = np.column_stack([prm.permutation(z_te[:, k]) for k in range(z_te.shape[1])])
        inputs = N.oracle_inputs(z_tr, z_te, N.TOY_SETS, rng, gamma=a.gamma)
        tr = {c: v[0] for c, v in inputs.items()}
        te = {c: v[1] for c, v in inputs.items()}
        res = K.Residualizer(z_tr, z_te)
        st = K.status_from_sets(N.TOY_SETS, 6)
        pair_list = list(itertools.combinations(sorted(N.TOY_SETS), 2))
        truths = [K.pair_truth(st[i], st[j]) for i, j in pair_list]
        res.fill([g for s, u in truths for g in res.needed(s, u)], a.jobs)
        inp = N.input_w_reads(te, pair_list, truths, res, a.jobs)
        s_w = [len(s) for s, _ in truths]
        variants = {"infonce": (lambda o, m: H.infonce(o, m), [w + 1 for w in s_w])}
        if world == "causal":
            variants.update({
                "infonce+align10": (lambda o, m: aligned_infonce(o, m, 10.0), [w + 1 for w in s_w]),
                "infonce+align100": (lambda o, m: aligned_infonce(o, m, 100.0), [w + 1 for w in s_w]),
                "infonce+align1000": (lambda o, m: aligned_infonce(o, m, 1000.0), [w + 1 for w in s_w]),
                "infonce+align100|S|+3": (lambda o, m: aligned_infonce(o, m, 100.0), [w + 3 for w in s_w]),
                "barlow|S|": (None, s_w),
                "barlow|S|+1": (None, [w + 1 for w in s_w]),
                "cca|S|": ("cca", s_w),
            })
        for name, (obj, widths), seed in [(n_, v_, s_) for n_, v_ in variants.items() for s_ in a.seeds
                                          if a.variants is None or n_ in a.variants]:
            if obj == "cca" and seed != a.seeds[0]:
                continue
            if obj == "cca":
                emb = cca_embed(tr, te, pair_list, widths)
            else:
                if obj is None:
                    ws = list(widths)
                    obj = (lambda ws_: (lambda o, m: barlow(o, m, ws_)))(ws)
                model = train(tr, pair_list, widths, seed, a.device, obj)
                emb = H.embed(model, te, pair_list, a.device)
            reads, verdicts = N.read_pairs(emb, pair_list, truths, res, inp, a.jobs)
            rec = sum(v[0] for v in verdicts if v is not None)
            miss = sum(bool(v[1]) for v in verdicts if v is not None)
            leak = sum(bool(v[2]) for v in verdicts if v is not None)
            lk = [max(r[k] for r in rd for k in truths[q][1]) for q, rd in enumerate(reads) if truths[q][1]]
            wmin = [min(r[k] / inp[q][k] for r in rd for k in truths[q][0]) for q, rd in enumerate(reads)]
            report[f"{world}/{name}/s{seed}"] = {"recovered": int(rec), "pairs_missing": int(miss), "pairs_leaking": int(leak),
                                         "leak_median": float(np.median(lk)), "w_share_min_median": float(np.median(wmin)),
                                         "reads": reads}
            print(f"{world:11s} {name:21s} s{seed} recovered {rec:2d}/15 | missing in {miss:2d} | leaking in {leak:2d} | "
                  f"worst leak (median) {np.median(lk):.2f} | worst w share (median) {np.median(wmin):.2f}", flush=True)
    a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
