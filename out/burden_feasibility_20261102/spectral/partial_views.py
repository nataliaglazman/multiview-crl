"""Check S10 (rules in HANDOFF section 5, written 1 Dec before its code ran): views that overlap in part, then an
additive-noise step. CPU only.

S6's setting (bank_like_sim: the bank's SCM, reading noise .15 for every factor, 3 style inputs per view, 2,000 training
and 3,000 test subjects, ordinary batches of 32, 20,000 steps, Adam 1e-3) at couplings .4 and .2. Fourteen region
views, two per factor f: view a reads f and its parents (a root: one child), view b reads f and its children (a leaf:
another factor), so the pair shares exactly f. Each view reads its factors with noise .15, adds 3 style inputs of its
own and mixes them by its own fixed random invertible map. One 1-unit encoder per view (MLP 256, 256); each pair trains
by InfoNCE with a Euclidean similarity (units standardized over the batch, logits -(a - b)^2 / tau, tau .2, both
directions); all seven pairs at once. Set A: the a-view units; set B: the b-view units. The additive-noise step, fitted
on training subjects: in a causal order, each unit's residual on all earlier units (kernel ridge, penalty and width by
3-fold CV); orders: the true one and RESIT's (Peters et al. 2014). Readouts on test subjects as S6-S8, per set.

    python partial_views.py grid OUT_DIR [--scales 0.4 0.2] [--seeds 0 1 2 3 4 5] [--jobs 4] [--threads 2]
    python partial_views.py report OUT_DIR
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GridSearchCV, cross_val_predict
from torch import nn

import bank_like_sim as B
import spectral_sim as S

TAU, IDENT = 0.2, 0.9
REGIONS = {  # factor: (view a's factors, view b's factors); the two share exactly the factor
    "brain": (["brain", "ventricle"], ["brain", "thickness"]),
    "ventricle": (["ventricle", "brain"], ["ventricle", "burden"]),
    "burden": (["burden", "ventricle"], ["burden", "temporal"]),
    "thickness": (["thickness", "brain"], ["thickness", "temporal"]),
    "temporal": (["temporal", "burden", "thickness"], ["temporal", "sulcal"]),
    "lr": (["lr", "brain"], ["lr", "sulcal"]),
    "sulcal": (["sulcal", "temporal"], ["sulcal", "brain"]),
}
VIEWS = [REGIONS[f][side] for f in B.NAMES for side in (0, 1)]  # view 2k: factor k's a view; 2k + 1: its b view
MAX_IN = max(len(v) for v in VIEWS) + B.STYLE
TRUE_ORDER = [B.NAMES.index(f) for f in ("brain", "lr", "ventricle", "thickness", "burden", "temporal", "sulcal")]
EDGES = [(B.NAMES.index(B.FACTORS[p]), B.NAMES.index(B.FACTORS[c])) for p, c in B.EDGES]


class Encoders(nn.Module):
    """One MLP per view (MAX_IN -> 256 -> 256 -> 1, GELU), run as one batched computation; inputs zero-padded."""

    def __init__(self, views, hidden=256):
        super().__init__()
        sizes = [MAX_IN, hidden, hidden, 1]
        self.w, self.b = nn.ParameterList(), nn.ParameterList()
        for a, c in zip(sizes[:-1], sizes[1:]):
            bound = 1 / np.sqrt(a)
            self.w.append(nn.Parameter(torch.empty(views, a, c).uniform_(-bound, bound)))
            self.b.append(nn.Parameter(torch.empty(views, 1, c).uniform_(-bound, bound)))

    def forward(self, x):
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            if i < len(self.w) - 1:
                x = F.gelu(x)
        return x.squeeze(-1)


def region_views(z, gen, mixes):
    """Each view's input (views x subjects x MAX_IN) and each view's reading of the factor its pair shares."""
    xs, reads = [], []
    for v, names in enumerate(VIEWS):
        cols = [B.NAMES.index(f) for f in names]
        r = z[:, cols] + B.READ_NOISE * torch.randn(z.shape[0], len(cols), generator=gen)
        x = mixes[v](torch.cat([r, torch.randn(z.shape[0], B.STYLE, generator=gen)], 1))
        xs.append(F.pad(x, (0, MAX_IN - x.shape[1])))
        reads.append(r[:, 0])
    return torch.stack(xs), torch.stack(reads, 1)


def kfit(x, y):
    return GridSearchCV(KernelRidge(kernel="rbf"), B.KGRID, cv=3).fit(x, y)


def anm(train, test, order):
    """The additive-noise step: each unit's residual on all units earlier in the order, fitted on training subjects."""
    out = test.copy()
    for k in range(1, len(order)):
        j, prev = order[k], order[:k]
        out[:, j] = test[:, j] - kfit(train[:, prev], train[:, j]).predict(test[:, prev])
    return out


def hsic(x, y):
    """Biased HSIC, Gaussian kernels with median-heuristic widths."""

    def gram(a):
        d = ((a[:, None, :] - a[None, :, :]) ** 2).sum(-1)
        k = np.exp(-d / np.median(d[d > 0]))
        return k - k.mean(0) - k.mean(1)[:, None] + k.mean()

    return float((gram(x) * gram(y)).sum() / (len(x) - 1) ** 2)


def resit(train, n=1000):
    """RESIT (Peters et al. 2014): repeatedly remove the unit whose residual on the rest is least dependent on them."""
    x = train[:n]
    remaining, sinks = list(range(x.shape[1])), []
    while len(remaining) > 1:
        scores = []
        for j in remaining:
            others = [k for k in remaining if k != j]
            model = KernelRidge(kernel="rbf", alpha=1e-2, gamma=0.5 / len(others))
            resid = x[:, j] - cross_val_predict(model, x[:, others], x[:, j], cv=3)
            scores.append(hsic(resid[:, None], x[:, others]))
        sinks.append(remaining.pop(int(np.argmin(scores))))
    return remaining + sinks[::-1]


def reversed_edges(order):
    pos = {j: i for i, j in enumerate(order)}
    return int(sum(pos[p] > pos[c] for p, c in EDGES))


def identification(units, z, reads):
    out = []
    for k in range(units.shape[1]):
        got = B.kernel_r2(units[:, [k]], z[:, [k]])[0]
        ceiling = B.kernel_r2(reads[:, [k]], z[:, [k]])[0]
        pure = B.kernel_r2(B.standardize(z[:, [k]]), units[:, [k]])[0]
        out.append({"r2": got, "ceiling": ceiling, "pure": pure,
                    "identified": bool(got >= IDENT * ceiling and pure >= IDENT)})
    return out


def readout(code, own, ceiling):
    code = B.standardize(code)
    per, last = B.last_r2(code, own)
    k = B.kernel_r2(code, own)
    kept = [k[j] >= B.KEEP * ceiling[j] for j in range(len(k))]
    return {"own_r2": per, "last": last, "holds": bool(last >= B.HOLD), "kernel_r2": k, "kept": kept,
            "complete": bool(all(kept))}


def run(scale, seed, steps=None):
    B.OWN_SCALE = scale
    steps = steps or B.STEPS
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    mixes = [S.mixing(len(names) + B.STYLE, 400 + v) for v, names in enumerate(VIEWS)]
    data = torch.Generator().manual_seed(30_005)
    z_train, _ = B.content(B.TRAIN, data)
    x_train, r_train = region_views(z_train, data, mixes)
    enc = Encoders(len(VIEWS))
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    target = torch.arange(B.BATCH).repeat(len(B.NAMES))
    perm, pos, trace = torch.randperm(B.TRAIN, generator=gen), 0, []
    for step in range(steps):
        if pos + B.BATCH > B.TRAIN:
            perm, pos = torch.randperm(B.TRAIN, generator=gen), 0
        idx = perm[pos : pos + B.BATCH]
        pos += B.BATCH
        u = enc(x_train[:, idx])
        u = (u - u.mean(1, keepdim=True)) / (u.std(1, keepdim=True) + 1e-6)
        a, b = u[0::2], u[1::2]
        logits = -((a[:, :, None] - b[:, None, :]) ** 2) / TAU
        loss = F.cross_entropy(logits.reshape(-1, B.BATCH), target) + F.cross_entropy(
            logits.transpose(1, 2).reshape(-1, B.BATCH), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 2000 == 0 or step == steps - 1:
            trace.append([step, round(float(loss), 4)])
    test = torch.Generator().manual_seed(20_005)
    z_test, own = B.content(B.TEST, test)
    x_test, r_test = region_views(z_test, test, mixes)
    with torch.no_grad():
        c_train = enc(x_train).T.numpy().astype(np.float64)
        c_test = enc(x_test).T.numpy().astype(np.float64)
    m, s = c_train.mean(0), c_train.std(0)
    c_train, c_test = (c_train - m) / s, (c_test - m) / s
    own, z_test = own.numpy().astype(np.float64), z_test.numpy().astype(np.float64)
    r_train, r_test = r_train.numpy().astype(np.float64), r_test.numpy().astype(np.float64)
    result = {"scale": scale, "seed": seed, "steps": steps, "loss": trace, "sets": {}}
    for name, cols in (("A", slice(0, None, 2)), ("B", slice(1, None, 2))):
        tr, te = c_train[:, cols], c_test[:, cols]
        rm, rs = r_train[:, cols].mean(0), r_train[:, cols].std(0)
        rtr, rte = (r_train[:, cols] - rm) / rs, (r_test[:, cols] - rm) / rs
        ceiling = B.kernel_r2(rte, own)
        order = resit(tr)
        result["sets"][name] = {
            "identification": identification(te, z_test, rte),
            "ceiling": ceiling,
            "resit_order": order,
            "resit_reversed": reversed_edges(order),
            "units": readout(te, own, ceiling),
            "anm_true": readout(anm(tr, te, TRUE_ORDER), own, ceiling),
            "anm_resit": readout(anm(tr, te, order), own, ceiling),
            "anm_readings": readout(anm(rtr, rte, TRUE_ORDER), own, ceiling),
        }
    for key in ("units", "anm_true", "anm_resit", "anm_readings"):
        result[key] = {k: all(result["sets"][s][key][k] for s in "AB") for k in ("holds", "complete")}
    result["identified"] = all(f["identified"] for s in "AB" for f in result["sets"][s]["identification"])
    return result


def _job(job):
    scale, seed, out, threads = job
    torch.set_num_threads(threads)
    if out.exists():
        return f"{out.name} exists"
    r = run(scale, seed)
    out.write_text(json.dumps(r, indent=1))
    return (f"s{scale} seed {seed}: identified {r['identified']}; after the step (true order) complete "
            f"{r['anm_true']['complete']}, holds {r['anm_true']['holds']}")


def grid(folder, scales, seeds, jobs, threads):
    folder.mkdir(parents=True, exist_ok=True)
    todo = [(sc, sd, folder / f"scale{sc}_s{sd}.json", threads) for sc in scales for sd in seeds]
    with Pool(jobs) as pool:
        for line in pool.imap_unordered(_job, todo):
            print(line, flush=True)


def verdict(count, works, fails):
    return "works" if count >= works else "fails" if count <= fails else "unresolved"


def report(folder):
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob("scale*_s*.json"))]
    print("== Check S10: views that overlap in part, then the additive-noise step (S6's setting; 6 seeds per coupling;")
    print("   complete = every own part's kernel R2 >= .7 of the readings' ceiling in both sets; holds = the linear rule")
    print("   in both sets)")
    counts = {}
    for scale in sorted({r["scale"] for r in rows}, reverse=True):
        sel = [r for r in rows if r["scale"] == scale]
        n = len(sel)
        counts[(scale, "identified")] = sum(r["identified"] for r in sel)
        print(f"\n   coupling s = {scale} ({n} seeds): all seven identified in both sets {counts[(scale, 'identified')]}/{n}")
        for k, name in enumerate(B.NAMES):
            ids = [r["sets"][s]["identification"][k] for r in sel for s in "AB"]
            print(f"     {name:9s} identified {sum(i['identified'] for i in ids)}/{len(ids)} set-seeds; unit's R2 of "
                  f"the factor / its reading's {np.mean([i['r2'] / i['ceiling'] for i in ids]):.2f}; "
                  f"factor's R2 of the unit {np.mean([i['pure'] for i in ids]):.2f}")
        for key, label in (("units", "units before the step"), ("anm_true", "after the step, true order"),
                           ("anm_resit", "after the step, RESIT's order"), ("anm_readings", "the step on the readings")):
            comp, hold = sum(r[key]["complete"] for r in sel), sum(r[key]["holds"] for r in sel)
            counts[(scale, key, "complete")], counts[(scale, key, "holds")] = comp, hold
            ratio = np.mean([[min(r["sets"][s][key]["kernel_r2"][j] / max(r["sets"][s]["ceiling"][j], 1e-6)
                                  for s in "AB") for j in range(len(B.NAMES))] for r in sel], 0)
            last = [min(r["sets"][s][key]["last"] for s in "AB") for r in sel]
            print(f"   {label:31s} complete {comp}/{n}, holds {hold}/{n}, last {min(last):.2f}-{max(last):.2f} | "
                  + " ".join(f"{nm[:5]} {x:.2f}" for nm, x in zip(B.NAMES, ratio)))
        rev = [r["sets"][s]["resit_reversed"] for r in sel for s in "AB"]
        print(f"   RESIT's order: edges reversed per set-seed {rev} (of {len(EDGES)})")
    print()
    if (0.4, "identified") in counts:
        print(f"S10a, identification at .4 ({counts[(0.4, 'identified')]} of 6): "
              f"{verdict(counts[(0.4, 'identified')], 5, 3)}")
        print(f"S10b, complete after the step at .4, true order ({counts[(0.4, 'anm_true', 'complete')]} of 6; code "
              f"batches 5, ordinary 1): {verdict(counts[(0.4, 'anm_true', 'complete')], 5, 3)}")
        print(f"S10c, holds after the step at .4, true order ({counts[(0.4, 'anm_true', 'holds')]} of 6; ordinary 0, "
              f"code batches 1): {verdict(counts[(0.4, 'anm_true', 'holds')], 5, 3)}")
    if (0.2, "identified") in counts:
        print(f"S10d, tight coupling, complete after the step, true order ({counts[(0.2, 'anm_true', 'complete')]} of "
              f"6; every batching 0): {verdict(counts[(0.2, 'anm_true', 'complete')], 4, 1)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["grid", "report"])
    p.add_argument("folder", type=Path)
    p.add_argument("--scales", nargs="*", type=float, default=[0.4, 0.2])
    p.add_argument("--seeds", nargs="*", type=int, default=list(B.SEEDS))
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.cmd == "grid":
        grid(a.folder, a.scales, a.seeds, a.jobs, a.threads)
    else:
        report(a.folder)


if __name__ == "__main__":
    main()
