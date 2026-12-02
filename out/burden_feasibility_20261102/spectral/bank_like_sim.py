"""Check S5 (HANDOFF section 5; predictions written 1 Dec before any run): the bank's causal structure and hold rule in a
small simulation, ordinary batches against code batches. CPU only.

Content: the bank's SCM (bank.causal_scm(42), copied below) on its 7 factors (brain, ventricle, burden, thickness,
temporal, lr, sulcal). Each child is leaky_relu(weighted parents, .2) + .4 x its own noise; roots are their own noise.
The own parts are the noises (unit variance). Views: each reads every factor with its own Gaussian noise (.15; burden in
T1 .6, faint there), adds 3 independent style inputs, and mixes the 10 inputs by its own fixed random invertible map.
Encoders: one MLP per view (256, 256). Training: 2,000 fixed subjects, batch 32, 20,000 steps, Adam 1e-3, the recipe's
InfoNCE (tau .1; each view's code standardized over the batch and put on the sphere; cross-view negatives only).
Batches: ordinary (shuffled epochs) or code batches (every 500 steps, both views' codes for all training subjects,
standardized and joined; a batch is an anchor and its 31 nearest neighbours there).

Hold rule (the bank's): per view, 5-fold ridge from the standardized code to the 7 standardized own parts on 3,000 fresh
test subjects; R2 along every direction of the own parts' space; a view holds when the last (smallest) is >= .40, and
the code holds when both views do.

    python bank_like_sim.py grid OUT_DIR [--jobs 4] [--threads 2]
    python bank_like_sim.py report OUT_DIR
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from torch import nn

import spectral_sim as S

FACTORS = {0: "brain", 1: "ventricle", 2: "burden", 5: "thickness", 6: "temporal", 7: "lr", 8: "sulcal"}
EDGES = ((0, 1), (1, 2), (0, 5), (2, 6), (5, 6), (6, 8))  # bank.CAUSAL_EDGES
ORDER = list(FACTORS)
NAMES = [FACTORS[d] for d in ORDER]
CHILDREN = {"ventricle", "burden", "thickness", "temporal", "sulcal"}
READ_NOISE, FAINT = 0.15, 0.6  # each view's reading noise; burden's in T1
STYLE = 3
WIDTHS = (8, 10)
SEEDS = range(6)
ARMS = ("ordinary", "code", "mixed", "partial", "residual")
# mixed (S7): half the anchor's nearest neighbours on the code, half random subjects.
# partial (S8): mixed, with the neighbours found on the joined code's top PARTIAL_K principal directions only.
# residual (S8): ordinary batches, plus RES_UNITS units from a second encoder per view trained by InfoNCE on that view's
#   input with the current code partialled out (ridge on random Fourier features of the code, cross-fitted, refit every
#   REBUILD steps).
PARTIAL_K, RES_UNITS, RFF = 2, 3, 256
TRAIN, TEST, BATCH, STEPS, REBUILD, TAU = 2000, 3000, 32, 20000, 500, 0.1
HOLD = 0.40
MIX_SEEDS = (300, 301)
OWN_SCALE = 0.4  # S6: the children's own-part scale (the bank's .4)
KEEP = 0.7  # S6: an own part is kept when the code's kernel R2 is at least this share of the readings' ceiling
KGRID = {"alpha": [1e-3, 1e-2, 1e-1], "gamma": [0.03, 0.1, 0.3, 1.0]}


def causal_scm(seed=42):
    """bank.causal_scm: unit-norm random weights of each child's parents, from one seeded generator."""
    adj = np.zeros((9, 9), dtype=bool)
    for parent, child in EDGES:
        adj[parent, child] = True
    gen = torch.Generator().manual_seed(seed)
    parents, weights = {}, {}
    for d in range(9):
        parents[d] = np.flatnonzero(adj[:, d]).tolist()
        w = torch.randn(len(parents[d]), generator=gen) if parents[d] else torch.tensor([])
        weights[d] = w / (w.norm() + 1e-8) if parents[d] else w
    return parents, weights


PARENTS, WEIGHTS = causal_scm()


def content(n, gen):
    """The 7 factors and their own parts (the noises), as bank's sample_content_from_scm, vectorized."""
    u = torch.randn(n, 9, generator=gen)
    z = torch.zeros(n, 9)
    for d in range(9):
        pa = PARENTS[d]
        z[:, d] = u[:, d] if not pa else F.leaky_relu(z[:, pa] @ WEIGHTS[d], 0.2) + OWN_SCALE * u[:, d]
    return z[:, ORDER], u[:, ORDER]


def views(z, gen, gs):
    xs, readings = [], []
    for v in range(2):
        sd = torch.tensor([FAINT if (name == "burden" and v == 0) else READ_NOISE for name in NAMES])
        r = z + sd * torch.randn(z.shape[0], len(NAMES), generator=gen)
        readings.append(r)
        xs.append(gs[v](torch.cat([r, torch.randn(z.shape[0], STYLE, generator=gen)], 1)))
    return xs, readings


def encoder(width, hidden=256):
    n = len(NAMES) + STYLE
    return nn.Sequential(nn.Linear(n, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, width))


def standardize(a):
    return (a - a.mean(0)) / (a.std(0) + 1e-6)


def last_r2(code, own):
    """Cross-validated ridge from code to own parts; R2 per own part and along every direction of the own parts' space
    (whitened), returning (per-part R2, the smallest directional R2)."""
    y = standardize(own)
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 13)), code, y, cv=KFold(5, shuffle=True, random_state=0))
    w, v = np.linalg.eigh(np.cov(y.T))
    whiten = v / np.sqrt(w)
    resid = (y - pred) @ whiten
    per_part = 1 - ((y - pred) ** 2).mean(0) / y.var(0)
    return per_part.tolist(), float(1 - np.linalg.eigvalsh(np.cov(resid.T)).max())


class Partialler:
    """S8's residual arm: ridge on random Fourier features of a view's standardized code, predicting that view's input;
    residuals are cross-fitted in two folds over the training subjects."""

    def __init__(self, dim, gen, alpha=1e-2):
        self.w = torch.randn(dim, RFF, generator=gen) / np.sqrt(dim)
        self.b = 2 * np.pi * torch.rand(RFF, generator=gen)
        self.alpha = alpha

    def features(self, z):
        return np.sqrt(2.0 / RFF) * torch.cos(z @ self.w + self.b)

    def fit(self, z, x):
        f = self.features(z)
        self.beta = torch.linalg.solve(f.T @ f + self.alpha * torch.eye(RFF), f.T @ x)
        return self

    def predict(self, z):
        return self.features(z) @ self.beta

    def crossfit(self, z, x, gen):
        order = torch.randperm(len(z), generator=gen)
        halves = order[: len(z) // 2], order[len(z) // 2 :]
        out = torch.empty_like(x)
        for a, b in (halves, halves[::-1]):
            out[b] = x[b] - self.fit(z[a], x[a]).predict(z[b])
        return out


def run(arm, width, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    gs = [S.mixing(len(NAMES) + STYLE, s) for s in MIX_SEEDS]
    data = torch.Generator().manual_seed(30_005)
    z_train, _ = content(TRAIN, data)
    x_train, _ = views(z_train, data, gs)
    encs = [encoder(width) for _ in range(2)]
    params = [p for e in encs for p in e.parameters()]
    if arm == "residual":
        n_in = len(NAMES) + STYLE
        heads = [nn.Sequential(nn.Linear(n_in, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, RES_UNITS))
                 for _ in range(2)]
        params += [p for h in heads for p in h.parameters()]
        partiallers = [Partialler(width, gen) for _ in range(2)]
    opt = torch.optim.Adam(params, lr=1e-3)
    perm, pos, neighbours, trace = torch.randperm(TRAIN, generator=gen), 0, None, []
    for step in range(STEPS):
        if arm in ("code", "mixed") and step % REBUILD == 0:
            with torch.no_grad():
                joined = torch.cat([standardize(e(x)) for e, x in zip(encs, x_train)], 1)
                neighbours = torch.cdist(joined, joined).argsort(1)[:, :BATCH]  # each anchor first, then its 31 nearest
        if arm == "partial" and step % REBUILD == 0:
            with torch.no_grad():
                joined = torch.cat([standardize(e(x)) for e, x in zip(encs, x_train)], 1)
                joined = joined - joined.mean(0)
                top = torch.linalg.svd(joined, full_matrices=False)[2][:PARTIAL_K]  # the dominant directions
                dominant = joined @ top.T
                neighbours = torch.cdist(dominant, dominant).argsort(1)[:, :BATCH]
        if arm == "residual" and step % REBUILD == 0:
            with torch.no_grad():
                resid = [p.crossfit(standardize(e(x)), x, gen) for p, e, x in zip(partiallers, encs, x_train)]
        if arm == "code":
            idx = neighbours[torch.randint(TRAIN, (1,), generator=gen).item()]
        elif arm in ("mixed", "partial"):
            near = neighbours[torch.randint(TRAIN, (1,), generator=gen).item()][: BATCH // 2]
            rest = torch.ones(TRAIN, dtype=torch.bool)
            rest[near] = False
            pool = torch.nonzero(rest).squeeze(1)
            idx = torch.cat([near, pool[torch.randperm(len(pool), generator=gen)[: BATCH - BATCH // 2]]])
        else:
            if pos + BATCH > TRAIN:
                perm, pos = torch.randperm(TRAIN, generator=gen), 0
            idx = perm[pos : pos + BATCH]
            pos += BATCH
        loss = S.infonce(S.on_sphere(torch.stack([e(x[idx]) for e, x in zip(encs, x_train)])), TAU)
        if arm == "residual":
            loss = loss + S.infonce(S.on_sphere(torch.stack([h(r[idx]) for h, r in zip(heads, resid)])), TAU)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 2000 == 0 or step == STEPS - 1:
            trace.append([step, round(float(loss), 4)])
    test = torch.Generator().manual_seed(20_005)
    z_test, own = content(TEST, test)
    x_test, readings = views(z_test, test, gs)
    with torch.no_grad():
        codes = [standardize(e(x)).numpy().astype(np.float64) for e, x in zip(encs, x_test)]
        if arm == "residual":  # the residual units on test subjects: the partialler refit on all training subjects
            extra = []
            for p, e, h, x, xt in zip(partiallers, encs, heads, x_train, x_test):
                p.fit(standardize(e(x)), x)
                zt = (e(xt) - e(x).mean(0)) / (e(x).std(0) + 1e-6)
                extra.append(standardize(h(xt - p.predict(zt))).numpy().astype(np.float64))
            codes = [np.concatenate([c, q], 1) for c, q in zip(codes, extra)]
    own = own.numpy().astype(np.float64)
    reads = [last_r2(c, own) for c in codes]
    held = [last >= HOLD for _, last in reads]
    code_k = [kernel_r2(c, own) for c in codes]
    ceiling = [kernel_r2(standardize(r.numpy().astype(np.float64)), own) for r in readings]
    kept = [all(code_k[v][j] >= KEEP * ceiling[v][j] for v in range(2)) for j in range(len(NAMES))]
    return {
        "arm": arm,
        "width": width,
        "seed": seed,
        "batch": BATCH,
        "own_scale": OWN_SCALE,
        "loss": trace,
        "own_r2": [per for per, _ in reads],
        "last": [last for _, last in reads],
        "views_hold": held,
        "holds": all(held),
        "kernel_r2_code": code_k,
        "kernel_r2_ceiling": ceiling,
        "kept": kept,
        "complete": all(kept),
    }


def kernel_r2(x, own):
    """S6: kernel ridge (RBF, penalty and width by 3-fold CV on the first half) from x to the standardized own parts,
    R2 per part on the second half."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV

    y = standardize(own)
    half = len(y) // 2
    search = GridSearchCV(KernelRidge(kernel="rbf"), KGRID, cv=3).fit(x[:half], y[:half])
    pred = search.predict(x[half:])
    return (1 - ((y[half:] - pred) ** 2).mean(0) / y[half:].var(0)).tolist()


def _job(job):
    global FAINT, OWN_SCALE, BATCH
    arm, width, seed, out, threads, faint, own_scale, batch = job
    torch.set_num_threads(threads)
    FAINT, OWN_SCALE, BATCH = faint, own_scale, batch
    if out.exists():
        return f"{out.name} exists"
    r = run(arm, width, seed)
    r["faint_t1"] = faint
    out.write_text(json.dumps(r, indent=1))
    return (f"{arm} s{own_scale} b{batch} w{width} s{seed}: {'holds' if r['holds'] else 'fails'} last "
            f"{r['last'][0]:.2f}/{r['last'][1]:.2f}; {'complete' if r['complete'] else 'incomplete'} vs ceiling")


def grid(folder, jobs, threads, faint=FAINT, conditions=((OWN_SCALE, BATCH),), arms=ARMS, widths=WIDTHS):
    """Every arm x width x seed for each (own scale, batch) condition. A single default condition writes into folder,
    as S5 and S5b did; otherwise each condition gets the subfolder scale{s}_batch{b} (S6)."""
    todo = []
    for own_scale, batch in conditions:
        default = len(conditions) == 1 and (own_scale, batch) == (OWN_SCALE, BATCH)
        sub = folder if default else folder / f"scale{own_scale}_batch{batch}"
        sub.mkdir(parents=True, exist_ok=True)
        todo += [(a, w, s, sub / f"{a}_w{w}_s{s}.json", threads, faint, own_scale, batch)
                 for a in arms for w in widths for s in SEEDS]
    with Pool(jobs) as pool:
        for line in pool.imap_unordered(_job, todo):
            print(line, flush=True)


def sharing():
    """Described: how much of each own part one view's readings determine (linear R2), and the two views' estimates'
    correlation, on 20,000 fresh subjects."""
    gen = torch.Generator().manual_seed(70_000)
    gs = [S.mixing(len(NAMES) + STYLE, s) for s in MIX_SEEDS]
    z, own = content(20_000, gen)
    _, readings = views(z, gen, gs)
    out = {}
    for j, name in enumerate(NAMES):
        est = []
        for r in readings:
            x = np.column_stack([r.numpy(), np.maximum(r.numpy(), 0.2 * r.numpy())]).astype(np.float64)
            est.append(cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 7)), x, own[:, j].numpy(), cv=3))
        r2 = [float(1 - ((own[:, j].numpy() - e) ** 2).mean() / own[:, j].numpy().var()) for e in est]
        out[name] = {"r2_T1": r2[0], "r2_FLAIR": r2[1], "cross_view_corr": float(np.corrcoef(est[0], est[1])[0, 1])}
    return out


def report(folder):
    global FAINT
    rows = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*_w*_s*.json"))]
    FAINT = rows[0].get("faint_t1", FAINT)  # the sharing table below uses the runs' own T1 burden noise
    print(f"(burden's T1 reading noise: {FAINT})")

    def cell(arm, w):
        sel = [r for r in rows if r["arm"] == arm and r["width"] == w]
        return sum(r["holds"] for r in sel), len(sel)

    print("== Check S5: the bank's SCM and hold rule; codes that hold (last own-part direction R2 >= .40, both views)")
    print("   arm        w8     w10")
    for arm in ARMS:
        print(f"   {arm:10s} " + "  ".join(f"{cell(arm, w)[0]}/{cell(arm, w)[1]}  " for w in WIDTHS))
    print("\n   each own part's R2 from the code (min over views, mean over seeds):")
    print("   arm        w   " + " ".join(f"{n[:6]:>7s}" for n in NAMES) + "   last")
    for arm in ARMS:
        for w in WIDTHS:
            sel = [r for r in rows if r["arm"] == arm and r["width"] == w]
            if sel:
                per = np.mean([np.min(r["own_r2"], 0) for r in sel], 0)
                last = np.mean([min(r["last"]) for r in sel])
                print(f"   {arm:10s} {w:<3d}" + " ".join(f"{x:7.2f}" for x in per) + f"   {last:.2f}")
    o10, n10 = cell("ordinary", 10)
    c10 = cell("code", 10)[0]
    fails = n10 - o10
    s0 = "works" if fails >= 4 else "fails" if fails <= 1 else "unresolved"
    s5a = "works" if c10 >= 5 and c10 >= o10 + 3 else "fails" if c10 <= o10 else "unresolved"
    failing = [r for r in rows if not r["holds"]]
    child = sum(NAMES[int(np.argmin(np.min(r["own_r2"], 0)))] in CHILDREN for r in failing)
    s5c = "works" if failing and child >= 0.8 * len(failing) else "fails" if failing else "not testable (none fail)"
    print(f"\nS5-0, the bank's default (ordinary batches, width 10: {fails} of {n10} fail): {s0}")
    print(f"S5a, code batches restore (width 10: code {c10}, ordinary {o10} hold): {s5a}")
    print(f"S5c, which part (a child's own part is the weakest in {child} of {len(failing)} failing codes): {s5c}")
    print("\n   described: each own part's sharing, from one view's readings (linear R2 T1 / FLAIR; the two estimates'")
    print("   correlation)")
    for name, s in sharing().items():
        print(f"   {name:10s} {s['r2_T1']:.2f} / {s['r2_FLAIR']:.2f}   corr {s['cross_view_corr']:.2f}")


def report6(folder):
    """S6's rules (HANDOFF section 5) over the subfolders scale{s}_batch{b}: ordinary batches."""
    conds = {}
    for sub in sorted(Path(folder).glob("scale*_batch*")):
        rows = [json.loads(p.read_text()) for p in sub.glob("*_w*_s*.json")]
        if rows:
            conds[(rows[0]["own_scale"], rows[0]["batch"])] = rows
    print("== Check S6: coupling (the children's own-part scale) with no faintness; ordinary batches.")
    print("   complete = every own part's kernel R2 at least .7 of the readings' ceiling in both views;")
    print("   the bank's linear hold rule (last >= .40) beside it")
    print("   scale batch   w8 complete  w10 complete | w8 hold  w10 hold | own parts' code/ceiling ratio at w10 (min over views)")
    for (s, b), rows in sorted(conds.items()):
        line = []
        for w in (8, 10):
            sel = [r for r in rows if r["width"] == w]
            line.append(f"{sum(r['complete'] for r in sel)}/{len(sel)}" if sel else "-")
        holds = []
        for w in (8, 10):
            sel = [r for r in rows if r["width"] == w]
            holds.append(f"{sum(r['holds'] for r in sel)}/{len(sel)}" if sel else "-")
        sel = [r for r in rows if r["width"] == 10]
        ratio = np.mean([[min(r["kernel_r2_code"][v][j] / max(r["kernel_r2_ceiling"][v][j], 1e-6) for v in range(2))
                          for j in range(len(NAMES))] for r in sel], 0) if sel else []
        print(f"   {s:<5} {b:<6d} {line[0]:<12} {line[1]:<12} | {holds[0]:<8} {holds[1]:<8} | "
              + " ".join(f"{n[:5]} {x:.2f}" for n, x in zip(NAMES, ratio)))

    def complete(s, b, w):
        sel = [r for r in conds.get((s, b), []) if r["width"] == w]
        return sum(r["complete"] for r in sel), len(sel)

    weak, n_weak = complete(0.8, 32, 10)
    tight, n_tight = complete(0.2, 32, 10)
    s6a = "works" if weak >= 4 and tight <= 2 else "fails" if abs(weak - tight) <= 1 else "unresolved"
    print(f"\nS6a, does coupling cause the loss (width 10: scale .8 {weak}/{n_weak}, scale .2 {tight}/{n_tight}): {s6a}")
    big, n_big = complete(0.4, 256, 10)
    small, n_small = complete(0.4, 32, 10)
    s6b = "works" if big >= small + 3 else "fails" if big <= small else "unresolved"
    print(f"S6b, is it the batch budget (scale .4, width 10: batch 256 {big}/{n_big}, batch 32 {small}/{n_small}): {s6b}")
    failing = [r for rows in conds.values() for r in rows if not r["complete"]]
    child = sum(all(NAMES[j] in CHILDREN for j, k in enumerate(r["kept"]) if not k) for r in failing)
    s6c = "works" if failing and child >= 0.8 * len(failing) else "fails" if failing else "not testable (none incomplete)"
    print(f"S6c, which parts (only children's own parts lost in {child} of {len(failing)} incomplete codes): {s6c}")


def main():
    global FAINT, OWN_SCALE, BATCH
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("grid")
    g.add_argument("out_dir", type=Path)
    g.add_argument("--jobs", type=int, default=4)
    g.add_argument("--threads", type=int, default=2)
    g.add_argument("--faint-t1", type=float, default=FAINT, help="burden's reading noise in T1 (S5: .6; S5b: .3)")
    g.add_argument("--own-scales", type=float, nargs="+", default=[OWN_SCALE], help="S6: children's own-part scales")
    g.add_argument("--batches", type=int, nargs="+", default=[BATCH], help="S6: batch sizes")
    g.add_argument("--conditions", nargs="+", default=None, metavar="SCALE:BATCH",
                   help="S6: explicit (own scale, batch) pairs in place of every combination")
    g.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    g.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    r = sub.add_parser("report")
    r.add_argument("out_dir", type=Path)
    r6 = sub.add_parser("report6")
    r6.add_argument("out_dir", type=Path)
    a = p.parse_args()
    if a.command == "grid":
        if a.conditions:
            conditions = tuple((float(c.split(":")[0]), int(c.split(":")[1])) for c in a.conditions)
        else:
            conditions = tuple((s, b) for s in a.own_scales for b in a.batches)
        grid(a.out_dir, a.jobs, a.threads, a.faint_t1, conditions, tuple(a.arms), tuple(a.widths))
    elif a.command == "report6":
        report6(a.out_dir)
    else:
        report(a.out_dir)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    sys.exit(main())
