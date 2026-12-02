"""Spectral checks S1 and S2 (HANDOFF section 5; each one's predictions written before its runs). CPU only.

Content c ~ N(0, I_n). View v reads factor i with its own Gaussian noise, y_v = c + sigma * e_v, so the two views'
readings of factor i correlate rho_i = 1 / (1 + sigma_i^2). Each view is then mixed by its own fixed random invertible
map (orthogonal layers with a leaky ReLU between them), x_v = g_v(y_v). Two MLP encoders, one per view, are trained with
the recipe's InfoNCE: each view's code standardized over the batch and put on the unit sphere, cosine over tau = .1,
cross-view negatives only, both directions summed.

S1 draws fresh samples every step (batch 256, 8,000 steps). S2 trains on one fixed set of 2,000 subjects per regime,
the same for every seed and width, in shuffled epochs (batch 32, 20,000 steps), as the bank's runs do.

The account (Lancaster 1958; Mehler's formula): the readings' cross-view functions are Hermite products
prod_i He_k_i(y_i), ranked by prod_i rho_i^k_i, so curves of well-shared factors can outrank a factor shared less well.
A code on the sphere needs n + 1 units for n factors, so the predicted width is max(n + 1, the weakest factor's rank).

Readout, on fresh test subjects: each factor's standardized reading y_v,i from view v's code on the sphere (kernel
ridge, RBF, penalty and width by 3-fold CV on the fitting half, R2 on the other half). A factor is held at R2 >= .5 in
both views; a code is complete when it holds every factor. Described: the factors' and the degree-2 curves' linear R2,
and (S2) the loss on training batches against fresh ones.

    python spectral_sim.py run OUT.json --regime B --width 5 --seed 0 [--steps 8000 --train-size 0 --batch 256]
    python spectral_sim.py grid OUT_DIR [--jobs 4] [--threads 2] [--widths 5 6 ...] [--seeds 0 1 ...]
        [--steps 8000 --train-size 0 --batch 256]
    python spectral_sim.py report OUT_DIR        # S1's rules for fresh-sample runs, S2's for fixed training sets
"""

import argparse
import itertools
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV
from torch import nn

REGIMES = {
    "A": (0.9, 0.9, 0.9, 0.85),
    "B": (0.9, 0.9, 0.9, 0.78),
    "C": (0.87, 0.87, 0.87, 0.78),
    "D": (0.95, 0.8, 0.8, 0.8),
}
WIDTHS = (5, 6, 7, 8, 10, 12)
SEEDS = (0, 1, 2)
STEPS = 8000
BATCH = 256
TAU = 0.1
HELD = 0.5
TEST = 3000
MIX_SEEDS = (100, 101)  # the two views' mixing maps, the same in every run
GRID = {"alpha": [1e-3, 1e-2, 1e-1], "gamma": [0.3, 1.0, 3.0, 10.0]}


def predicted_width(rho, max_degree=12):
    """max(n + 1, the weakest factor's rank among the Hermite products ranked by prod rho^k)."""
    n, weakest = len(rho), min(rho)
    above = 0
    for degree in range(1, max_degree + 1):
        for k in itertools.product(range(degree + 1), repeat=n):
            if sum(k) == degree and math.prod(r**e for r, e in zip(rho, k)) > weakest + 1e-12:
                above += 1
    ties = sum(abs(r - weakest) < 1e-12 for r in rho)
    return max(n + 1, above + ties)


def mixing(n, seed, layers=2, slope=0.2):
    rng = np.random.default_rng(seed)
    mats = [torch.as_tensor(np.linalg.qr(rng.standard_normal((n, n)))[0], dtype=torch.float32) for _ in range(layers)]

    def g(y):
        for i, m in enumerate(mats):
            y = y @ m.T
            if i < layers - 1:
                y = F.leaky_relu(y, slope)
        return y

    return g


def sample(m, rho, gs, gen, faint=1.0, style=0):
    """Content, each view's readings and each view's input. S4: the last factor's reading enters the input multiplied
    by ``faint``, and ``style`` independent standard normals per view (not shared) are mixed in with the readings. The
    defaults draw exactly as S1-S3 did."""
    sigma = torch.tensor([math.sqrt(1 / r - 1) for r in rho])
    c = torch.randn(m, len(rho), generator=gen)
    ys = [c + sigma * torch.randn(m, len(rho), generator=gen) for _ in range(2)]
    if faint == 1.0 and not style:
        return c, ys, [g(y) for g, y in zip(gs, ys)]
    xs = []
    for g, y in zip(gs, ys):
        inp = torch.cat([y[:, :-1], faint * y[:, -1:]], 1)
        if style:
            inp = torch.cat([inp, torch.randn(m, style, generator=gen)], 1)
        xs.append(g(inp))
    return c, ys, xs


def encoder(n, width, hidden=128):
    return nn.Sequential(nn.Linear(n, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, width))


def on_sphere(z):
    """(2, B, d): each view standardized over the batch, then put on the unit sphere (the recipe's cosine)."""
    z = (z - z.mean(1, keepdim=True)) / (z.std(1, keepdim=True) + 1e-6)
    return F.normalize(z, dim=-1)


def infonce(u, tau=TAU):
    target = torch.arange(u.shape[1])
    return F.cross_entropy(u[0] @ u[1].T / tau, target) + F.cross_entropy(u[1] @ u[0].T / tau, target)


def r2(y, guess):
    return [float(1 - ((y[:, j] - guess[:, j]) ** 2).sum() / ((y[:, j] - y[:, j].mean()) ** 2).sum()) for j in range(y.shape[1])]


def standardize(a):
    return (a - a.mean(0)) / (a.std(0) + 1e-6)


def run(regime, width, seed, steps=STEPS, train_size=0, batch=BATCH, faint=1.0, style=0, code_batches=False,
        mixed_batches=False, partial_batches=False):
    """``code_batches`` (S4-cb; needs train_size): every 500 steps both views' codes for all training subjects are
    standardized and joined, and each batch is an anchor and its batch - 1 nearest neighbours there.
    ``mixed_batches`` (S7b): half the batch is the anchor and its nearest neighbours there, half random other
    subjects. ``partial_batches`` (S9): as mixed, with the neighbours found on the joined code's top 2 principal
    directions only."""
    rho = REGIMES[regime]
    n = len(rho)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    gs = [mixing(n + style, s) for s in MIX_SEEDS]
    encs = [encoder(n + style, width) for _ in range(2)]
    opt = torch.optim.Adam([p for e in encs for p in e.parameters()], lr=1e-3)
    if train_size:  # one fixed training set per regime, the same for every seed and width; shuffled epochs
        data = torch.Generator().manual_seed(30_000 + list(REGIMES).index(regime))
        _, _, train_x = sample(train_size, rho, gs, data, faint, style)
        perm, pos = torch.randperm(train_size, generator=gen), 0
    trace = []
    for step in range(steps):
        if (code_batches or mixed_batches or partial_batches) and step % 500 == 0:
            with torch.no_grad():
                joined = torch.cat([standardize(e(x)) for e, x in zip(encs, train_x)], 1)
                if partial_batches:
                    joined = joined - joined.mean(0)
                    joined = joined @ torch.linalg.svd(joined, full_matrices=False)[2][:2].T
                neighbours = torch.cdist(joined, joined).argsort(1)[:, :batch]
        if code_batches:
            xs = [x[neighbours[torch.randint(train_size, (1,), generator=gen).item()]] for x in train_x]
        elif mixed_batches or partial_batches:
            near = neighbours[torch.randint(train_size, (1,), generator=gen).item()][: batch // 2]
            rest = torch.ones(train_size, dtype=torch.bool)
            rest[near] = False
            pool = torch.nonzero(rest).squeeze(1)
            idx = torch.cat([near, pool[torch.randperm(len(pool), generator=gen)[: batch - batch // 2]]])
            xs = [x[idx] for x in train_x]
        elif train_size:
            if pos + batch > train_size:
                perm, pos = torch.randperm(train_size, generator=gen), 0
            idx = perm[pos : pos + batch]
            pos += batch
            xs = [x[idx] for x in train_x]
        else:
            _, _, xs = sample(batch, rho, gs, gen, faint, style)
        loss = infonce(on_sphere(torch.stack([e(x) for e, x in zip(encs, xs)])))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == steps - 1:
            trace.append([step, round(float(loss), 4)])
    test = torch.Generator().manual_seed(20_000 + seed)
    losses = {}
    with torch.no_grad():
        if train_size:  # the loss on training batches against fresh ones, at the training batch size
            check = torch.Generator().manual_seed(40_000 + seed)
            batches = [torch.randperm(train_size, generator=check)[:batch] for _ in range(50)]
            losses["train"] = float(np.mean([float(infonce(on_sphere(torch.stack(
                [e(x[i]) for e, x in zip(encs, train_x)])))) for i in batches]))
            fresh = [sample(batch, rho, gs, check, faint, style)[2] for _ in range(50)]
            losses["fresh"] = float(np.mean([float(infonce(on_sphere(torch.stack(
                [e(x) for e, x in zip(encs, f)])))) for f in fresh]))
    _, ys, xs = sample(TEST, rho, gs, test, faint, style)
    with torch.no_grad():
        u = on_sphere(torch.stack([e(x) for e, x in zip(encs, xs)])).numpy().astype(np.float64)
    half = TEST // 2
    names = [f"He2({i + 1})" for i in range(n)] + [f"{i + 1}x{j + 1}" for i, j in itertools.combinations(range(n), 2)]
    views = []
    for v in range(2):
        y = ys[v].numpy().astype(np.float64) * np.sqrt(np.asarray(rho))  # standardized readings
        curves = np.column_stack(
            [y[:, i] ** 2 - 1 for i in range(n)] + [y[:, i] * y[:, j] for i, j in itertools.combinations(range(n), 2)]
        )
        search = GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3).fit(u[v, :half], y[:half])
        ridge = RidgeCV(alphas=np.logspace(-4, 2, 13)).fit(u[v, :half], np.column_stack([y, curves])[:half])
        linear = ridge.predict(u[v, half:])
        views.append(
            {
                "kernel_r2": r2(y[half:], search.predict(u[v, half:])),
                "kernel_settings": search.best_params_,
                "linear_r2": r2(y[half:], linear[:, :n]),
                "curves_linear_r2": dict(zip(names, r2(curves[half:], linear[:, n:]))),
            }
        )
    held = [all(views[v]["kernel_r2"][i] >= HELD for v in range(2)) for i in range(n)]
    return {
        "regime": regime,
        "rho": rho,
        "width": width,
        "seed": seed,
        "steps": steps,
        "train_size": train_size,
        "batch": batch,
        "faint": faint,
        "style": style,
        "code_batches": code_batches,
        "mixed_batches": mixed_batches,
        "partial_batches": partial_batches,
        "predicted_width": predicted_width(rho),
        "loss": trace,
        "final_losses": losses,
        "views": views,
        "held": held,
        "complete": all(held),
    }


def _job(job):
    regime, width, seed, out, steps, threads, train_size, batch, faint, style, code_batches, mixed_batches, partial = job
    torch.set_num_threads(threads)
    if out.exists():
        return f"{out.name} exists"
    result = run(regime, width, seed, steps, train_size, batch, faint, style, code_batches, mixed_batches, partial)
    out.write_text(json.dumps(result, indent=1))
    k = [min(v["kernel_r2"][i] for v in result["views"]) for i in range(len(result["rho"]))]
    tag = "" if faint == 1.0 and not style else f" a{faint} style{style}"
    return f"{regime}{tag} w{width} s{seed}: {'complete' if result['complete'] else 'incomplete'} " + " ".join(
        f"{x:.2f}" for x in k
    )


def grid(folder, jobs, threads, steps, widths, seeds, train_size, batch, regimes=None, conditions=((1.0, 0),),
         code_batches=False, mixed_batches=False, partial_batches=False):
    """Every regime x width x seed, for each (faint, style) condition; a condition other than (1, 0) goes in its own
    subfolder a{faint}_style{style} (S4)."""
    todo = []
    for faint, style in conditions:
        sub = folder if faint == 1.0 and not style and len(conditions) == 1 else folder / f"a{faint}_style{style}"
        sub.mkdir(parents=True, exist_ok=True)
        todo += [
            (r, w, s, sub / f"{r}_w{w}_s{s}.json", steps, threads, train_size, batch, faint, style, code_batches,
             mixed_batches, partial_batches)
            for r in (regimes or REGIMES)
            for w in widths
            for s in seeds
        ]
    with Pool(jobs) as pool:
        for line in pool.imap_unordered(_job, todo):
            print(line, flush=True)


def incomplete(rows, regime, width):
    return sum(not r["complete"] for r in rows if r["regime"] == regime and r["width"] == width)


def count(rows, regime, width):
    sel = [r for r in rows if r["regime"] == regime and r["width"] == width]
    return sum(r["complete"] for r in sel), len(sel)


def rules_s1(rows):
    control = all(count(rows, "A", w)[0] >= 2 for w in WIDTHS)
    b5, c5 = count(rows, "B", 5)[0], count(rows, "C", 5)[0]
    s1a = "works" if b5 <= 1 and c5 >= 2 else "fails" if c5 <= b5 else "unresolved"
    narrow = [count(rows, "B", w)[0] for w in (5, 6, 7)]
    wide = [count(rows, "B", w)[0] for w in (10, 12)]
    s1b = "works" if max(narrow) <= 1 and min(wide) >= 2 else "fails" if max(narrow) >= 2 else "unresolved"
    lost = [r for r in rows if r["regime"] == "B" and not r["complete"]]
    four = sum(not r["held"][3] for r in lost)
    s1c = "works" if lost and four >= 0.8 * len(lost) else "fails" if lost else "not testable (B never incomplete)"
    print(f"\ncontrol (A complete in 2 of 3 at every width): {'met' if control else 'NOT met: S1a-c void'}")
    print(f"S1a, the rescue (width 5: B {b5}/3, C {c5}/3): {s1a}")
    print(f"S1b, the width (B at 5-7: {narrow}, at 10 and 12: {wide}): {s1b}")
    print(f"S1c, which factor (factor 4 lost in {four} of B's {len(lost)} incomplete codes): {s1c}")


def rules_s2(rows):
    at5 = {r: incomplete(rows, r, 5) for r in REGIMES}
    total = at5["A"] + at5["B"] + at5["C"]
    s0 = "works" if total >= 3 else "fails" if total == 0 else "unresolved"
    print(f"\nS2-0, do failures appear (width 5, incomplete: A {at5['A']}, B {at5['B']}, C {at5['C']} of 6 each): {s0}")
    if s0 == "works":
        b, a, c = at5["B"], at5["A"], at5["C"]
        s2a = "works" if b >= a + 3 and b >= c + 3 else "fails" if b <= max(a, c) + 1 else "unresolved"
        print(f"S2a, does the ranking decide (B {b} against A {a} and C {c}): {s2a}")
    else:
        print("S2a, does the ranking decide: not read (S2-0 did not work)")
    pooled5 = sum(at5.values())
    pooled10 = sum(incomplete(rows, r, 10) for r in REGIMES)
    if pooled5 >= 3:
        print(f"S2b, does width fix it (incomplete at 5: {pooled5}, at 10: {pooled10}): "
              + ("works" if pooled10 <= 0.5 * pooled5 else "fails"))
    else:
        print(f"S2b, does width fix it: not read (width 5 has {pooled5} incomplete codes)")
    lost = [r for r in rows if not r["complete"]]
    weakest = sum((not r["held"][3]) if r["regime"] != "D" else (not all(r["held"][1:])) for r in lost)
    s2c = "works" if lost and weakest >= 0.8 * len(lost) else "fails" if lost else "not testable (no incomplete code)"
    print(f"S2c, which factor (the weakest lost in {weakest} of {len(lost)} incomplete codes): {s2c}")
    sel = [r for r in rows if r.get("final_losses")]
    if sel:
        tr = np.mean([r["final_losses"]["train"] for r in sel])
        fr = np.mean([r["final_losses"]["fresh"] for r in sel])
        print(f"\n   described: InfoNCE at batch 32, training batches {tr:.3f} against fresh ones {fr:.3f} (mean of all runs)")


def report(folder):
    rows = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*_w*_s*.json"))]
    finite = any(r.get("train_size") for r in rows)
    widths = sorted({r["width"] for r in rows})
    title = "S2 (2,000 training subjects, batch 32)" if finite else "S1 (fresh samples, batch 256)"
    print(f"== Spectral check {title}: complete codes per regime and width (held: kernel R2 >= .5 in both views)")
    print("   regime  rho                       predicted  " + "  ".join(f"w{w:<3d}" for w in widths))
    for regime, rho in REGIMES.items():
        cells = []
        for w in widths:
            k, t = count(rows, regime, w)
            cells.append(f"{k}/{t} " if t else "  -  ")
        print(f"   {regime}       {str(rho):25s} {predicted_width(rho):^9d}  " + "  ".join(cells))
    print("\n   each factor's reading, min over views, mean over seeds (R2):")
    for regime in REGIMES:
        line = []
        for w in widths:
            sel = [r for r in rows if r["regime"] == regime and r["width"] == w]
            if sel:
                line.append(f"w{w} " + " ".join(
                    f"{np.mean([min(v['kernel_r2'][i] for v in r['views']) for r in sel]):.2f}" for i in range(4)
                ))
        print(f"   {regime}: " + " | ".join(line))
    (rules_s2 if finite else rules_s1)(rows)
    print(f"\n   described: the degree-2 curves' linear R2 from the code (mean over seeds and views), width {max(widths)}")
    for regime in REGIMES:
        sel = [r for r in rows if r["regime"] == regime and r["width"] == max(widths)]
        if sel:
            names = list(sel[0]["views"][0]["curves_linear_r2"])
            means = {k: np.mean([v["curves_linear_r2"][k] for r in sel for v in r["views"]]) for k in names}
            print(f"   {regime} w{max(widths)}: " + " ".join(f"{k} {x:.2f}" for k, x in means.items()))


def report4(folder):
    """S4's rules (HANDOFF section 5) over the subfolders a{faint}_style{style}, regime A, widths 5 and 8."""
    conds = {}
    for sub in sorted(Path(folder).glob("a*_style*")):
        rows = [json.loads(p.read_text()) for p in sub.glob("*_w*_s*.json")]
        if rows:
            conds[(float(rows[0].get("faint", 1.0)), int(rows[0].get("style", 0)))] = rows
    print("== Faint factor check S4 (regime A, 2,000 subjects, batch 32): complete codes of 6 seeds; factor 4's reading")
    print("   enters each view's input multiplied by a; style = independent inputs per view")
    print("   a     style  w5     w8     | factor 4's R2 at w5, w8 (min over views, mean over seeds)")
    for (a, st), rows in sorted(conds.items(), key=lambda x: (-x[0][0], x[0][1])):
        cells, f4 = [], []
        for w in (5, 8):
            sel = [r for r in rows if r["width"] == w]
            cells.append(f"{sum(r['complete'] for r in sel)}/{len(sel)}")
            f4.append(np.mean([min(v["kernel_r2"][3] for v in r["views"]) for r in sel]) if sel else float("nan"))
        print(f"   {a:<5} {st:<6d} {cells[0]:<6} {cells[1]:<6} | {f4[0]:.2f}, {f4[1]:.2f}")

    def inc(a, st, w):
        rows = [r for r in conds.get((a, st), []) if r["width"] == w]
        return sum(not r["complete"] for r in rows), len(rows)

    c_inc, c_n = inc(1.0, 0, 5)
    control = c_n > 0 and c_n - c_inc >= 5
    print(f"\nS4-0, the control (a 1, no style, width 5: {c_n - c_inc}/{c_n} complete): "
          + ("met" if control else "NOT met: S4a-c void"))
    (i0, n0), (i4, n4) = inc(0.1, 0, 5), inc(0.1, 4, 5)
    s4a = "works" if max(i0, i4) >= 2 else "fails" if i0 + i4 == 0 else "unresolved"
    print(f"S4a, does faintness cause failures (a .1, width 5, incomplete: no style {i0}/{n0}, style {i4}/{n4}): {s4a}")
    w5, w8 = i0 + i4, inc(0.1, 0, 8)[0] + inc(0.1, 4, 8)[0]
    if w5 >= 2:
        print(f"S4b, does width fix it (a .1, incomplete at width 5: {w5}, at 8: {w8}): "
              + ("works" if w8 <= 0.5 * w5 else "fails"))
    else:
        print(f"S4b, does width fix it: not read (width 5 has {w5} incomplete codes at a .1)")
    lost = [r for rows in conds.values() for r in rows if not r["complete"]]
    four = sum(not r["held"][3] for r in lost)
    s4c = "works" if lost and four >= 0.8 * len(lost) else "fails" if lost else "not testable (no incomplete code)"
    print(f"S4c, which factor (factor 4 lost in {four} of {len(lost)} incomplete codes): {s4c}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--regime", choices=list(REGIMES), required=True)
    r.add_argument("--width", type=int, required=True)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--steps", type=int, default=STEPS)
    r.add_argument("--train-size", type=int, default=0, help="a fixed training set of this many subjects (0: fresh)")
    r.add_argument("--batch", type=int, default=BATCH)
    g = sub.add_parser("grid")
    g.add_argument("out_dir", type=Path)
    g.add_argument("--jobs", type=int, default=4)
    g.add_argument("--threads", type=int, default=2)
    g.add_argument("--steps", type=int, default=STEPS)
    g.add_argument("--widths", type=int, nargs="+", default=list(WIDTHS))
    g.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    g.add_argument("--train-size", type=int, default=0)
    g.add_argument("--batch", type=int, default=BATCH)
    g.add_argument("--regimes", nargs="+", choices=list(REGIMES), default=None)
    g.add_argument("--faint", type=float, nargs="+", default=[1.0], help="S4: factor 4's input multipliers")
    g.add_argument("--style", type=int, nargs="+", default=[0], help="S4: style inputs per view")
    g.add_argument("--code-batches", action="store_true", help="S4-cb: neighbour batches on the code (needs --train-size)")
    g.add_argument("--mixed-batches", action="store_true", help="S7b: half neighbours, half random (needs --train-size)")
    g.add_argument("--partial-batches", action="store_true", help="S9: mixed, neighbours on the top 2 directions")
    s = sub.add_parser("report")
    s.add_argument("out_dir", type=Path)
    s4 = sub.add_parser("report4")
    s4.add_argument("out_dir", type=Path)
    a = p.parse_args()
    if a.command == "run":
        result = run(a.regime, a.width, a.seed, a.steps, a.train_size, a.batch)
        a.out.write_text(json.dumps(result, indent=1))
        print(json.dumps({k: result[k] for k in ("regime", "width", "seed", "held", "complete", "loss", "final_losses")}))
    elif a.command == "grid":
        conditions = tuple(itertools.product(a.faint, a.style))
        if (a.code_batches or a.mixed_batches or a.partial_batches) and not a.train_size:
            raise SystemExit("--code-batches and --mixed-batches need --train-size")
        grid(a.out_dir, a.jobs, a.threads, a.steps, a.widths, a.seeds, a.train_size, a.batch, a.regimes, conditions,
             a.code_batches, a.mixed_batches, a.partial_batches)
    elif a.command == "report4":
        report4(a.out_dir)
    else:
        report(a.out_dir)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    sys.exit(main())
