"""Stage 289, null check N (rules in causal/stage289/NOTES.md, written 21 Dec 2026 before this code or any result):
rule B in worlds where R's whole lead over A is a bend (N_B) and in worlds where it is content A lacks (P), at this
stage's numbers of people, units and seeds.

    python sim289.py pilot OUT.json                                      # gamma_A for N_B: one world, real leads only
    python sim289.py run OUT.json --kind NB|P --draws N [--start S] [--gamma-a X]
    python sim289.py summary OUT.json --pilot PILOT.json PART.json ...   # m_B, N_B's false readings, P's pass

The worlds are stage 287's generator (sim287.world: 1,552 people, 25 shared factors at input scales 1.5 to .3, 25 per
view, 512 tanh units at gain 1.5, unit noise .1). N_B: A's codes also read 3 factors of their own (input scale 1.5), and
each A seed's top 20 components (per view) pass through its own flow at gamma_A, built as the bent copy. P: stage 287's
P (2 more shared factors at input scale 1.5, in R's codes only), with A's 3 own factors and no bend. Each world is read
as the real codes: the real leads, the bent copies of R at the grid, gamma* and Delta. Everything is made up; no ADNI
file is read.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

import core287 as C
import core289 as CB
import seed_stability as S
import sim287 as W

N, N_TRAIN, LATENT, OWN, UNITS = W.N, W.N_TRAIN, W.LATENT, W.OWN, W.UNITS
NOISE = 0.1  # stage 287's calibrated unit noise
A_OWN, A_OWN_SCALE = 3, 1.5
GAMMA_A_PILOT = (1.0, 1.5, 2.0, 3.0, 4.0)
TARGET_G, TARGET_TOL = 0.12865382240155476, 0.03  # stage 287's real curved lead
SEED0 = {"NB": 289000, "P": 289500, "pilot": 289900}
DRAWS = {"NB": 30, "P": 20}
R_LABS, A_LABS = W.ARMS["R"], W.ARMS["A"]


def world(seed, kind, gamma_a=0.0, noise=NOISE, n=N, n_train=N_TRAIN, units=UNITS, k_a=CB.K):
    """label -> (views, n, units) for both codes, and R's planted factors (P only). kind: NB or P; N0 and P0 (for the
    tests) are stage 287's N0 and P exactly (no factors of A's own, no bend)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, LATENT)) * np.geomspace(W.SCALE_HI, W.SCALE_LO, LATENT)
    own = [rng.standard_normal((n, OWN)) for _ in C.VIEWS]
    extra = rng.standard_normal((n, W.PLANT)) * W.PLANT_SCALE if kind in ("P", "P0") else None
    mine = rng.standard_normal((n, A_OWN)) * A_OWN_SCALE if kind in ("NB", "P") else None
    codes = {}
    for arm, labels in (("R", R_LABS), ("A", A_LABS)):
        for lab in labels:
            views = []
            for v in range(len(C.VIEWS)):
                parts = [z, own[v]]
                if extra is not None and arm == "R":
                    parts.append(extra)
                if mine is not None and arm == "A":
                    parts.append(mine)
                h = np.column_stack(parts)
                w = rng.standard_normal((h.shape[1], units)) / np.sqrt(h.shape[1])
                b = rng.standard_normal(units)
                views.append(np.tanh(h @ w * W.GAIN + b) + noise * rng.standard_normal((n, units)))
            codes[lab] = np.stack(views)
    if kind == "NB" and gamma_a:
        train = np.arange(n_train)
        for si, lab in enumerate(A_LABS):
            codes[lab] = np.stack([CB.bend(codes[lab][v], train, gamma_a, (1, seed, si, v), k_a)[0]
                                   for v in range(len(C.VIEWS))])
    return codes, extra


def one_draw(seed, kind, gamma_a=0.0, folds=None, bent=True, n=N, n_train=N_TRAIN, units=UNITS, k_a=CB.K):
    """One world read as the real codes: the real leads with both readers and, if bent, the bent copies' curves,
    gamma* and Delta."""
    t0 = time.time()
    codes, _ = world(seed, kind, gamma_a, n=n, n_train=n_train, units=units, k_a=k_a)
    train, new = np.arange(n_train), np.arange(n_train, n)
    folds = folds if folds is not None else S.fold_list(n)
    tg = C.targets({lab: codes[lab] for lab in R_LABS}, train, CB.K)
    predictors = dict(codes)
    plan = {p: [t for t in R_LABS if t != p] for p in R_LABS}
    plan.update({p: list(R_LABS) for p in A_LABS})
    for g in (CB.GAMMAS[1:] if bent else ()):
        for si, lab in enumerate(R_LABS):
            bl = CB.bent_label(g, lab)
            predictors[bl] = np.stack([CB.bend(codes[lab][v], train, g, (0, seed, si, v))[0]
                                       for v in range(len(C.VIEWS))])
            plan[bl] = [t for t in R_LABS if t != lab]
    ys, preds = C.cross_fits(predictors, plan, tg, folds, S.READOUTS)
    means = {ro: C.view_mean(C.pair_a(ys, preds, new, CB.K, ro)) for ro in S.READOUTS}
    real = {ro: C.g_point(means[ro], R_LABS, A_LABS)[0] for ro in S.READOUTS}
    out = {"seed": seed, "kind": kind, "gamma_a": gamma_a, "k_a": k_a, "G_R": real["kernel"],
           "G_R_linear": real["linear"], "own": CB.own_median(means["kernel"], R_LABS)}
    if bent:
        ck, cl = CB.curves(means["kernel"], R_LABS), CB.curves(means["linear"], R_LABS)
        gs, d = CB.delta(CB.GAMMAS, ck, cl, real["kernel"], real["linear"])
        out.update({"curve_kernel": ck, "curve_linear": cl, "gamma_star": gs, "delta": d})
    out["seconds"] = round(time.time() - t0, 1)
    return out


def pilot(path, k_a=CB.K):
    """One world (the same seed at every value, so only gamma_A changes), real leads only; gamma_A is the value whose
    curved lead is nearest stage 287's real one."""
    folds = S.fold_list(N)
    rows = []
    for ga in GAMMA_A_PILOT:
        d = one_draw(SEED0["pilot"], "NB", ga, folds, bent=False, k_a=k_a)
        rows.append({k: d[k] for k in ("gamma_a", "k_a", "G_R", "G_R_linear", "own", "seconds")})
        print(json.dumps(rows[-1]), flush=True)
        Path(path).write_text(json.dumps({"rows": rows}, indent=1))
    best = min(rows, key=lambda r: abs(r["G_R"] - TARGET_G))
    res = {"rows": rows, "gamma_a": best["gamma_a"], "k_a": k_a, "G_R": best["G_R"],
           "within": bool(abs(best["G_R"] - TARGET_G) <= TARGET_TOL)}
    Path(path).write_text(json.dumps(res, indent=1))
    print(f"PILOT gamma_A {res['gamma_a']} (k {k_a}): G_R {res['G_R']:+.4f}, within .03: {res['within']}", flush=True)


def run(path, kind, draws, start, gamma_a, k_a=CB.K):
    folds = S.fold_list(N)
    out = []
    for d in range(start, start + draws):
        res = one_draw(SEED0[kind] + d, kind, gamma_a if kind == "NB" else 0.0, folds, k_a=k_a)
        out.append(dict(res, draw=d))
        gs, dl = res["gamma_star"], res["delta"]
        print(f"{kind} draw {d}: G_R {res['G_R']:+.4f} (linear {res['G_R_linear']:+.4f}); gamma* "
              f"{'none' if gs is None else f'{gs:.3f}'}, Delta {'none' if dl is None else f'{dl:+.4f}'}; "
              f"{res['seconds']} s", flush=True)
        Path(path).write_text(json.dumps(out))


def stats(vals):
    vals = [x for x in vals if x is not None]
    if not vals:
        return None
    return {"median": float(np.median(vals)), "min": float(np.min(vals)), "max": float(np.max(vals)), "n": len(vals)}


def summary(path, pilot_path, parts):
    draws = [d for p in parts for d in json.loads(Path(p).read_text())]
    nb = sorted((d for d in draws if d["kind"] == "NB"), key=lambda d: d["draw"])
    pp = sorted((d for d in draws if d["kind"] == "P"), key=lambda d: d["draw"])
    for name, ds in (("NB", nb), ("P", pp)):
        idx = [d["draw"] for d in ds]
        assert idx == list(range(DRAWS[name])), (name, idx)
    m_b = CB.margin_b([d["delta"] for d in nb])
    out = {"m_B": m_b, "pilot": json.loads(Path(pilot_path).read_text()), "draws": {"NB": len(nb), "P": len(pp)}}
    for name, ds in (("NB", nb), ("P", pp)):
        words = [CB.reading(d["gamma_star"], d["delta"], m_b) for d in ds]
        rec = {"readings": dict(Counter(words)), "not_bend": words.count(CB.NOT_BEND),
               "no_gamma_star": sum(d["gamma_star"] is None for d in ds),
               "G_R": stats([d["G_R"] for d in ds]), "G_R_linear": stats([d["G_R_linear"] for d in ds]),
               "gamma_star": stats([d["gamma_star"] for d in ds]), "delta": stats([d["delta"] for d in ds]),
               "abs_delta_p95": (float(np.percentile([abs(d["delta"]) for d in ds if d["delta"] is not None], 95))
                                 if any(d["delta"] is not None for d in ds) else None),
               "deltas": [d["delta"] for d in ds], "gamma_stars": [d["gamma_star"] for d in ds]}
        out[name] = rec
    out["NB"]["passes"] = bool(out["NB"]["not_bend"] <= CB.NB_FALSE_MAX)
    out["P"]["passes"] = bool(out["P"]["not_bend"] >= CB.P_PASS)
    out["readable"] = bool(out["NB"]["passes"] and out["P"]["passes"])
    Path(path).write_text(json.dumps(out, indent=1))
    print(f"m_B {m_b:.4f}; N_B false {out['NB']['not_bend']} of {len(nb)} (passes {out['NB']['passes']}); "
          f"P 'not a bend' {out['P']['not_bend']} of {len(pp)} (passes {out['P']['passes']}); "
          f"readable {out['readable']}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pilot")
    a.add_argument("out")
    a.add_argument("--k-a", type=int, default=CB.K)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--kind", choices=("NB", "P"), required=True)
    r.add_argument("--draws", type=int, required=True)
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--gamma-a", type=float, default=0.0)
    r.add_argument("--k-a", type=int, default=CB.K)
    s = sub.add_parser("summary")
    s.add_argument("out")
    s.add_argument("--pilot", required=True)
    s.add_argument("parts", nargs="+")
    args = p.parse_args()
    if args.cmd == "pilot":
        pilot(args.out, args.k_a)
    elif args.cmd == "run":
        if args.kind == "NB" and not args.gamma_a:
            raise SystemExit("N_B needs --gamma-a (from the pilot)")
        run(args.out, args.kind, args.draws, args.start, args.gamma_a, args.k_a)
    else:
        summary(args.out, args.pilot, args.parts)


if __name__ == "__main__":
    main()
