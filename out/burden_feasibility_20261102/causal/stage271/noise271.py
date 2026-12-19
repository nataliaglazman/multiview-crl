"""Stage 271's checks before its rules (19 Dec), on true factors and made-up data only: no head is trained on any bank
input and no code is read here.

  null    the bank's true factors at the real numbers (2,000 fitting, 1,000 reading): per pair of Codex's table (step A's
          sets at .10), the exact intersection z_S read for its shared factors' w targets and its one-parcel factors'
          r targets. How far a perfect intersection sits from the rule's lines.
  leak    the same with one unit added that carries a one-parcel factor at strength s (z_k + noise): where the clean
          rule starts to see a leak.
  toy     the heads on a made-up causal model (six factors, six regions, not the bank's), to fix training settings
          before the gate: the share of pairs recovered by the stage's own verdict.

    python noise271.py null|leak|toy OUT_JSON [--jobs 12] [--device cuda]
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core271 as K  # noqa: E402


def leaky(x):
    return np.where(x > 0, x, 0.2 * x)


def null_pair(i, j, sets, res, z_te, extra=None, seed=0):
    st = K.status_from_sets(sets)
    shared, unique = K.pair_truth(st[i], st[j])
    rng = np.random.default_rng(seed)
    feats = res.s_test[:, list(shared)]
    out = {"pair": [i, j], "shared": shared, "unique": unique}
    tg = [res.w(k, shared) for k in shared] + [res.r(k, shared) for k in unique]
    if extra is not None and unique:
        k, s = unique[0], extra
        leak = res.s_test[:, k] + rng.standard_normal(len(z_te)) * (1.0 / s if s > 0 else 1e6)
        feats = np.column_stack([feats, leak])
        out["leak_factor"], out["strength"] = int(k), float(s)
    if not shared:
        return out
    r2 = K.kernel_r2_multi(feats, np.column_stack(tg))
    out["w"] = {int(k): float(v) for k, v in zip(shared, r2[: len(shared)])}
    out["r"] = {int(k): float(v) for k, v in zip(unique, r2[len(shared):])}
    return out


def run_null(out, jobs, strengths=None):
    sets = K.step_a_sets()
    z_tr, z_te = K.factors("train"), K.factors("test")
    rz = K.Residualizer(z_tr, z_te)
    st = K.status_from_sets(sets)
    rz.fill([g for i, j in K.pairs() for g in rz.needed(*K.pair_truth(st[i], st[j]))], jobs)
    if strengths is None:
        res = Parallel(n_jobs=jobs)(delayed(null_pair)(i, j, sets, rz, z_te) for i, j in K.pairs())
        w = [v for r in res for v in r.get("w", {}).values()]
        rr = [v for r in res for v in r.get("r", {}).values()]
        summary = {"w_min": min(w), "w_median": float(np.median(w)), "r_max": max(rr) if rr else None,
                   "r_median": float(np.median(rr)) if rr else None, "r_p95": float(np.percentile(rr, 95)) if rr else None,
                   "pairs_with_unique": sum(bool(r["unique"]) for r in res)}
    else:
        leaky_pairs = [(i, j) for i, j in K.pairs() if K.pair_truth(*(K.status_from_sets(sets)[c] for c in (i, j)))[1]]
        res = Parallel(n_jobs=jobs)(delayed(null_pair)(i, j, sets, rz, z_te, s, seed)
                                    for s in strengths for seed, (i, j) in enumerate(leaky_pairs))
        summary = {}
        for s in strengths:
            vals = [r["r"][r["leak_factor"]] for r in res if r.get("strength") == s]
            summary[str(s)] = {"median": float(np.median(vals)), "min": float(min(vals)), "max": float(max(vals)),
                               "share_caught": float(np.mean(np.array(vals) >= K.LINE)), "n": len(vals)}
    Path(out).write_text(json.dumps({"summary": summary, "pairs": res}, indent=1, default=int))
    print(json.dumps(summary, indent=1))


# --- the toy ------------------------------------------------------------------------------------------------------

TOY_SETS = {"R1": (0, 1, 2, 4), "R2": (0, 1, 3, 4), "R3": (0, 2, 3, 4), "R4": (0, 4, 5), "R5": (0, 1, 4, 5), "R6": (0, 4)}


def toy_factors(n, rng):
    """a -> b -> c, a -> d, e alone, c -> f; children leaky_relu(weighted parent) + .4 noise, like the bank."""
    a, e = rng.standard_normal(n), rng.standard_normal(n)
    b = leaky(1.2 * a) + 0.4 * rng.standard_normal(n)
    c = leaky(-1.0 * b) + 0.4 * rng.standard_normal(n)
    d = leaky(0.9 * a) + 0.4 * rng.standard_normal(n)
    f = leaky(1.1 * c) + 0.4 * rng.standard_normal(n)
    return np.column_stack([a, b, c, d, e, f])


def oracle_inputs(z_tr, z_te, sets, rng, gamma=1.0, noise=0.1, width=8):
    """Per region: its factors (standardized by training statistics), padded to ``width`` with zeros, a random
    rotation, stage 249's flow at ``gamma``, then two views with independent N(0, noise^2) per unit; standardized by
    training statistics per view. Returns {region: (train (2, n, w), test (2, n, w))}."""
    mu, sd = z_tr.mean(0), z_tr.std(0)
    out = {}
    for c, s in sets.items():
        fwd, _ = K.make_flow(rng, width, gamma)
        q, _ = np.linalg.qr(rng.standard_normal((width, width)))
        views = []
        for z in (z_tr, z_te):
            x = np.zeros((len(z), width))
            x[:, : len(s)] = ((z - mu) / sd)[:, list(s)]
            x = fwd(x @ q)
            views.append(np.stack([x + noise * rng.standard_normal(x.shape) for _ in range(2)]))
        m, v = views[0].mean(1, keepdims=True), views[0].std(1, keepdims=True)
        out[c] = ((views[0] - m) / v, (views[1] - m) / v)
    return out


def read_pairs(emb, pair_list, truths, res, input_reads, jobs):
    """Reads each pair's four codes (2 sides x 2 views) and applies the verdict. emb[p][side][view] -> (n, d)."""
    def one(p):
        shared, unique = truths[p]
        if not shared:
            return None
        tg = np.column_stack([res.w(k, shared) for k in shared] + [res.r(k, shared) for k in unique])
        reads = []
        for side in range(2):
            for v in range(2):
                r2 = K.kernel_r2_multi(emb[p][side][v], tg)
                reads.append({**{k: float(x) for k, x in zip(shared, r2[: len(shared)])},
                              **{k: float(x) for k, x in zip(unique, r2[len(shared):])}})
        return reads

    reads = Parallel(n_jobs=jobs)(delayed(one)(p) for p in range(len(pair_list)))
    verdicts = []
    for p, r in enumerate(reads):
        if r is None:
            verdicts.append(None)
            continue
        shared, unique = truths[p]
        verdicts.append(K.pair_verdict(shared, unique, r, {k: input_reads[p][k] for k in shared}))
    return reads, verdicts


def input_w_reads(inputs_te, pair_list, truths, res, jobs):
    """Per pair and shared factor, the inputs' weakest read of w_k (two parcels x two views)."""
    jobs_list = []
    for p, (i, j) in enumerate(pair_list):
        shared, _ = truths[p]
        if shared:
            for c in (i, j):
                for v in range(2):
                    jobs_list.append((p, c, v))

    def one(p, c, v):
        shared, _ = truths[p]
        tg = np.column_stack([res.w(k, shared) for k in shared])
        return p, K.kernel_r2_multi(inputs_te[c][v], tg)

    out = [dict() for _ in pair_list]
    for p, r2 in Parallel(n_jobs=jobs)(delayed(one)(*a) for a in jobs_list):
        shared, _ = truths[p]
        for k, x in zip(shared, r2):
            out[p][k] = min(out[p].get(k, np.inf), float(x))
    return out


def run_toy(out, jobs, device, settings):
    import heads271 as H

    rng = np.random.default_rng(271)
    z_tr, z_te = toy_factors(2000, rng), toy_factors(1000, rng)
    inputs = oracle_inputs(z_tr, z_te, TOY_SETS, rng)
    tr = {c: v[0] for c, v in inputs.items()}
    te = {c: v[1] for c, v in inputs.items()}
    res = K.Residualizer(z_tr, z_te)
    st = K.status_from_sets(TOY_SETS, 6)
    pair_list = list(itertools.combinations(sorted(TOY_SETS), 2))
    truths = [K.pair_truth(st[i], st[j]) for i, j in pair_list]
    res.fill([g for s, u in truths for g in res.needed(s, u)], jobs)
    inp = input_w_reads(te, pair_list, truths, res, jobs)
    report = {"sets": TOY_SETS, "pairs": pair_list, "truths": truths, "runs": []}
    for prm in settings:
        for seed in (0, 1):
            t0 = time.time()
            model, losses = H.train(tr, pair_list, [len(s) + prm.get("extra", 1) for s, _ in truths], seed, device,
                                    steps=prm["steps"], lr=prm["lr"], temperature=prm["tau"], hidden=prm["hidden"])
            emb = H.embed(model, te, pair_list, device)
            t1 = time.time()
            reads, verdicts = read_pairs(emb, pair_list, truths, res, inp, jobs)
            rec = [v[0] for v in verdicts if v is not None]
            row = {"settings": prm, "seed": seed, "recovered": int(sum(rec)), "of": len(rec), "train_s": t1 - t0,
                   "read_s": time.time() - t1, "loss_median": float(np.median(losses)),
                   "missing": [v[1] for v in verdicts], "leaking": [v[2] for v in verdicts], "reads": reads}
            report["runs"].append(row)
            print(prm, "seed", seed, f"recovered {sum(rec)} of {len(rec)}", f"train {t1 - t0:.0f}s",
                  f"read {time.time() - t1:.0f}s", "missing", [m for m in row["missing"] if m],
                  "leaking", [m for m in row["leaking"] if m], flush=True)
    report["input_reads"] = inp
    Path(out).write_text(json.dumps(report, indent=1, default=int))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("null", "leak", "toy"))
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.what == "null":
        run_null(a.out, a.jobs)
    elif a.what == "leak":
        run_null(a.out, a.jobs, strengths=[0.25, 0.5, 1.0, 2.0])
    else:
        settings = [{"steps": 3000, "lr": 1e-3, "tau": 0.1, "hidden": 128},
                    {"steps": 1500, "lr": 1e-3, "tau": 0.1, "hidden": 128},
                    {"steps": 3000, "lr": 1e-3, "tau": 0.2, "hidden": 128},
                    {"steps": 3000, "lr": 1e-3, "tau": 0.1, "hidden": 128, "extra": 3}]
        run_toy(a.out, a.jobs, a.device, settings)


if __name__ == "__main__":
    main()
