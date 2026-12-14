"""Stage 145 step B under revision 1: where the M10 pieces are lost (described only, read after the result; no rule).

Recomputes each crop's subspace with region_map's own functions on the ten M10 codes and prints: the per-piece spread
behind the medians, the principal-angle cosines the .9 line cuts (V-L, and the four-way chain brain's piece needs), how
much of T survives peeling for temporal, and what the rank after the chosen one would add for L and T.
"""

import json
import sys
from pathlib import Path

import numpy as np
import region_map as R

HERE = Path(__file__).resolve().parent
CAUSAL = HERE.parent
F = R.F


def bases_of(zw, pcs, view):
    bases, curves = {}, {}
    for c in F.CROPS:
        y = pcs[f"{c}_{R.OTHER[view]}"]
        r2, rank = R.rrr_rank(zw, y)
        bases[c] = R.subspace(zw, y, rank)
        curves[c] = (np.asarray(r2), rank)
    return bases, curves


def chain(bases, order):
    """The largest cosine at each step of region_map.common, in the signature's order."""
    current, out = bases[order[0]], []
    for c in order[1:]:
        if current.shape[1] == 0:
            out.append(None)
            continue
        p, s, _ = np.linalg.svd(current.T @ bases[c], full_matrices=False)
        out.append(float(s[0]))
        current = current @ p[:, s >= R.COSINE]
    return out


def main():
    record = json.loads((HERE / "region_map_r1_codes.json").read_text())
    pcs = dict(np.load(R.PCS))
    step_a = json.loads(R.STEP_A.read_text())
    pieces = step_a["pieces"]
    m10 = [c for c in record["codes"] if c["family"] == "M10"]
    lines = ["== Stage 145 step B, revision 1: where the M10 pieces are lost (described, read after the result)"]
    lines.append("-- per piece over the 20 code-views: dims, coverage, purity (min / median / max), whole (median)")
    for i, p in enumerate(pieces):
        rows = [c["views"][v]["pieces"][i] for c in m10 for v in F.VIEWS]

        def spread(key):
            x = [r[key] for r in rows if r[key] is not None]
            return f"{min(x):.2f}/{np.median(x):.2f}/{max(x):.2f} (n {len(x)})" if x else "none"

        dims = np.bincount([r["dims"] for r in rows])
        lines.append(f"   {' + '.join(p['factors']):24s} dims {dict(enumerate(dims.tolist()))}  coverage "
                     f"{spread('coverage')}  purity {spread('purity')}  whole {np.median([r['whole'] for r in rows]):.2f}"
                     f"  passing coverage {sum(r['coverage'] is not None and r['coverage'] >= R.COVERAGE for r in rows)}"
                     f"  purity {sum(r['purity'] is not None and r['purity'] >= R.PURITY for r in rows)}")
    lines.append("-- recomputed subspaces (ranks checked against the JSON), per code and view")
    lines.append("   V-L cosines (step A: brain and ventricle shared) | brain's chain over its signature | temporal: T's "
                 "directions' lengths after peeling (keep .5) | R2 gain of the next rank for L and T")
    brain = pieces[0]
    t_index = next(i for i, p in enumerate(pieces) if p["factors"] == ["temporal"])
    gains = {"L": [], "T": []}
    vl = []
    for c in m10:
        bundle = np.load(CAUSAL / c["bundle"], allow_pickle=True)
        for v in F.VIEWS:
            zw = R.whiten(bundle[R.EMB[v]], R.REVISIONS[1])
            bases, curves = bases_of(zw, pcs, v)
            ranks = {k: curves[k][1] for k in F.CROPS}
            if ranks != {k: c["views"][v]["crops"][k]["rank"] for k in F.CROPS}:
                sys.exit(f"{c['bundle']} {v}: recomputed ranks {ranks} differ from the JSON's")
            cos = np.linalg.svd(bases["V"].T @ bases["L"], compute_uv=False)
            vl.append(cos[:2])
            steps = chain(bases, brain["signature"])
            found = R.find_pieces(bases, pieces)
            up = [found[j] for j, q in enumerate(pieces[:t_index])
                  if set(q["signature"]) > set(pieces[t_index]["signature"])]
            inter = R.common([bases[k] for k in pieces[t_index]["signature"]])
            if up:
                u, s, _ = np.linalg.svd(np.concatenate(up, 1), full_matrices=False)
                a = u[:, s > 1e-9]
                inter = inter - a @ (a.T @ inter)
            left = np.linalg.svd(inter, compute_uv=False) if inter.shape[1] else np.zeros(0)
            g = {}
            for k in ("L", "T"):
                r2, rank = curves[k]
                g[k] = float(r2[rank] - r2[rank - 1]) if rank < len(r2) else float("nan")
                gains[k].append(g[k])
            fmt = lambda xs: " ".join("-" if x is None else f"{x:.2f}" for x in xs)
            lines.append(f"   s{c['seed']} {v:5s} ranks {' '.join(f'{k}{ranks[k]}' for k in F.CROPS)} | V-L {fmt(cos[:2])}"
                         f" | brain {'-'.join(brain['signature'])}: {fmt(steps)} | temporal {fmt(left.tolist())}"
                         f" | gain L {g['L']:+.4f} T {g['T']:+.4f}")
    vl = np.array(vl)
    lines.append(f"-- V-L: first cosine median {np.median(vl[:, 0]):.2f}, second {np.median(vl[:, 1]):.2f}; "
                 f"at least .9: first {int((vl[:, 0] >= R.COSINE).sum())} of {len(vl)}, second "
                 f"{int((vl[:, 1] >= R.COSINE).sum())}")
    for k in ("L", "T"):
        lines.append(f"-- {k}: the next rank adds a median {np.median(gains[k]):+.4f} of held-out R2 (tolerance "
                     f"{R.TOLERANCE})")
    lines += ceiling(pcs, step_a)
    lines += linearity(m10)
    text = "\n".join(lines)
    print(text)
    (HERE / "r1_check.txt").write_text(text + "\n")


def ceiling(pcs, step_a):
    """The same map with the seven true factors as the code: linear in the factors by construction."""
    z = F.factors("test")
    zw = R.whiten(z, R.REVISIONS[1])
    targets = dict(np.load(R.TARGETS, allow_pickle=True))
    lines = ["-- ceiling: the true factors as the code (7 units, linear by construction), revision 1"]
    for view in F.VIEWS:
        v = R.score_view(zw, z, view, pcs, step_a["pieces"], step_a["above"], targets, False)
        bases, _ = bases_of(zw, pcs, view)
        cos = np.linalg.svd(bases["V"].T @ bases["L"], compute_uv=False)
        ranks = " ".join(f"{c}{v['crops'][c]['rank']}" for c in F.CROPS)
        lines.append(f"   predicting the {R.OTHER[view]} crops: ranks {ranks} | V-L cosines "
                     f"{' '.join(f'{x:.2f}' for x in cos[:2])} | overlaps "
                     + " ".join(f"{k} {n}" for k, n in v["overlaps"].items()))
        for p in v["pieces"]:
            nums = " ".join(f"{k} {'-' if p[k] is None else f'{p[k]:.2f}'}" for k in ("coverage", "purity", "whole"))
            lines.append(f"     {' + '.join(p['factors']):24s} dims {p['dims']}  {nums}  recovered {p['recovered']}")
    return lines


def linear_r2(features, target):
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_predict

    target = R.G.standardized(target.reshape(-1, 1))[:, 0]
    pred = cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 13)), R.G.standardized(features), target,
                             cv=KFold(5, shuffle=True, random_state=0))
    return float(1 - np.mean((target - pred) ** 2) / target.var())


def one_linearity(path, view):
    bundle = np.load(path, allow_pickle=True)
    code = np.asarray(bundle[R.EMB[view]], np.float64)
    z = F.factors("test")
    return [(linear_r2(code, z[:, j]), R.G.kernel_r2(code, z[:, j])) for j in range(z.shape[1])]


def linearity(m10):
    """Each factor's linear and kernel R2 from the whole M10 code (test subjects, 5 folds)."""
    from joblib import Parallel, delayed

    jobs = [(CAUSAL / c["bundle"], v) for c in m10 for v in F.VIEWS]
    out = np.array(Parallel(n_jobs=6, backend="loky")(delayed(one_linearity)(p, v) for p, v in jobs))
    lines = ["-- how linear the M10 codes are: each factor's R2 from the whole code, linear ridge / kernel ridge "
             "(median over the 20 code-views; min of linear)"]
    for j, f in enumerate(R.G.NAMES):
        lines.append(f"   {f:10s} linear {np.median(out[:, j, 0]):.2f} (min {out[:, j, 0].min():.2f})  kernel "
                     f"{np.median(out[:, j, 1]):.2f}")
    return lines


if __name__ == "__main__":
    main()
