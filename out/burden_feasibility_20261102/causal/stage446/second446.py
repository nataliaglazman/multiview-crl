"""Stage 446, the second look: saved results of stages 434 and 361 again, and the main graph and the style test worked out apart from engine446.

  python second446.py O --adni A --anchors .. --manifest .. --freesurfer .. --jobs J
"""
import argparse
import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.linalg import subspace_angles
from scipy.stats import f as F

import brain434 as B
import engine446 as E
import parcels446 as P

G = P.G


def repeat434(a):
    """Stage 434's own graph of the usual contrastive network (seed 42, unseen people) with its tables, and with engine446: saved p values, and the same skeleton."""
    d, K = B.cohort(a.adni / "stage434"), json.loads((a.adni / "stage434/pilot.json").read_text())["chosen"]
    use = B.set_of(d, "blood", "unseen", "two")
    nodes, base = B.table_of(d, "blood", use, "two")
    x = B.take(a.adni / "stage434/local/block_c42.npz")["train"][use][:, :K]
    old = B.take(a.adni / "stage434/local/real_blood_unseen_main_c42.npz")
    his = B.summary(B.Tables(nodes, x, base))
    t = E.Graph([*nodes, x], base, len(nodes) - 1)
    m, brain = len(nodes), []
    for i in range(2, m):
        sets = np.array(B.supersets(0b11, [j for j in range(2, m - 1) if j != i]))
        p = t.p(i, m, sets)
        brain.append([p[0], p.max()])
    # engine446's PC with cognition never adjusted for: put it last but one, as stage 434 does
    steps, _ = E.pc(E.Graph([*nodes[:-1], x, nodes[-1]], base, len(nodes) - 1), roots=(0, 1, 2), sink=len(nodes))
    order = [*range(m - 1), m, m - 1]
    mine = steps[-1][np.ix_(order, order)]
    return {"stage 434's program, largest difference": float(np.abs(his[0] - old["brain"]).max()), "this stage's tests, largest difference": float(np.abs(np.array(brain) - old["brain"][:, :2]).max()),
            "links that differ": int((mine != old["pc"])[np.triu_indices(m + 1, 1)][[not (i < 3 and j < 3) for i, j in combinations(range(m + 1), 2)]].sum())}


def repeat361(a):
    """Stage 361's group rule on its own codes and people: p-tau217 and NfL, T1, both versions."""
    import graph320 as G320
    import graph322 as N
    import group_regions as M
    import score263 as S263

    p, bank = N.cohort(a), a.adni / "bank_n4_96"
    n_train = len(np.load(bank / "train_ids.npy", allow_pickle=True))
    codes = [G320.cut(S263.load_code(a.adni / G320.CODES["R"][0].format(s), bank), G320.K, n_train)[0][0] for s in G320.SEEDS]
    saved, out = json.loads((a.adni / "stage361/score.json").read_text())["markers"], {}
    for m in ("ptau217", "nfl"):
        v = p.markers[:, list(N.MARKERS).index(m)]
        use = np.isfinite(v)
        for test in ("plain", "sensitive"):
            named, q = M.name_groups([c[p.rows[use]] for c in codes], N.normal_scores(v[use])[:, None], p.z[use], k=G320.K, test=test)
            old = saved[m]["T1"][test]
            out[f"{m} {test}"] = {"the same parcels": np.flatnonzero(named[0]).tolist() == old["group"], "p": float(f"{q[0]:.3g}"), "saved p": old["p"]}
    return out


def left(v, w):
    return v - w @ np.linalg.lstsq(w, v, rcond=None)[0]


def by_regressions(job):
    """causal-learn's own search, each test a pair of regressions."""
    from causallearn.utils.PCUtils.SkeletonDiscovery import skeleton_discovery

    name, graph, cut, deep = job
    use, more, base, _ = P.setting(graph)
    nodes, seen = P.parcels(name, use, cut) + more, {}
    last, roots = len(nodes) - 1, {G, G + 1, G + 2}

    class Test:
        method = "blocks"

        def __call__(self, x, y, given=()):
            given = tuple(sorted(int(j) for j in given or ()))
            if last in given or {int(x), int(y)} <= roots:
                return 0.0
            key = (*sorted((int(x), int(y))), given)
            if key not in seen:
                Z = np.column_stack([base, *(nodes[j] for j in given)])
                rank = np.linalg.matrix_rank(Z)
                X, Y = left(nodes[key[0]], Z), left(nodes[key[1]], Z)
                a_, b_ = X.shape[1], Y.shape[1]
                r2 = np.cos(subspace_angles(X, Y)) ** 2
                lam, w = np.prod(1 - r2), a_ * a_ + b_ * b_ - 5
                t = np.sqrt((a_ * a_ * b_ * b_ - 4) / w) if w > 0 and a_ * b_ > 2 else 1.0
                df = (len(use) - rank - (a_ + b_ + 1) / 2) * t - a_ * b_ / 2 + 1
                u = lam ** (1 / t)
                seen[key] = float(F.sf((1 - u) / u * df / (a_ * b_), a_ * b_, df))
            return seen[key]

    g = skeleton_discovery(np.zeros((len(nodes), len(nodes))), E.ALPHA, Test(), stable=True, show_progress=False, max_k=deep).G.graph
    his = (g != 0) | (g.T != 0)
    t = E.Graph(nodes, base, deep)
    worst = max(abs(v - float(t.p(q[0], q[1], np.array([sum(1 << j for j in q[2])]))[0])) for q, v in seen.items())
    return f"{name}|{graph}", his.astype(int).tolist(), {"tests": len(seen), "largest difference in p": worst}


def across_again(job):
    """The across-scan test by two-stage least squares on the people's own numbers, for random pairs and sets."""
    from scipy.stats import chi2
    name, graph, cut, deep = job
    use, more, base, _ = P.setting(graph)
    x1, x2 = P.parcels(f"{name}/across", use, cut)
    one, two = [left(v, base) for v in [*x1, *more]], [left(v, base) for v in [*x2, *more]]
    t, r, worst, rank = P.graph_of((x1, x2), more, base, deep), np.random.default_rng([446, 11]), 0.0, np.linalg.matrix_rank(base)
    def way(a_, b_, own, other):  # noqa: E306, a_ with own's part taken out, found through other; b_ the other way round
        if own is not None:
            a_ = a_ - own @ np.linalg.lstsq(other @ np.linalg.lstsq(other, own, rcond=None)[0], a_, rcond=None)[0]
            b_ = b_ - other @ np.linalg.lstsq(own @ np.linalg.lstsq(own, other, rcond=None)[0], b_, rcond=None)[0]
        k, q = a_.shape[1], b_.shape[1]
        # the leftovers' own means are zero already, so angles between their spans are canonical correlations
        r2 = np.cos(subspace_angles(a_, b_)) ** 2
        return chi2.sf(-(len(use) - rank - (0 if own is None else own.shape[1]) - (k + q + 1) / 2) * np.log1p(-r2).sum(), k * q)
    for _ in range(300):
        i, j, *s = r.permutation(len(one))[: 2 + r.integers(0, deep + 1)]
        S1, S2 = (np.column_stack([v[z] for z in s]) if s else None for v in (one, two))
        p = min(1, 2 * min(way(two[i], one[j], S2, S1), way(one[i], two[j], S1, S2)))
        worst = max(worst, abs(p - float(t.p(i, j, np.array([sum(1 << int(z) for z in s)]))[0])))
    return f"{name}|{graph}", worst


def style_again(job):
    """The strengths of every pair by canonical correlations of leftovers, one pair at a time; and for 200 random sets the joined p values."""
    name = job
    use, base = P.style_people(P.STYLE[0])
    x, k = P.D.code[name][f"main|{P.K_SCAN}"][:, :, use], P.K_SCAN
    out = np.zeros((2, 4, 120))
    for b in (0, 1):
        for q, (i, j) in enumerate(combinations(range(G), 2)):
            Z = base if b == 0 else np.column_stack([base, *(x[v, g] for v in (0, 1) for g in range(G) if g not in (i, j))])
            df = len(use) - np.linalg.matrix_rank(Z)
            for z, (s, t) in enumerate(((0, 0), (1, 1), (0, 1), (1, 0))):
                r2 = (np.cos(subspace_angles(left(x[s, i], Z), left(x[t, j], Z))) ** 2).mean()
                out[b, z, q] = 1 - (1 - r2) * df / (df - k)
    mine = P.one_scan(x, base)
    v = [P.summary(out[0], out[1]), P.summary(mine[0], mine[1])]
    return name, float(max(np.abs(out[0] - mine[0]).max(), np.abs(out[1] - mine[1]).max(), np.abs(v[0] - v[1]).max()))


def main():
    q = argparse.ArgumentParser()
    q.add_argument("o", type=Path)
    for n in ("--adni", "--anchors", "--manifest", "--freesurfer"):
        q.add_argument(n, required=True, type=Path)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    a.code, t0 = Path(__file__).resolve().parents[1], time.time()
    P.load(a)
    out = {"stage 434 again": repeat434(a)}
    if not P.TRIAL:
        out["stage 361 again"] = repeat361(a)
    c = json.loads((a.o / "choice.json").read_text())
    graphs = P.go_with(by_regressions, [(n, g, c["cut"], c["deep"]) for n in ("contrastive_42/T1", "autoencoder_42/T1", "autoencoder_42/FLAIR") for g in ("unseen", "everyone")], a.jobs)
    real = json.loads((a.o / "real.json").read_text())["graphs"]
    out["graphs by regressions and causal-learn"] = {}
    for key, his, more in graphs:
        n, g = key.split("|")
        out["graphs by regressions and causal-learn"][key] = {**more, "links that differ": int(np.triu(np.array(his) != np.array(real[g]["codes"][n]["links"]), 1).sum())}
    out["style strengths, largest difference"] = dict(P.go_with(style_again, ["contrastive_42", "autoencoder_42"], a.jobs))
    out["across scans by two-stage least squares, largest difference in p"] = dict(P.go_with(across_again, [(n, g, c["cut"], c["deep"]) for n in ("contrastive_42", "autoencoder_42") for g in ("unseen", "unseen, site and settings")], a.jobs))
    s = out["stage 434 again"]
    out["ok"] = bool(all(v < 1e-6 for q_, v in s.items() if "difference" in q_) and s["links that differ"] == 0 and all(v["links that differ"] == 0 and v["largest difference in p"] < 1e-6 for v in out["graphs by regressions and causal-learn"].values())
                     and max(out["style strengths, largest difference"].values()) < 1e-6 and max(out["across scans by two-stage least squares, largest difference in p"].values()) < 1e-6 and all(v["the same parcels"] and abs(v["p"] / v["saved p"] - 1) < .01 for v in out.get("stage 361 again", {}).values()))
    B.write(a.o / "second.json", out)
    print("SECOND", json.dumps(out), round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
