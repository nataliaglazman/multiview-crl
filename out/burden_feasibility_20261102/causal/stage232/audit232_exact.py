"""Stage 232 check on the PC, from aggregates only (written 16 Dec while the job ran, before any ADNI result).

Fisher-z PC depends on the data only through the correlation matrix and n. A dataset built to have a seed's returned
correlation matrix (score.json's corr, n = subjects) therefore reproduces every full-sample graph of that seed:
  - all nodes: A1's graph, edge for edge (score_cov40.json; the job's gate G1 compared the same graph);
  - the composite in place of the ten scores (its correlations follow from the scores' loadings) and each score alone:
    the job's full-sample biomarkers and boxes adjacent to the target, and its kept edges;
  - each strong pair's test given tier 0 and the other scores, with causal-learn's own fisherz.

    python audit232_exact.py SCORE.json A1.json [--summary audit232_exact.txt]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "stage226", HERE.parent / "stage225"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
import score232 as S  # noqa: E402


def exact_data(corr, n, seed=232):
    """n rows whose sample correlation matrix equals corr (to rounding)."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((n, len(corr)))
    u -= u.mean(0)
    q, _ = np.linalg.qr(u)
    x = (q * math.sqrt(n - 1)) @ np.linalg.cholesky(corr).T
    assert np.allclose(np.corrcoef(x.T), corr, atol=1e-10)
    return x


def composite_corr(corr, names, scores):
    """The composite's correlation with every node: the first eigenvector w of the scores' correlation matrix, signed
    so ADAS-13's weight is positive (score232.composite), gives corr(c, x) = w'r_sx / sqrt(w'R_ss w)."""
    si = [names.index(c) for c in scores]
    rss = corr[np.ix_(si, si)]
    vals, vecs = np.linalg.eigh(rss)
    w = vecs[:, -1]
    if "adas13" in scores and w[scores.index("adas13")] < 0:
        w = -w
    return (w @ corr[si, :]) / math.sqrt(w @ rss @ w), w, float(vals[-1] / vals.sum())


def kept(edges, bio, targets):
    return [e for e in edges if e[0] in targets or e[2] in targets or e[0] in bio or e[2] in bio]


def check(rep, ref40):
    from causallearn.utils.cit import CIT

    names, n = rep["corr"]["names"], rep["subjects"]
    bio, scores = rep["biomarkers"], rep["scores"]
    base = [c for c in names if S.tier_of(c) != 2]
    lines, ok = [], True
    for s, m in rep["corr"]["by_seed"].items():
        corr = np.array(m)
        x = exact_data(corr, n)
        _, edges, _ = S.run_pc_t(x, names)
        same = edges == ref40["graphs"][s]["edges"]
        ok &= same
        lines.append(f"-- s{s}: all nodes: A1's graph {'reproduced exactly' if same else 'DIFFERS'} ({len(edges)} edges)")
        cc, w, share = composite_corr(corr, names, scores)
        if s == str(S.SEEDS[0]):
            wl = np.array([rep["structure"]["loadings"][c] for c in scores])
            dw = float(np.abs(w - wl).max())
            okw = dw < 1e-8 and abs(share - rep["structure"]["pc1_share"]) < 1e-8
            ok &= okw
            lines.append(f"-- loadings and share from the matrix equal the job's: {okw} (largest difference {dw:.1e})")
        for v in ["full", S.COG] + scores:
            if v == "full":
                c2, nm, tg = corr, names, set(scores)
            else:
                bi = [names.index(c) for c in base]
                col = cc[bi] if v == S.COG else corr[bi, names.index(v)]
                c2 = np.eye(len(bi) + 1)
                c2[:-1, :-1] = corr[np.ix_(bi, bi)]
                c2[-1, :-1] = c2[:-1, -1] = col
                nm, tg = base + [v], {v}
            xv = x if v == "full" else exact_data(c2, n)
            adj, ev, _ = S.run_pc_t(xv, nm)
            got = (S.bio_adjacent(adj, bio, tg),
                   sorted({y for e in adj for y in e if S.S226.is_box(y) and (e - {y}) & tg}), kept(ev, bio, tg))
            job = rep["variants"][s][v]
            want = (job["full_biomarkers"], job["full_boxes"], job["full_edges"])
            same = [list(map(list, got[2])) == want[2], list(got[0]) == list(want[0]), list(got[1]) == list(want[1])]
            ok &= all(same)
            if not all(same) or v in ("full", S.COG):
                lines.append(f"   s{s} {v}: kept edges, biomarkers, boxes equal {same}; biomarkers adjacent "
                             f"{list(got[0]) or 'none'}")
        cit = CIT(x, "fisherz")
        t0 = [names.index(c) for c in S.TIER0]
        dmax = 0.0
        for t in rep["tests"][s]:
            b, c = names.index(t["biomarker"]), names.index(t["score"])
            cond = t0 + [names.index(o) for o in scores if o != t["score"]]
            dmax = max(dmax, abs(cit(b, c, cond) - t["other_scores"]["p"]))
        okp = dmax < 1e-8
        ok &= okp
        lines.append(f"   s{s}: R232a's p-values equal causal-learn's fisherz on the matrix: {okp} "
                     f"({len(rep['tests'][s])} pairs; largest difference {dmax:.1e})")
    lines.append("AUDIT232 EXACT: " + ("every full-sample graph and test reproduced from the correlation matrices"
                                       if ok else "DIFFERENCES (see above)"))
    return "\n".join(lines) + "\n", ok


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("score")
    p.add_argument("a1")
    p.add_argument("--summary")
    a = p.parse_args(argv)
    rep = json.loads(Path(a.score).read_text())
    if "stopped" in rep:
        raise SystemExit(f"the job stopped: {rep['stopped']}")
    text, ok = check(rep, json.loads(Path(a.a1).read_text()))
    if a.summary:
        Path(a.summary).write_text(text)
    print(text, end="")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
