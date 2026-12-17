"""Stage 232, post hoc (16 Dec, after the results; not a rule; the reading is fixed in NOTES.md before this ran): with
the two tau PET measures replaced by one tier-1 node (their first principal component, i.e. their equal-weight sum),
does the composite cognition node link to it? Exact, full sample only, from score.json's correlation matrices
(Fisher-z PC depends on the data only through them and n). Graph (b): the composite in place of the ten scores;
graph (a): the ten scores kept. Aggregates only.

    python posthoc232_merged.py [--summary posthoc232_merged.txt]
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
import audit232_exact as AU  # noqa: E402
import score232 as S  # noqa: E402

PAIR = ("tau_meta_temporal", "tau_entorhinal")
TAU = "tau_pet"


def merged(corr, names, scores):
    """The correlation matrix with the two tau PET measures replaced by their standardized sum (at the first one's
    place) and, appended, the composite cognition node; the new node names."""
    i, j = names.index(PAIR[0]), names.index(PAIR[1])
    t = (corr[i] + corr[j]) / math.sqrt(2 + 2 * corr[i, j])
    cc, _, _ = AU.composite_corr(corr, names, scores)
    keep = [k for k in range(len(names)) if k != j]
    nm = [TAU if k == i else names[k] for k in keep] + [S.COG]
    big = np.eye(len(names) + 1)
    big[:-1, :-1] = corr
    big[-1, :-1] = big[:-1, -1] = cc
    big[i, :-1] = big[:-1, i] = t
    big[i, i] = 1.0
    big[i, -1] = big[-1, i] = (cc[i] + cc[j]) / math.sqrt(2 + 2 * corr[i, j])
    idx = keep + [len(names)]
    return big[np.ix_(idx, idx)], nm


def test(R, nm, n, x, y, cond):
    idx = [nm.index(x), nm.index(y)] + [nm.index(c) for c in cond]
    P = np.linalg.inv(R[np.ix_(idx, idx)])
    r = -P[0, 1] / math.sqrt(P[0, 0] * P[1, 1])
    z = 0.5 * math.log((1 + r) / (1 - r)) * math.sqrt(n - len(cond) - 3)
    return r, math.erfc(abs(z) / math.sqrt(2))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--summary")
    a = p.parse_args(argv)
    rep = json.loads((HERE / "run" / "score.json").read_text())
    names, n = rep["corr"]["names"], rep["subjects"]
    scores = rep["scores"]
    bio = [TAU if b == PAIR[0] else b for b in rep["biomarkers"] if b != PAIR[1]]
    t0 = list(S.TIER0)
    lines, linked = [], 0
    for s, m in rep["corr"]["by_seed"].items():
        R, nm = merged(np.array(m), names, scores)
        boxes = [c for c in nm if S.S226.is_box(c)]
        # (b) the composite in place of the ten scores
        sb = [k for k, c in enumerate(nm) if c not in scores]
        Rb, nb = R[np.ix_(sb, sb)], [nm[k] for k in sb]
        adj, edges, cg = S.run_pc_t(AU.exact_data(Rb, n), nb)
        k = nb.index(S.COG)
        nbrs = sorted(nb[q] for q in range(len(nb)) if cg.G.graph[k, q] != 0)
        on = TAU in nbrs
        linked += on
        mark = [e for e in edges if {e[0], e[2]} == {TAU, S.COG}]
        lines.append(f"== s{s} (b) composite graph, tau PET merged: the composite's neighbours {nbrs}; merged node "
                     f"adjacent: {on} {mark}")
        others = [b for b in bio if b != TAU]
        for label, cond in [("tier 0", t0), ("tier 0 + ptau217", t0 + ["ptau217"]),
                            ("tier 0 + the other biomarkers", t0 + others),
                            ("tier 0 + the other biomarkers + the 32 boxes", t0 + others + boxes),
                            ("tier 0 + the composite's other neighbours", t0 + [x for x in nbrs if x not in t0 + [TAU]])]:
            r, pv = test(Rb, nb, n, TAU, S.COG, cond)
            lines.append(f"   merged node - composite given {label}: r {r:+.3f}, p {pv:.2g}")
        raw = cg.sepset[nb.index(TAU), k]
        if not on and raw is not None:
            for st in [sorted(nb[q] for q in t) for t in raw]:
                r, pv = test(Rb, nb, n, TAU, S.COG, st)
                lines.append(f"   stored set {st}: r {r:+.3f}, p {pv:.4f}")
        for b in bio:
            if b != TAU and any({e[0], e[2]} == {b, S.COG} for e in edges):
                lines.append(f"   also adjacent to the composite: {b}")
        # (a) the ten scores kept
        adj_a, edges_a, _ = S.run_pc_t(AU.exact_data(R[:-1, :-1], n), nm[:-1])
        bs = [e for e in edges_a if (e[0] in bio and e[2] in scores) or (e[2] in bio and e[0] in scores)]
        lines.append(f"-- s{s} (a) ten-score graph, tau PET merged: biomarker-score edges {bs or 'none'}")
    reading = "merging brings the link back" if linked >= 2 else "it does not"
    lines.append(f"READING (fixed in NOTES.md before this ran): {reading} (merged node adjacent to the composite in "
                 f"{linked} of 3 seeds)")
    text = "\n".join(lines) + "\n"
    if a.summary:
        Path(a.summary).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
