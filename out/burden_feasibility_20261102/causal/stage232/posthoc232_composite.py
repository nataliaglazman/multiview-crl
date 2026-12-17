"""Stage 232, post hoc (16 Dec, after the results; not a rule): why is no biomarker adjacent to the composite in the
full-sample composite graphs, although its R2 with meta-temporal tau PET given tier 0 is .33? Exact, from score.json's
correlation matrices (Fisher-z PC depends on the data only through them and n): the composite's neighbours, PC's stored
separating sets for each biomarker-composite pair, and the p-values of nested conditioning sets. Aggregates only.

    python posthoc232_composite.py [--summary posthoc232_composite.txt]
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

TAU = ["ptau217", "tau_meta_temporal", "tau_entorhinal"]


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
    bio, scores = rep["biomarkers"], rep["scores"]
    base = [c for c in names if S.tier_of(c) != 2]
    t0 = list(S.TIER0)
    lines = []
    for s, m in rep["corr"]["by_seed"].items():
        corr = np.array(m)
        cc, _, _ = AU.composite_corr(corr, names, scores)
        bi = [names.index(c) for c in base]
        R = np.eye(len(bi) + 1)
        R[:-1, :-1] = corr[np.ix_(bi, bi)]
        R[-1, :-1] = R[:-1, -1] = cc[bi]
        nm = base + [S.COG]
        adj, edges, cg = S.run_pc_t(AU.exact_data(R, n), nm)
        k = nm.index(S.COG)
        nb = sorted(nm[j] for j in range(len(nm)) if cg.G.graph[k, j] != 0)
        boxes = [c for c in nm if S.S226.is_box(c)]
        lines.append(f"== s{s}: the composite's neighbours in the full-sample graph: {nb}")
        for b in bio:
            i = nm.index(b)
            raw = cg.sepset[i, k]
            sets = [sorted(nm[j] for j in t) for t in raw] if raw is not None else None
            r0, p0 = test(R, nm, n, b, S.COG, t0)
            lines.append(f"-- {b}: r given tier 0 {r0:+.3f} (p {p0:.1e}); stored sets {sets}")
            if b not in TAU:
                continue
            others = [x for x in TAU if x != b]
            for label, cond in [("tier 0 + the other two tau markers", t0 + others),
                                ("tier 0 + the other biomarkers", t0 + [x for x in bio if x != b]),
                                ("tier 0 + the 32 boxes", t0 + boxes),
                                ("tier 0 + the composite's neighbours", t0 + [x for x in nb if x not in t0]),
                                ("tier 0 + the other biomarkers + the 32 boxes", t0 + [x for x in bio if x != b] + boxes)]:
                r, pv = test(R, nm, n, b, S.COG, [c for c in dict.fromkeys(cond) if c != b])
                lines.append(f"   given {label}: r {r:+.3f}, p {pv:.4f} -> {'independent' if pv > S.ALPHA else 'dependent'}")
            for o in others:
                r, pv = test(R, nm, n, b, S.COG, t0 + [o])
                lines.append(f"   given tier 0 + {o}: r {r:+.3f}, p {pv:.4f}")
            if sets:
                for st in sets:
                    r, pv = test(R, nm, n, b, S.COG, st)
                    lines.append(f"   given its stored set {st}: r {r:+.3f}, p {pv:.4f}")
    text = "\n".join(lines) + "\n"
    if a.summary:
        Path(a.summary).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
