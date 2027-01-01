"""Gate 2 of stage 482 on this PC: is a tie between label columns the whole reason? Group numbers only."""
import itertools, sys
from pathlib import Path
import numpy as np
import bio433 as B, code_to_code as T, read384 as Q
O = Path("out/burden_feasibility_20261102/adni/stage482"); S = O.parent / "stage433"
c = B.cohort(O)
def top(x, folds):
    m = 0
    for fit, _ in folds:
        u, s, _ = np.linalg.svd(x[fit], full_matrices=False)
        m = max(m, float((u[:, s > s[0] * 1e-9] ** 2).sum(1).max()))
    return m
def ways(cov, folds, most=.9, tol=1e-9):
    """Every set of columns that the rule can end with when equal columns are taken in any order."""
    ends, now = set(), {tuple(range(cov.shape[1]))}
    ties = []
    while now:
        nxt = set()
        for on in now:
            if top(cov[:, list(on)], folds) <= most or len(on) <= 4:
                ends.add(on); continue
            w = {j: top(cov[:, [i for i in on if i != j]], folds) for j in on[4:]}
            low = min(w.values()); eq = [j for j, v in w.items() if v - low <= tol]
            ties.append((len(eq), max(w[j] for j in eq) - low))
            nxt |= {tuple(i for i in on if i != j) for j in eq}
        now = nxt
        if len(now) + len(ends) > 400: print("   too many ways to follow"); break
    return ends | now, ties
for group, level in [("blood", "settings"), ("blood", "both"), ("nfl", "settings"), ("nfl", "both"), ("tau", "both")]:
    use = B.sets_of(c, group)["all"]; n = len(use)
    folds = [(np.setdiff1d(np.arange(n), h), h) for h in T.fold_list(n)]
    y = np.column_stack([B.normal(c["y"][use, list(B.MARKERS).index(m)]) for m in B.GROUPS[group]])
    cov, scored = B.design(c, use, level), c["held"][use]
    ends, ties = ways(cov, folds)
    saved = np.load(S / f"reads/c42_{group}.npz")[f"all|side|{level}|seen"]; here = np.load(O / f"control/reads/c42_{group}.npz")[f"all|side|{level}|seen"]
    def seen(on):
        out = np.zeros(y.shape)
        for fit, new in folds: out[new] = Q.without(cov[:, list(on)], y, fit)[new]
        return out[scored]
    far = [(np.abs(seen(e) - saved).max(), np.abs(seen(e) - here).max(), len(e)) for e in ends]
    a, b = min(far, key=lambda v: v[0]), min(far, key=lambda v: v[1])
    print(f"{group:5s} {level:8s}: columns tied at each step {[t[0] for t in ties][:8]}, largest gap inside a tie {max([t[1] for t in ties], default=0):.1e}; {len(ends)} possible ends | the cluster's values: within {a[0]:.1e} of one of them ({a[2]} of {cov.shape[1]} columns) | this PC's: within {b[1]:.1e} ({b[2]} columns)")
