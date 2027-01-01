"""NfL, labels "both": which three columns did the cluster drop, and does the rule allow it? Group numbers only."""
import itertools
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
import bio433 as B, code_to_code as T, read384 as Q
O = Path("out/burden_feasibility_20261102/adni/stage482"); S = O.parent / "stage433"
c = B.cohort(O); use = B.sets_of(c, "nfl")["all"]; n = len(use)
folds = [(np.setdiff1d(np.arange(n), h), h) for h in T.fold_list(n)]
y = np.column_stack([B.normal(c["y"][use, list(B.MARKERS).index("nfl")])]); cov, scored = B.design(c, use, "both"), c["held"][use]
saved = np.load(S / "reads/c42_nfl.npz")["all|side|both|seen"]; k = cov.shape[1]
place = -np.ones(n, int); place[scored] = np.arange(scored.sum())
def seen(on, which):
    out = {}
    for f in which:
        fit, new = folds[f]; new = new[scored[new]]
        beta = np.linalg.lstsq(cov[np.ix_(fit, on)], y[fit], rcond=None)[0]; out[f] = (place[new], y[new] - cov[np.ix_(new, on)] @ beta)
    return out
def off(on, which): return max(float(np.abs(v - saved[at]).max()) for at, v in seen(on, which).values())
def part(gones):
    return [g for g in gones if off([i for i in range(k) if i not in g], (0,)) < 1e-9]
every = list(itertools.combinations(range(4, k), 3)); size = len(every) // 48 + 1
hits = [g for p in Parallel(n_jobs=8)(delayed(part)(every[i:i + size]) for i in range(0, len(every), size)) for g in p]
hits = [g for g in hits if off([i for i in range(k) if i not in g], range(5)) < 1e-9]
def top(on):
    m = 0
    for fit, _ in folds:
        u, s, _ = np.linalg.svd(cov[np.ix_(fit, on)], full_matrices=False); m = max(m, float((u[:, s > s[0] * 1e-9] ** 2).sum(1).max()))
    return m
print(f"{len(every)} sets of three columns tried; {len(hits)} give the cluster's values in all five folds within 1e-9")
allowed = 0
for g in hits[:12]:
    for order in itertools.permutations(g):
        on, good = list(range(k)), True
        for j in order:
            if top(on) <= .9: good = False; break
            w = top([i for i in on if i != j]); low = min(Parallel(n_jobs=8)(delayed(top)([i for i in on if i != q]) for q in on[4:]))
            if w - low > 1e-9: good = False; break
            on.remove(j)
        if good and top(on) <= .9: allowed += 1; break
    if allowed: break
print("one of them is a way the rule can go when tied columns are taken in another order:", bool(allowed))
