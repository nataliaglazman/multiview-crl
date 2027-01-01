"""Known before the rules, two checks on saved codes, no training. (a) ten joined codes as they come (units not rescaled one by one, as stage 300 joined its regions). (b) What the tuned learner leaves when the true factors are given too.
    python scale.py PROCS"""
import json, sys, time
import tuned as T
import numpy as np
from joblib import Parallel, delayed
J2, C, S = T.J2, T.C, T.S; D = J2.sets()


def code(k):
    if k.startswith(("whole", "region")): return C.codes(k)["both"]
    v = [S.load(J2.ALL[i])[2] for i in D[k]]; return np.column_stack([c[h] for h in ("T1", "FLAIR") for c in v])


def job(k, tune, true, ts):
    import eval.causal.effect_estimation as EE
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, Ridge, RidgeCV
    z = S.load("fixed10_s66")[0]; x = code(k)
    if true: x = np.column_stack(((z - z.mean(0)) / z.std(0) * np.sqrt(np.mean(x.std(0) ** 2)), x))
    if tune: EE.LogisticRegression = lambda max_iter: LogisticRegressionCV(Cs=[1 / g for g in T.GRID], cv=3, scoring="neg_log_loss", max_iter=max_iter); EE.Ridge = lambda alpha: RidgeCV(alphas=[alpha * g for g in T.GRID])
    out = [S.error(z, S.SIX, t, x) for t in ts]; EE.LogisticRegression, EE.Ridge = LogisticRegression, Ridge; return k, tune, true, out


if __name__ == "__main__":
    t0 = time.time(); R = {}
    for k in ("10|0", "whole_s166", "region_s166"): x = code(k); print(k, x.shape, "spread of the units (5%, 50%, 95%):", np.round(np.percentile(x.std(0), [5, 50, 95]), 2).tolist())
    cells = [("10|0", False, False), ("10|1", False, False), ("10|0", False, True), ("10|0", True, False), ("10|0", True, True), ("whole_s166", True, True), ("region_s166", True, True)]
    for k, u, w, e in Parallel(n_jobs=int(sys.argv[1]), batch_size=1)(delayed(job)(*c, range(a, a + 5)) for c in cells for a in range(0, 60, 5)): R.setdefault((k, u, w), []).extend(e)
    for (k, u, w), e in R.items(): print(f"{k:12s} {'tuned' if u else 'fixed'} learner{', true factors given' if w else '':22s} bias {np.mean(e):+.3f}  one study {np.sqrt(np.mean(np.square(e))):.3f}")
    print(f"{time.time() - t0:.0f} s")
