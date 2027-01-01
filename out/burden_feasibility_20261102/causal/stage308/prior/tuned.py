"""Known before the rules: is the larger scatter of joined codes the estimator's fixed penalties? The same studies with penalties chosen by cross-validation (stage 304's quick check U2). Saved codes, no training.   python tuned.py PROCS HALF"""
import json, sys, time
import joined2 as J2
import numpy as np
from joblib import Parallel, delayed
C, S = J2.C, J2.S; GRID = (1.0, 10.0, 100.0, 1000.0); D = J2.sets()
ARMS = {"shortcut, 1 code": [("one", n) for n in ("random13_s46", "random13_s50", "random14_s3")], "shortcut, 3 joined": [("set", "3|0"), ("set", "3|1")], "shortcut, 10 joined": [("set", "10|0"), ("set", "10|1")], "shortcut, 19 joined": [("set", "19|0")],
        "no shortcut, 1 code": [("one", n) for n in ("fixed10_s66", "fixed10_s70")], "no shortcut, whole-brain 128": [("wide", "whole_s166"), ("wide", "whole_s168")], "no shortcut, regions 16 x 8": [("wide", "region_s166"), ("wide", "region_s168")]}


def code(kind, k):
    if kind == "one": return S.load(k)[2]["both"]
    if kind == "wide": return C.codes(k)["both"]
    x = J2.joined(D[k]); return np.column_stack((x["T1"], x["FLAIR"]))


def job(kind, k, ts):
    import eval.causal.effect_estimation as EE
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, Ridge, RidgeCV
    z = S.load("fixed10_s66")[0]; x = code(kind, k); out = []
    for tune in (False, True):
        EE.LogisticRegression = (lambda max_iter: LogisticRegressionCV(Cs=[1 / g for g in GRID], cv=3, scoring="neg_log_loss", max_iter=max_iter)) if tune else LogisticRegression; EE.Ridge = (lambda alpha: RidgeCV(alphas=[alpha * g for g in GRID])) if tune else Ridge
        out.append([S.error(z, S.SIX, t, x) for t in ts])
    EE.LogisticRegression, EE.Ridge = LogisticRegression, Ridge; return f"{kind}|{k}", out


if __name__ == "__main__":
    t0 = time.time(); procs, half = int(sys.argv[1]), int(sys.argv[2]); R = {}
    for k, o in Parallel(n_jobs=procs, batch_size=1)(delayed(job)(*c, range(a, a + 5)) for cs in ARMS.values() for c in cs for a in range(30 * half, 30 * half + 30, 5)):
        for i in (0, 1): R.setdefault(k, [[], []])[i].extend(o[i])
    json.dump(R, open(C.H / f"tuned_{half}.json", "w")); print(f"half {half}: {len(R)} codes in {time.time() - t0:.0f} s")
