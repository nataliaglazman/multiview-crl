"""Sizing: which adjustment step works with many columns? Control: a wide code with the true factors added (at the code's own column scale) should leave about 0. No training."""
import sys, time, json, warnings; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
import size306 as S; from size306 import U
def even(x):
    """The code turned so that every direction it uses has the same spread (no treatment or outcome is used)."""
    x = x - x.mean(0); u, s, _ = np.linalg.svd(x, full_matrices=False); return u[:, s > 1e-4 * s[0]] * np.sqrt(len(x))
def models(how):
    import eval.causal.effect_estimation as EE
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, Ridge, RidgeCV, LassoCV
    if how == "fixed": EE.LogisticRegression, EE.Ridge = LogisticRegression, Ridge
    elif how == "tuned": EE.LogisticRegression = lambda max_iter: LogisticRegressionCV(Cs=np.logspace(-4, 0, 5), cv=3, scoring="neg_log_loss", max_iter=max_iter); EE.Ridge = lambda alpha: RidgeCV(alphas=np.logspace(-1, 4, 11))
    else: EE.LogisticRegression = lambda max_iter: LogisticRegressionCV(Cs=np.logspace(-2.5, 0, 6), cv=3, scoring="neg_log_loss", penalty="l1", solver="liblinear", max_iter=200); EE.Ridge = lambda alpha: LassoCV(cv=3, n_alphas=25, max_iter=3000)
def code(name):
    if name == "true": return S.part(S.REF)[3]
    if name.startswith("s128"): return np.column_stack(S.part(("second", 128, int(name.split(":")[1])))[:2])
    if name.startswith("true+"): x = code(name[5:]); z = S.part(S.REF)[3]; return np.column_stack(((z - z.mean(0)) / z.std(0) * np.sqrt(np.mean(x.std(0) ** 2)), x))
    return S.block(name, "both")
def run(name, scale, learner, how, tasks=range(10)):
    import eval.causal.tabular_benchmark as TB
    _, z, _, adj, own, _ = U.load(S.REF); models(how); x = code(name); x = even(x) if scale == "even" else x; e = []
    for t in tasks:
        m = TB.simulate_tabular(z, seed=t, effect=1.0, heterogeneity=0.0, confounding=1.0, overlap=0.1, image_adjacency=adj, own_noise=own); w = m.covariates
        e.append(TB.estimate_ate(m.treatment, m.outcome, np.column_stack((w, x)), TB.make_folds(m.treatment, 5, 0), learner=learner, clip=0.025, seed=0, tabular_width=w.shape[1])["ate"] - m.ate)
    return name, f"{scale} {learner} {how}", float(np.mean(e)), float(np.sqrt(np.mean(np.square(e))))
if __name__ == "__main__":
    t = time.time(); names = ["true", "co:10s66", "co:10s67", "ae:10s66", "ae:10s67", "ae:16s76", "ae:16s77", "s128:166", "s128:167"] + [f"{p}pc:{k}" for k in (32, 64, 128) for p in ("", "true+")]
    A = {"a": [("one", "rbf", "fixed"), ("one", "rbf", "tuned"), ("even", "rbf", "tuned")], "b": [("one", "linear", "tuned"), ("even", "linear", "tuned")], "c": [("even", "linear", "sparse")]}[sys.argv[1]]
    if sys.argv[1] == "c": names = [n for n in names if n in ("true", "co:10s66", "ae:16s76", "s128:166") or "pc" in n]
    res = Parallel(n_jobs=int(sys.argv[2]))(delayed(run)(n, *a) for a in A for n in reversed(names)); D = {(n, a): (b, r) for n, a, b, r in res}; cols = [" ".join(a) for a in A]
    print(f"{'bias / RMSE, both scans':22s}", " | ".join(f"{c:>18s}" for c in cols))
    for n in names: print(f"{n:22s}", " | ".join(f"{D[n, c][0]:+8.3f} / {D[n, c][1]:.3f} " for c in cols))
    json.dump(res, open(S.H / f"adj_{sys.argv[1]}.json", "w")); print(f"{time.time()-t:.0f} s")
