"""What do the extra units carry? For each code: the share of its spread that the seven true factors explain, and the share that the other scan's code explains (kernel ridge, 5-fold, held-out people). No training."""
import warnings, json, time; warnings.filterwarnings("ignore")
import numpy as np
from joblib import Parallel, delayed
from sklearn.kernel_ridge import KernelRidge; from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
import size306 as S, known306 as K
F = KFold(5, shuffle=True, random_state=0); G = {"alpha": [1e-2, 1e-1, 1.0], "gamma": [.003, .01, .03, .1, .3]}; std = lambda a: (a - a.mean(0)) / a.std(0)
def job(n, s, h):
    x = K.x_of(n, s, h); z = std(S.part(S.REF)[3]); o = K.x_of(n, s, "FLAIR" if h == "T1" else "T1"); x = x - x.mean(0); u, d, _ = np.linalg.svd(x, full_matrices=False); keep = d > 1e-3 * d[0]; y = u[:, keep] * np.sqrt(len(x)); w = d[keep] ** 2 / (d[keep] ** 2).sum()
    r = lambda q: np.clip(1 - np.mean((y - cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), {**G, "gamma": [g * 7 / q.shape[1] for g in G["gamma"]]}, cv=3), q, y, cv=F)) ** 2, 0), 0, 1); a, b = r(z), r(std(o))
    return [f"pc {s}" if n == "pc" else n, h, int(keep.sum()), float((a * w).sum()), float(a.mean()), int((a >= .5).sum()), float((b * w).sum()), float(b.mean())]
if __name__ == "__main__":
    t = time.time(); J = [(n, s, h) for n, ss in (("simpler 128", (166, 167)), ("contrastive 32", (76, 77)), ("contrastive 10", (66, 67)), ("autoencoder 10", (66, 67)), ("autoencoder 16", (76, 77)), ("pc", (16, 32, 64, 128))) for s in ss for h in ("T1", "FLAIR")]; R = Parallel(n_jobs=8)(delayed(job)(*j) for j in J)
    print("code, scan: directions used | explained by the 7 factors: share of spread, mean over directions, directions at .50 or more | by the other scan's code: share of spread, mean over directions")
    for k in dict.fromkeys((r[0], r[1]) for r in R): v = np.mean([r[2:] for r in R if (r[0], r[1]) == k], 0); print(f"  {k[0]:15s} {k[1]:5s} {v[0]:5.0f} | {v[1]:.2f}  {v[2]:.2f}  {v[3]:4.1f} | {v[4]:.2f}  {v[5]:.2f}")
    json.dump(R, open("extra306.json", "w")); print(f"{time.time()-t:.0f} s")
