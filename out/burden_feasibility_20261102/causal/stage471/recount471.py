"""Independent recount of part 3's main numbers, own code, group numbers only."""
import sys
import numpy as np
sys.path.insert(0, "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal/stage471")
import look471 as L
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

T = L.O / "third"
names = [(k, s) for k in L.KINDS for s in L.SEEDS]
p, _ = L.rows_of()
held = p["held"].astype(bool)
C = {n: np.load(T / f"{n[0]}_{n[1]}.npz")["adni"][:, held].astype(float) for n in names}
print("people", held.sum(), "codes", C["big", 42].shape, "finite", all(np.isfinite(c).all() for c in C.values()))

# 1. what the other scan can't predict: principal scores of the target (32 directions, another count), another ridge, another split
z = lambda a, f: (a - a[f].mean(0)) / (a[f].std(0) + 1e-9)
def share(n, keep=32):
    r = {"other": [], "same": []}
    for v in range(2):
        for of, u in (("other", 1 - v), ("same", v)):
            miss = tot = 0
            for f, t in KFold(5, shuffle=True, random_state=7).split(C[n][v]):
                y = z(C[n][v], f)
                U, S, Vt = np.linalg.svd(y[f] - y[f].mean(0), full_matrices=False)
                q = (y - y[f].mean(0)) @ (Vt[:keep].T / S[:keep]) * len(f) ** .5
                x = np.hstack([z(C[m][u], f) for m in names if m != n]) / 90
                g = RidgeCV(np.logspace(-3, 3, 13)).fit(x[f], q[f]).predict(x[t])
                miss += ((q[t] - g) ** 2).sum(); tot += ((q[t] - q[f].mean(0)) ** 2).sum()
            r[of].append(1 - miss / tot)
    a, b = np.mean(r["other"]), np.mean(r["same"])
    return 1 - a / b, a, b
for k in L.KINDS:
    q = np.array([share((k, s)) for s in L.SEEDS])
    print(f"one-scan share, 32 directions, five folds: {k:9s}", q[:, 0].round(3), "mean", q[:, 0].mean().round(3), "other/same", q[:, 1].mean().round(3), q[:, 2].mean().round(3), flush=True)

# 2. scanner maker, plain logistic regression at one fixed setting, and with labels shuffled
h = np.load(L.O / "headers.npz")
y = np.array([a.split(" ")[0] for a in h["t1"][held]])
cv = StratifiedKFold(5, shuffle=True, random_state=3)
rng = np.random.default_rng(5)
for k in L.KINDS:
    out = []
    for s in L.SEEDS:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=.01, class_weight="balanced", max_iter=3000))
        out.append([balanced_accuracy_score(y, cross_val_predict(m, C[k, s][v], y, cv=cv)) for v in range(2)])
    print("maker", k, np.mean(out, 0).round(3))
m = make_pipeline(StandardScaler(), LogisticRegression(C=.01, class_weight="balanced", max_iter=3000))
print("maker, labels shuffled (big 42, T1), five times", [round(balanced_accuracy_score(q, cross_val_predict(m, C["big", 42][0], q, cv=cv)), 3) for q in (rng.permutation(y) for _ in range(5))])

# 3. same volunteer twice, whole distance (no scaling of single numbers), against two of the 272
import score439 as S
_, _, rows = S.scans()
for part in ("scanner", "movement"):
    res = {}
    for k in L.KINDS:
        got = []
        for s in L.SEEDS:
            c, vs = np.load(T / f"{k}_{s}.npz"), []
            for v, view in enumerate(L.VIEWS):
                x, at = c[f"public_{view}"].astype(float), S.index(rows, view)
                a = C[k, s][v]
                far = 2 * a.var(0).sum()
                if part == "scanner":
                    who = {}
                    for key, i in at.items():
                        if key[0] == "A" and key[3] == "1":
                            who.setdefault(key[1], []).append(i)
                    d = [np.mean([((x[i] - x[j]) ** 2).sum() for a_, i in enumerate(q) for j in q[a_ + 1:]]) for q in who.values() if len(q) > 1]
                elif view == "t1":
                    d = [((x[at["B", key[1], "headmotion2", "1"]] - x[i]) ** 2).sum() for key, i in at.items() if key[0] == "B" and key[2] == "standard" and key[3] == "1" and ("B", key[1], "headmotion2", "1") in at]
                else:
                    continue
                vs.append(np.mean(d) / far)
            got.append(np.mean(vs))
        res[k] = np.array(got)
    print(part, {k: (round(r.mean(), 3), r.round(3).tolist()) for k, r in res.items()})
