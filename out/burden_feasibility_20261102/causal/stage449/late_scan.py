"""Does adjusting for a LATE scan hide part of a real effect on ADNI, and what does forgetting the change cost? Tables only. Prints group-level numbers only.
run(F1, F2, Y1, Y2, extra): F1, F2 people x measures at the first and second visit (head size out); Y1, Y2 people x 5 tests, higher is worse, NaN where missing; extra: name -> True/False per person."""
import numpy as np

def ridge(X, y, folds=10, seed=0):
    lam = np.logspace(0, 6, 25); idx = np.random.default_rng(seed).permutation(len(y)) % folds; err = np.zeros(len(lam))
    def fit(X, y):
        mu, my = X.mean(0), y.mean(); S, U = np.linalg.eigh((X - mu).T @ (X - mu)); return mu, my, np.maximum(S, 0), U, U.T @ ((X - mu).T @ (y - my))
    for f in range(folds):
        mu, my, S, U, b = fit(X[idx != f], y[idx != f]); P = (X[idx == f] - mu) @ U
        err += ((y[idx == f][:, None] - my - P @ (b[:, None] / (S[:, None] + lam))) ** 2).sum(0)
    mu, my, S, U, b = fit(X, y); w = U @ (b / (S + lam[err.argmin()])); return lambda Z: my + (Z - mu) @ w

def composite(Y1, Y2, need=3):
    mu, sd = np.nanmean(Y1, 0), np.nanstd(Y1, 0); A, B = (Y1 - mu) / sd, (Y2 - mu) / sd; ok = ~np.isnan(A) & ~np.isnan(B); keep = ok.sum(1) >= need
    m = lambda Z: np.where(ok, np.nan_to_num(Z), 0).sum(1) / np.maximum(ok.sum(1), 1); y1, y2 = m(A), m(B); mu, sd = y1[keep].mean(), y1[keep].std(); return keep, (y1 - mu) / sd, (y2 - mu) / sd

def directions(D, k):
    m = D.mean(0); v = m / np.linalg.norm(m)
    if k == 1: return v[:, None]
    R = D - m; R = R - np.outer(R @ v, v); return np.column_stack([v, np.linalg.svd(R, full_matrices=False)[2][:k - 1].T])

def readings(F1, F2, y1, ks=(1, 4, 16), seed=0):
    n = len(y1); g = np.random.default_rng(seed).permutation(n) % 10; names = ["as it is"] + [f"{k} out" for k in ks] + ["average change subtracted", "translated back"]; R = {a: (np.empty(n), np.empty(n)) for a in names}
    for f in range(10):
        o, t = g != f, g == f; mu, sd = F1[o].mean(0), F1[o].std(0); sd = np.where(sd > 1e-9, sd, 1); A, B = (F1 - mu) / sd, (F2 - mu) / sd
        r = ridge(A[o], y1[o]); a, b = r(A[t]), r(B[t]); R["as it is"][0][t], R["as it is"][1][t] = a, b
        sh = (r(B[o]) - r(A[o])).mean(); R["average change subtracted"][0][t], R["average change subtracted"][1][t] = a, b - sh
        w = np.polyfit(r(B[o]), r(A[o]), 1); R["translated back"][0][t], R["translated back"][1][t] = a, np.polyval(w, b)
        for k in ks:
            V = directions((B - A)[o], k); c = lambda Z: Z - (Z @ V) @ V.T; q = ridge(c(A[o]), y1[o]); R[f"{k} out"][0][t], R[f"{k} out"][1][t] = q(c(A[t])), q(c(B[t]))
    return R

def chance(S): S = (S - S.mean()) / S.std(); return .1 + .8 / (1 + np.exp(-2 * S))

def study(e, y1, y2, m1, m2):
    a = lambda w, x: (w * x).sum(-1) / w.sum(-1); truth = a(e, y2 - y1); gap = lambda x: a(e, x) - a(1 - e, x)
    return truth, 1 - a(e, m2 - m1) / truth, gap(y1 - m1) / gap(y1)

def table(F1, F2, y1, y2, title, B=10000, lines=False):
    R = readings(F1, F2, y1); e = chance(R["as it is"][0]); n = len(y1); I = np.random.default_rng(1).integers(0, n, (B, n)); ci = lambda x: np.percentile(x, [2.5, 97.5]); out = {}
    for k, (m1, m2) in R.items(): out[k] = (study(e, y1, y2, m1, m2), [np.concatenate(z) for z in zip(*[study(e[J], y1[J], y2[J], m1[J], m2[J]) for J in np.array_split(I, 20)])])
    t, tb = out["as it is"][0][0], out["as it is"][1][0]; r2 = 1 - ((y1 - R["as it is"][0]) ** 2).sum() / ((y1 - y1.mean()) ** 2).sum()
    print(f"\n== {title}: {n} people, true change {t:.3f} [{ci(tb)[0]:.3f}, {ci(tb)[1]:.3f}] standard deviations; the measures read thinking at R2 {r2:.2f}; nothing adjusted is {np.sum(e*y1)/e.sum()-np.sum((1-e)*y1)/(1-e).sum():.2f} too high")
    for k, (p, b) in out.items(): print(f"   {k:27s} kept {100*p[1]:4.0f}% [{100*ci(b[1])[0]:.0f}, {100*ci(b[1])[1]:.0f}]   confounding left {100*p[2]:4.0f}% [{100*ci(b[2])[0]:.0f}, {100*ci(b[2])[1]:.0f}]")
    if lines:
        a, c = out["as it is"], out["4 out"]; gain, gb = c[0][1] - a[0][1], ci(c[1][1] - a[1][1]); cost, cb = c[0][2] - a[0][2], ci(c[1][2] - a[1][2])
        print(f"   4 out against as it is: keeps {100*gain:+.0f} points [{100*gb[0]:.0f}, {100*gb[1]:.0f}], confounding left {100*cost:+.0f} points [{100*cb[0]:.0f}, {100*cb[1]:.0f}]")
        if n < 150 or t < .10 or ci(tb)[0] <= 0: print("   VERDICT: CAN'T BE DONE"); return out
        real = a[0][1] <= .80 and ci(a[1][1])[1] < 1; works = gain >= .15 and gb[0] > 0 and cost <= .05; dear = cost > .10 and cb[0] > 0
        print("   VERDICT:", "THE PROBLEM IS REAL" if real else "problem not shown to be real", "|", "FORGETTING WORKS" if works else "FORGETTING COSTS TOO MUCH" if dear else "forgetting: in between")
    return out

def run(F1, F2, Y1, Y2, extra={}, B=10000):
    keep, y1, y2 = composite(Y1, Y2); print("people with both scans", len(keep), "| with at least three tests at both visits", int(keep.sum()))
    table(F1[keep], F2[keep], y1[keep], y2[keep], "everybody", B, lines=True)
    for k, q in extra.items():
        q = np.asarray(q) & keep
        if q.sum() >= 100: table(F1[q], F2[q], y1[q], y2[q], k + " (described)", B)
        else: print(f"\n== {k}: {int(q.sum())} people, too few")

if __name__ == "__main__":
    import sys
    def world(seed, n, visible, toward, change=.25, K=40, D=253):
        g = np.random.default_rng(seed); sc = 1 / np.arange(1, K + 1) ** .5; w = g.normal(size=K); w /= np.linalg.norm(w * sc); u = w * sc ** 2; r = g.normal(size=K) * sc; r -= u * (w @ r) / (w @ u); r /= np.linalg.norm(r / sc)
        b1 = g.normal(size=(n, K)) * sc; b2 = b1 + visible * (toward * u + (1 - toward) * r) * g.gamma(2, .5, n)[:, None] + g.normal(size=(n, K)) * sc * .1; W = g.normal(size=(K, D)) * .3; own = g.normal(size=(n, D)) * .5
        F = lambda b: b @ W + own + g.normal(size=(n, D)) * .15; p = g.normal(size=n) * .5; y1 = .7 * b1 @ w + p; y2 = y1 + change; it = lambda y: y[:, None] + g.normal(size=(n, 5)) * .6
        Y1, Y2 = it(y1), it(y2); Y1[g.random((n, 5)) < .1] = np.nan; Y2[g.random((n, 5)) < .1] = np.nan; return F(b1), F(b2), Y1, Y2
    for name, k in {"nothing shows in the scan": dict(visible=0., toward=.5), "the change looks different": dict(visible=.6, toward=0.), "the change looks like old differences": dict(visible=.3, toward=1.), "half and half": dict(visible=.5, toward=.5)}.items():
        print("\n######", name); run(*world(1, int(sys.argv[1]) if len(sys.argv) > 1 else 600, **k), B=2000)
