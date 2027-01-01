"""Made-up people only: checks the reader against brute force and in worlds with a known answer."""
import numpy as np
import join390 as J
r = np.random.default_rng(1)
# 1. leave-one-out errors against really leaving people out, and L=1 equal to side by side
n, p = 60, 8
a, b, y = r.standard_normal((n, p)), r.standard_normal((n, p)), r.standard_normal((n, 2))
s, d, *_ = J.halves(a, b, a, b)
k = s @ s.T + d @ d.T
assert np.allclose(k, a @ a.T + b @ b.T)
m = J.Ridge(k, k); e = m.errors(y); al = 1.0; i0 = 6
import ways386; assert ways386.RIDGE[i0] == 1.0
x = np.hstack([a, b]); err = 0
for i in range(n):
    f = np.delete(np.arange(n), i); mu, my = x[f].mean(0), y[f].mean(0)
    w = np.linalg.solve((x[f]-mu).T @ (x[f]-mu) + np.eye(2*p), (x[f]-mu).T @ (y[f]-my)); err += (y[i]-my-(x[i]-mu)@w)**2
print("leave-one-out, formula / by hand", e[i0], err)
# 2. worlds
def world(kind, n=700, h=250, p=64):
    N = n+h; g = r.standard_normal((N, 20)); u = r.standard_normal((N, 20)); W = r.standard_normal((20, p))/20**.5; V = r.standard_normal((20, p))/20**.5
    noise = lambda: 1.0*r.standard_normal((N, p))
    a = g@W + noise(); b = g@W + noise()
    y = g[:, :4] + .5*r.standard_normal((N, 4))
    if kind == "only one scan": b = b + u@V; y[:, 2:] = u[:, :2] + .5*r.standard_normal((N, 2))
    if kind == "stronger in one": b = 3*g@W + noise()
    if kind == "unrelated units": b = b@np.linalg.qr(r.standard_normal((p, p)))[0]
    return a, b, y, np.arange(n), np.arange(n, N)
r2 = lambda y, q: (1-((y-q)**2).sum(0)/((y-y.mean(0))**2).sum(0)).round(2)
J.WIDTHS, J.PARTS = (.25,), (.3, .9)
for kind in ("same", "only one scan", "stronger in one", "unrelated units"):
    a, b, y, f, h = world(kind)
    for lined in (False, True):
        out, pick, dp = J.fold(a, b, y, f, h, f, lined, 0)
        print("\n", kind, "| lined up" if lined else "| plain", "| weights chosen", [J.WEIGHTS[i] for i in pick])
        for w, q in out.items(): print("   ", w.ljust(38), r2(y[h], q))
