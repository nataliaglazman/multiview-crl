import sys, time
import numpy as np

def made(seed, tied=True, memo=.6, n_t=783, n_n=272, p=512, own=1.0):
    r = np.random.default_rng(seed); n = n_t + n_n
    k = 150
    loud = np.exp(-np.arange(k) / 40)                       # shared factors, loud to faint
    agree = np.clip(.98 - .6 * r.uniform(size=k), .3, .98)     # how well each is seen by both, independent of loudness
    c = r.normal(size=(n, k))
    q = lambda m: np.linalg.qr(r.normal(size=(p, m)))[0].T
    W = q(k)
    W2 = W if tied else q(k)
    x = []
    s_loud = own * .7 * np.exp(-np.arange(k) / 40)
    mem = memo * r.normal(size=(n, p)) / np.sqrt(p) * 3; mem[n_t:] = 0   # the same odd mixture in both scans of a training person
    for v, w in enumerate((W, W2)):
        e = r.normal(size=(n, k))
        seen = c * np.sqrt(agree) + e * np.sqrt(1 - agree)
        o = r.normal(size=(n, k)) * s_loud @ q(k)
        x.append(seen * loud @ w + o + mem + .02 * r.normal(size=(n, p)))
    B = r.normal(size=(k, 40)) * (r.uniform(size=(k, 40)) < .1)
    y = c @ B; y /= y.std(0); y = y + .5 * r.normal(size=y.shape)
    held = np.arange(n) >= n_t
    return x, y, held, agree

def std(x, fit): return (x - x[fit].mean(0)) / (x[fit].std(0) + 1e-12)
def cov(a, b): a = a - a.mean(0); b = b - b.mean(0); return a.T @ b / len(a)
def isq(s, lam):
    e, u = np.linalg.eigh(s); return u / np.sqrt(np.maximum(e, 0) + lam) @ u.T

def pairs(z, T, N, lam, w, S=None):
    """weights of both scans' directions, best agreeing first (all 512)"""
    fit = np.r_[T, N]
    S = S or [cov(a[fit], a[fit]) for a in z]
    C = (w * cov(z[0][T], z[1][T]) if w else 0) + ((1 - w) * cov(z[0][N], z[1][N]) if w < 1 else 0)
    R = [isq(s, lam) for s in S]
    U, r, Vt = np.linalg.svd(R[0] @ C @ R[1])
    return R[0] @ U, R[1] @ Vt.T, S, C

def keep(A, B, S, C, K):
    """K directions a scan, of size 1 and unrelated to each other among the people of the fit, paired again; and their patterns"""
    out = []
    for a, s in ((A[:, :K], S[0]), (B[:, :K], S[1])):
        g = a.T @ s @ a
        e, u = np.linalg.eigh(g); out.append(a @ u / np.sqrt(np.maximum(e, 1e-12)))
    u, _, vt = np.linalg.svd(out[0].T @ C @ out[1])
    a, b = out[0] @ u, out[1] @ vt.T
    return a, b, a.T @ S[0], b.T @ S[1]

def agree_of(z, a, b, rows):
    u, v = z[0][rows] @ a, z[1][rows] @ b
    u, v = u - u.mean(0), v - v.mean(0)
    return ((u * v).sum(0) / np.sqrt((u**2).sum(0) * (v**2).sum(0)))

def strongest(S, K):
    out = []
    for s in S:
        e, u = np.linalg.eigh(s); e, u = e[::-1][:K], u[:, ::-1][:, :K]
        out += [u / np.sqrt(e), (u * np.sqrt(e)).T]
    return out[0], out[2], out[1], out[3]

def ridge_loo(x, y, fit, new):
    k = x @ x.T; c = np.eye(len(k)); c[:, fit] -= 1 / len(fit); k = c @ k @ c.T
    s, u = np.linalg.eigh(k[np.ix_(fit, fit)]); s = np.maximum(s, 0); m = y[fit].mean(0); t = y[fit] - m; ut = u.T @ t; best = None
    for lam in s.max() * np.logspace(-7, 1, 25):
        left = (t - u @ ((s / (s + lam))[:, None] * ut)) / (1 - 1 / len(fit) - u**2 @ (s / (s + lam)))[:, None]
        err, g = (left**2).sum(0), m + k[np.ix_(new, fit)] @ (u @ (ut / (s + lam)[:, None]))
        if best is None: best = [err, g]
        else:
            on = err < best[0]; best[0][on], best[1][:, on] = err[on], g[:, on]
    return best[1]

def r2(y, g, base): return 1 - ((y - g)**2).sum() / ((y - base)**2).sum()

if __name__ == "__main__":
    LAM, WS = (.003, .01, .03, .1, .3, 1, 3, 10), (0, .25, .5, .75, 1)
    for tied, memo, own in ((True, .6, 1.), (True, 0, 1.), (False, .0, 1.), (True, 1.5, 1.)):
        x, y, held, ag = made(1, tied, memo, own=own)
        T, new = np.flatnonzero(~held), np.flatnonzero(held)
        out, N = new[:54], new[54:]
        fit = np.r_[T, N]; z = [std(a, fit) for a in x]
        S = [cov(a[fit], a[fit]) for a in z]
        print("tied", tied, "memo", memo)
        for K in (128, 64, 32):
            a, b, pa, pb = strongest(S, K)
            def score(a, b, pa, pb):
                q = [z[0] @ a @ pa, z[1] @ b @ pb]
                q = [std(c, fit) for c in q]
                ag2 = np.mean([r2(q[1 - v][out], ridge_loo(q[v], q[1 - v], N, out), q[1 - v][N].mean(0)) for v in (0, 1)])
                rd = np.mean([r2(y[out], ridge_loo(np.hstack(q), y, fit, out), y[fit].mean(0))])
                return f"agreement {ag2:.3f} reading {rd:.3f}"
            print(f" K {K} strongest: {score(a, b, pa, pb)}")
            res = {}
            for lam in LAM:
                for w in WS:
                    A, B, _, C = pairs(z, T, N, lam, w, S)
                    a, b, pa, pb = keep(A, B, S, C, K)
                    res[lam, w] = (agree_of(z, a, b, out)**2).mean(), score(a, b, pa, pb) if (lam in (.01, .1, 1, 10) and w in (0, .5, 1)) else ""
            for l in LAM: print("   lam", l, " ".join(f"{res[l, w][0]:.3f}" for w in WS), "|", " ; ".join(res[l, w][1] for w in (0, .5, 1) if res[l, w][1]))
        q = z
        print("  untouched: agreement", np.round(np.mean([r2(q[1 - v][out], ridge_loo(q[v], q[1 - v], N, out), 0) for v in (0, 1)]), 3), "reading", np.round(r2(y[out], ridge_loo(np.hstack(q), y, fit, out), y[fit].mean(0)), 3), flush=True)
