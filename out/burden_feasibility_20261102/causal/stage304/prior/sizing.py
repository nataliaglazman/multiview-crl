"""Sizing for stage 304's bias test, made-up data only, with the project's real reader (score260's kernel readout, the wide
grid). Question: after adjusting with both scans' codes, how much bias is left, and is it price x unread share, over
measures that range from barely read to well read? 982 people, two scans of 512 units.
'plain': the measures are as strong in the code as its other content. 'faint': they sit in weak directions of the code, so
a reader whose target is noisy may miss them. There the cost rule can fail.
  python sizing.py REPS PROCS [STRENGTHS, default 1.0,0.3]"""
import sys, time, warnings
import numpy as np
np.seterr(all="ignore"); warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
import run_tests_mac_stub  # noqa: F401  (stand-ins for torch, which the reader never uses)
import panel_check, score260
N, TR, K, G = 982, 710, 40, 12
GRID = score260.GRIDS["wide"]


def oof(X, Y, folds):
    P = np.zeros_like(Y)
    for held in folds:
        f = np.setdiff1d(np.arange(len(Y)), held)
        kern = panel_check.LooKernel(X[f], X[held], gammas=GRID["gammas"], alphas=GRID["alphas"])
        P[held] = score260.kprime_columns(kern, Y[f], GRID["ridge"])[0]
    return P


def world(seed, loud):
    r = np.random.default_rng([seed, int(loud * 100)]); extra = 16
    Z = r.standard_normal((N, G + extra)); q = np.r_[np.linspace(.03, .97, G), np.full(extra, .8)]; w = np.r_[np.full(G, loud), np.ones(extra)]
    common, X = r.standard_normal(Z.shape), []
    for _ in range(2):
        H = w * (np.sqrt(q) * Z + np.sqrt(1 - q) * (np.sqrt(.5) * common + np.sqrt(.5) * r.standard_normal(Z.shape)))
        X.append(np.tanh(H @ (r.standard_normal((G + extra, 512)) / np.sqrt(G + extra)) + .3 * r.standard_normal(512)) + .25 * r.standard_normal((N, 512)))
    return Z[:, :G], np.hstack(X)


def studies(M, seed):
    r, A, Y = np.random.default_rng([seed, 304]), [], []
    for g in range(M.shape[1]):
        a = (r.random((K, N)) < .1 + .8 / (1 + np.exp(-M[:, g]))).astype(float).T
        A.append(a); Y.append(M[:, [g]] + a + r.standard_normal((N, K)))
    return np.hstack(A), np.hstack(Y)


def one(job):
    from threadpoolctl import threadpool_limits
    seed, loud = job
    with threadpool_limits(limits=1):
        M, X = world(seed, loud); A, Y = studies(M, seed); h = np.arange(TR, N)
        P = oof(X, np.c_[M, A, Y], np.array_split(np.random.default_rng(seed + 9).permutation(N), 5))
        W = np.r_[np.ones((1, len(h))), np.random.default_rng(seed + 77).multinomial(len(h), np.full(len(h), 1 / len(h)), 1000)].astype(float)
        ws, shape = W.sum(1)[:, None], (len(W), G, K)
        ra, ry = (A - P[:, G:G + G * K])[h], (Y - P[:, G + G * K:])[h]
        bias = ((W @ (ra * ry)) / (W @ (ra * ra)) - 1).reshape(shape).mean(2)
        a, y = A[h], Y[h]; ma, my = (W @ a) / ws, (W @ y) / ws
        price = (((W @ (a * y)) / ws - ma * my) / ((W @ (a * a)) / ws - ma ** 2) - 1).reshape(shape).mean(2)
        m = M[h]; U = ((W @ ((M - P[:, :G])[h] ** 2)) / ws) / ((W @ (m ** 2)) / ws - ((W @ m) / ws) ** 2)
    return loud, U, bias, price


if __name__ == "__main__":
    t, louds = time.time(), tuple(float(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else (1.0, .3)
    with ProcessPoolExecutor(int(sys.argv[2])) as p:
        R = list(p.map(one, [(s, l) for s in range(int(sys.argv[1])) for l in louds], chunksize=1))
    row = lambda x, f: " ".join(f.format(v) for v in x)
    for loud in louds:
        U, b, pr = (np.array([r[i] for r in R if r[0] == loud]) for i in (1, 2, 3)); miss = b - pr * U; n = len(U)
        print(f"\n{'plain' if loud == 1 else 'faint'} (strength {loud}): {n} made-up data sets; bias with nothing adjusted {pr[:, 0].mean():.3f}")
        print("  unread share     ", row(U[:, 0].mean(0), "{:5.2f}")); print("  bias left        ", row(b[:, 0].mean(0), "{:5.2f}"))
        print("  minus the rule   ", row(miss[:, 0].mean(0), "{:+.2f}"))
        am = np.abs(miss).mean(2); lo, hi = np.percentile(am[:, 1:], [2.5, 97.5], axis=1); flat = np.abs(b[:, 0] - b[:, 0].mean(1, keepdims=True)).mean(1)
        print(f"  average size of the miss {am[:, 0].mean():.3f} (range {am[:, 0].min():.3f} to {am[:, 0].max():.3f}), interval {lo.mean():.3f} to {hi.mean():.3f}; "
              f"whole interval at most .05 in {np.mean(hi <= .05):.2f} of data sets, at most .06 in {np.mean(hi <= .06):.2f}, above .05 in {np.mean(lo > .05):.2f}; a flat line would miss by {flat.mean():.3f}")
        L, H = np.percentile(b[:, 1:], [2.5, 97.5], axis=1); u = U[:, 0]
        for name, k in (("unread .28 to .50, like lesion load", (u > .28) & (u < .5)), ("unread under .12, almost fully read", u < .12)):
            if k.any():
                print(f"  {name}: {k.sum()} cases, bias {b[:, 0][k].mean():.3f}, interval +-{(H - L)[k].mean() / 2:.3f}; whole interval above .10 in {np.mean(L[k] > .10):.2f}, "
                      f"below .10 in {np.mean(H[k] < .10):.2f}; miss {miss[:, 0][k].mean():+.3f}")
    print(round(time.time() - t), "s")
