"""Sizing for stage 304's rules on made-up data shaped like the real reads, with the project's real reader. The measures are the third of
FreeSurfer's 253 that both scans' codes read best (quick check Q, the two models averaged): where the cost rule can fail. Two scans of 512
units hold 40 factors, 20 of them the measures'; what a measure's read leaves out is not in the code at all.
Strength 1: the measures' factors are as strong in the code as the rest. Below 1 they sit in faint directions, so a reader that sees only the
treatment and the outcome may miss them.   python sizing_real.py REPS PROCS"""
import json, sys, time
import numpy as np
import sizing as Z
from concurrent.futures import ProcessPoolExecutor
K, F, B = 30, 40, 500
FULL = {1.0: .94, .3: .89, .15: .72}  # how much of its own factors the code gives the reader at each strength (sizing.py)
d = json.load(open("result.json"))["whole"]
q = (np.array(d["both"]["R"]) + np.array(d["both"]["A"])) / 2; best = np.argsort(-q)[:84]; READ = q[best]
NAMES = [d["names"][i] for i in best]; LES, VEN = NAMES.index("ST128SV"), NAMES.index("ST96SV"); G = len(best)


def one(job):
    from threadpoolctl import threadpool_limits
    seed, loud = job
    with threadpool_limits(limits=1):
        r = np.random.default_rng([seed, 3041, int(loud * 100)]); f, X = r.standard_normal((Z.N, F)), []; common = r.standard_normal(f.shape)
        w = np.r_[np.full(F // 2, loud), np.ones(F // 2)]
        for _ in range(2):
            H = w * (np.sqrt(.95) * f + np.sqrt(.05) * (np.sqrt(.5) * common + np.sqrt(.5) * r.standard_normal(f.shape)))
            X.append(np.tanh(H @ (r.standard_normal((F, 512)) / np.sqrt(F)) + .3 * r.standard_normal(512)) + .25 * r.standard_normal((Z.N, 512)))
        a = r.standard_normal((F // 2, G)); a /= np.linalg.norm(a, axis=0); lift = np.minimum(READ / FULL[loud], 1)
        M = np.sqrt(lift) * (f[:, :F // 2] @ a) + np.sqrt(1 - lift) * r.standard_normal((Z.N, G)); X = np.hstack(X)
        Z.K = K; A, Y = Z.studies(M, seed); h = np.arange(Z.TR, Z.N)
        P = Z.oof(X, np.c_[M, A, Y], np.array_split(np.random.default_rng(seed + 9).permutation(Z.N), 5))
        W = np.r_[np.ones((1, len(h))), np.random.default_rng(seed + 77).multinomial(len(h), np.full(len(h), 1 / len(h)), B)].astype(float)
        ws, shape = W.sum(1)[:, None], (len(W), G, K); ra, ry = (A - P[:, G:G + G * K])[h], (Y - P[:, G + G * K:])[h]
        bias = ((W @ (ra * ry)) / (W @ (ra * ra)) - 1).reshape(shape).mean(2)
        u, y = A[h], Y[h]; ma, my = (W @ u) / ws, (W @ y) / ws
        price = (((W @ (u * y)) / ws - ma * my) / ((W @ (u * u)) / ws - ma ** 2) - 1).reshape(shape).mean(2)
        m = M[h]; U = ((W @ ((M - P[:, :G])[h] ** 2)) / ws) / ((W @ (m ** 2)) / ws - ((W @ m) / ws) ** 2)
    return loud, U, bias, price


if __name__ == "__main__":
    t = time.time(); jobs = [(s, l) for s in range(int(sys.argv[1])) for l in FULL]
    with ProcessPoolExecutor(int(sys.argv[2])) as p:
        R = list(p.map(one, jobs, chunksize=1))
    print(f"the {G} best-read measures: real reads {READ.min():.2f} to {READ.max():.2f}, median {np.median(READ):.2f}; lesion load {READ[LES]:.2f}, right lateral ventricle {READ[VEN]:.2f}")
    for loud in FULL:
        U, b, pr = (np.array([r[i] for r in R if r[0] == loud]) for i in (1, 2, 3)); n = len(U); up = 1 - U[:, 0]
        print(f"\nstrength {loud}: {n} made-up data sets, reads {up.mean(0).min():.2f} to {up.mean(0).max():.2f}, median {np.median(up):.2f}; bias with nothing adjusted {pr[:, 0].mean():.3f}")
        def verdict(name, bias):
            am = np.abs(bias - pr * U).mean(2); lo, hi = np.percentile(am[:, 1:], [2.5, 97.5], axis=1); ok, no = np.sum(hi <= .05), np.sum(lo > .05)
            print(f"  {name}: average miss {am[:, 0].mean():.3f} ({am[:, 0].min():.3f} to {am[:, 0].max():.3f}), interval {lo.mean():.3f} to {hi.mean():.3f}: gives the size {ok}, unclear {n - ok - no}, does not {no}")
        verdict("as it comes out", b); print(f"    bias minus the rule: {(b - pr * U)[:, 0].mean():+.3f}")
        if loud == 1:
            verdict("wrong shape, square root", b * np.sqrt(1 / np.clip(U, .02, None))); verdict("wrong shape, square", b * U); verdict("wrong shape, the same for every measure", np.broadcast_to(b.mean(2, keepdims=True), b.shape))
        for name, j in (("lesion load", LES), ("ventricle", VEN)):
            L, H = np.percentile(b[:, 1:, j], [2.5, 97.5], axis=1); ms = (b - pr * U)[:, :, j]; ml, mh = np.percentile(ms[:, 1:], [2.5, 97.5], axis=1)
            print(f"  {name}: unread {U[:, 0, j].mean():.2f}, bias left {b[:, 0, j].mean():.3f}, interval +-{(H - L).mean() / 2:.3f}; clear bias {np.sum(L > .10)}, unclear {np.sum((L <= .10) & (H >= .10))}, little {np.sum(H < .10)}; minus the rule {ms[:, 0].mean():+.3f}, interval +-{(mh - ml).mean() / 2:.3f}")
    print(round(time.time() - t), "s")
