"""The two cells of the comparison that already exist (scans without the shortcut): whole-brain 128 units (G128) and regions 16 x 8 units (ER). Bias on stage 307's 100 studies, own parts and unread shares
with stage 300's reader (one kernel per block of units allowed). No training.   python score.py bias|read|check PROCS"""
import json, os, sys, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"; warnings.filterwarnings("ignore")
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent / "shortcut/stage307"))
import shortcut307 as S
import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import cho_factor, cho_solve
SEEDS = range(166, 171); G = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_codebatch_predict0_c128_20k_s{}.npz"
FILES = {**{f"whole_s{s}": H / "codes" / G.format(s) for s in SEEDS}, **{f"region_s{s}": H / "codes" / f"er_s{s}.npz" for s in SEEDS}}
C_ALL, C_BLOCK, ALPHAS = (.01, .03, .1, .3, 1., 3., 10.), (.03, .1, .3, 1., 3.), (1e-4, 1e-3, 1e-2, 1e-1, 1., 10.)  # stage 300's reader300.py


def codes(name):
    d = np.load(FILES[name], allow_pickle=True); a, b = ((d["emb_view1"], d["emb_view2"]) if "emb_view1" in d.files else d["code_test"])
    a, b = np.asarray(a, float), np.asarray(b, float); return {"T1": a, "FLAIR": b, "both": np.column_stack((a, b))}


def reader(x, y, width=8):
    """reader300.read's 'blocks' reader, many targets at once: whole-code kernels, one kernel per block averaged, and half-and-half mixes; each target picks its own by 3-fold CV inside the same 5 folds."""
    import own_directions as O
    from sklearn.model_selection import KFold
    x, y = O.standardized(x), O.standardized(y); n, d = x.shape; sq = lambda u: np.maximum((u**2).sum(1)[:, None] + (u**2).sum(1) - 2 * u @ u.T, 0); D = sq(x); B = [sq(x[:, i : i + width]) for i in range(0, d, width)]
    W = [np.exp(-c / d * D) for c in C_ALL]; K = [np.mean([np.exp(-c / width * b) for b in B], 0) for c in C_BLOCK]; ks = W + K + [(a + b) / 2 for a in W for b in K]; p = np.empty_like(y); del D, B
    solve = lambda k, i, o, t, al: k[np.ix_(o, i)] @ cho_solve(cho_factor(k[np.ix_(i, i)] + al * np.eye(len(i)), lower=True, check_finite=False), t, check_finite=False)
    for tr, te in O.FOLDS.split(x):
        s = np.zeros((len(ks), len(ALPHAS), y.shape[1]))
        for a, b in KFold(3).split(tr):
            i, o = tr[a], tr[b]; tot = ((y[o] - y[o].mean(0)) ** 2).sum(0)
            for q, k in enumerate(ks):
                for r, al in enumerate(ALPHAS): s[q, r] += 1 - ((y[o] - solve(k, i, o, y[i], al)) ** 2).sum(0) / tot
        best = s.reshape(-1, y.shape[1]).argmax(0)
        for m in np.unique(best): j = np.flatnonzero(best == m); p[np.ix_(te, j)] = solve(ks[m // len(ALPHAS)], tr, te, y[tr][:, j], ALPHAS[m % len(ALPHAS)])
    return 1 - ((y - p) ** 2).mean(0) / y.var(0), p


def read_one(name, h):
    z, own, _ = S.load("fixed10_s66"); y = np.column_stack([own] + [S.score(z, S.SIX, t) for t in S.T] + [z]); r, _ = reader(codes(name)[h], y); return name, h, r[:7].tolist(), (1 - r[7:107]).tolist(), (1 - r[107:]).tolist()


def bias_one(name, part, ts):
    z, _, _ = S.load("fixed10_s66"); x = codes(name)["both"]
    if part == "true": s = (z - z.mean(0)) / z.std(0) * np.sqrt(np.mean(x.std(0) ** 2)); x = np.column_stack((s, x))  # the true factors at the code's own scale: what the adjustment itself leaves
    return name, part, list(ts), [S.error(z, S.SIX, t, x) for t in ts]


if __name__ == "__main__":
    what, procs, t0 = sys.argv[1], int(sys.argv[2]), time.time()
    if what == "read":
        R = Parallel(n_jobs=procs)(delayed(read_one)(n, "both") for n in FILES); (H / "read_plain.json").write_text(json.dumps(R))
        for a in ("whole", "region"):
            o = np.array([r[2] for r in R if r[0].startswith(a)]); u = np.array([r[3] for r in R if r[0].startswith(a)]); print(f"{a:7s} own parts, both scans: " + "  ".join(f"{n} {v:.2f}" for n, v in zip(S.NAMES, o.mean(0))) + f" | sd between seeds {np.round(o.std(0, ddof=1), 3).tolist()} | unread share {u.mean():.3f}")
    elif what == "bias":
        J = [(n, p, range(a, a + 25)) for p in ("code", "true") for n in FILES for a in range(0, 100, 25)]; R = {}
        for n, p, ts, e in Parallel(n_jobs=procs)(delayed(bias_one)(*j) for j in J): R.setdefault(f"{n}|{p}", {}).update(zip(ts, e))
        R = {k: [v[t] for t in range(100)] for k, v in R.items()}; (H / "bias_plain.json").write_text(json.dumps(R))
        for a in ("whole", "region"):
            for p in ("code", "true"): e = np.array([R[f"{a}_s{s}|{p}"] for s in SEEDS]); print(f"{a:7s} {'code' if p == 'code' else 'code + true factors':20s} bias {e.mean():+.3f} (codes {e.mean(1).min():+.3f} to {e.mean(1).max():+.3f}); one study's error {np.sqrt((e**2).mean(1)).mean():.3f}")
    print(f"{time.time() - t0:.0f} s")
