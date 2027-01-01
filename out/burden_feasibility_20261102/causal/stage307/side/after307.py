"""Stage 307, side check: looked at AFTER M1 did not pass, described only. Does the mixing loss come from a small shift between a person's two codes?
    python after307.py mix PROCS ; python after307.py ae PROCS"""
import json, sys, time
import either307 as E
import numpy as np
from joblib import Parallel, delayed
S = E.S


def mix(s):
    """The contrastive code with each scan's units set to the same mean and spread (as the training stores them), and with separate columns, as the others were given."""
    z = S.load("fixed10_s66")[0]; a, b = E.codes("contrastive", s); f0 = lambda x: (x - x.mean(0)) / x.std(0); sa, sb = f0(a), f0(b); out = {f"{k}, {w}": [] for k in E.KIND for w in ("levelled", "apart")}
    for t in S.T:
        m = S.study(z, S.SEVEN, t)
        for k in E.KIND:
            f = E.flair(k, t, m.treatment); g = f[:, None]; out[f"{k}, levelled"].append(E.estimate(m, np.where(g, sb, sa))); out[f"{k}, apart"].append(E.estimate(m, np.column_stack((np.where(g, 0, a - a.mean(0)), np.where(g, b - b.mean(0), 0))), (f.astype(float),)))
    return s, out, E.tell(sa, sb)


def ae(s):
    """The autoencoder's codes (trained on the fixed-place scans) on the main rules' studies: six factors, both scans."""
    z = S.load("fixed10_s66")[0]; x = np.column_stack(E.codes("autoencoder", s)); return s, [S.error(z, S.SIX, t, x) for t in S.T]


if __name__ == "__main__":
    t0 = time.time(); what, procs = sys.argv[1], int(sys.argv[2]); R = Parallel(n_jobs=procs)(delayed({"mix": mix, "ae": ae}[what])(s) for s in E.SEEDS)
    if what == "ae": e = np.array([r[1] for r in R]); print(f"autoencoder, 10 units, both scans, six factors, 100 studies: bias {e.mean():.3f} (codes {e.mean(1).min():.3f} to {e.mean(1).max():.3f}); one study's error {np.sqrt((e**2).mean(1)).mean():.3f}")
    else:
        D = [json.loads((E.H / f"either_{h}.json").read_text())["error"] for h in (0, 1)]; g = lambda s, k: np.array(D[0][f"contrastive|{s}"][k] + D[1][f"contrastive|{s}"][k]); rng = np.random.default_rng(307); base = np.array([(g(s, "T1") + g(s, "FLAIR")) / 2 for s in E.SEEDS]); print(f"contrastive: telling the scan from the levelled code, AUC {np.mean([max(r[2]) for r in R]):.2f}")
        for k in E.KIND:
            for w in ("as it comes", "levelled", "apart"):
                e = np.array([g(s, f"{k}, one") for s in E.SEEDS]) if w == "as it comes" else np.array([r[1][f"{k}, {w}"] for r in R]); m = e - base; d = [m[np.ix_(rng.integers(0, 10, 10), rng.integers(0, 100, 100))].mean() for _ in range(5000)]; print(f"  {k:6s} {w:11s} bias {e.mean():.3f}, one study's error {np.sqrt((e**2).mean(1)).mean():.3f}; mixing loss {m.mean():+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
    json.dump([list(r) for r in R], open(E.H / f"after_{what}.json", "w")); print(f"{time.time() - t0:.0f} s")
