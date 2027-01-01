"""Stage 307, side check (rules in ../NOTES.md, written first): does a treatment-effect estimate survive when some people have only T1 and the others only FLAIR? Saved codes, no training.
    python either307.py run PROCS 0|1 ; python either307.py rule"""
import json, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parent))
import shortcut307 as S
import numpy as np
from joblib import Parallel, delayed
AE = S.OLD / "codes"; SEEDS = range(66, 76); KIND = ("random", "linked"); WAYS = ("one", "to T1", "to FLAIR", "apart")
CODES = [("contrastive", s) for s in SEEDS] + [("autoencoder", s) for s in SEEDS] + [("components", 64), ("components", 128)]
FAMILY = {"contrastive": [f"contrastive|{s}" for s in SEEDS], "autoencoder, 10 units": [f"autoencoder|{s}" for s in SEEDS], "principal components, 64 units": ["components|64"], "principal components, 128 units": ["components|128"]}


def codes(name, s):
    if name == "contrastive": x = S.load(f"fixed10_s{s}")[2]; return x["T1"], x["FLAIR"]
    if name == "components": d = np.load(H / "pca_codes.npz"); return d["t1"][:, :s].astype(float), d["flair"][:, :s].astype(float)
    d = np.load(AE / f"ssl_ae_recon_restail_t104_causal_nofield_fixedpos_c10_20k_a100_s{s}.npz", allow_pickle=True); assert np.array_equal(d["z_content"], np.load(S.C / S.FILES["fixed10_s66"], allow_pickle=True)["z_content"])
    return np.asarray(d["emb_view1"], float), np.asarray(d["emb_view2"], float)


def mapped(a, b):
    """b moved into a's space by a ridge map fitted on the other 800 people, who have both scans."""
    import own_directions as O
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import cross_val_predict
    return cross_val_predict(RidgeCV(alphas=np.logspace(-3, 4, 15)), (b - b.mean(0)) / b.std(0), a, cv=O.FOLDS)


def flair(kind, t, treated):
    u = np.random.default_rng([307, KIND.index(kind), t]).random(len(treated)); return u < (.5 if kind == "random" else np.where(treated == 1, .8, .2))


def estimate(m, x, extra=()):
    from eval.causal.effect_estimation import estimate_ate, make_folds
    return estimate_ate(m.treatment, m.outcome, np.column_stack([m.covariates, *extra, x]), make_folds(m.treatment, 5, 0), learner="rbf", clip=0.025, seed=0, tabular_width=3 + len(extra))["ate"] - m.ate


def piece(name, s, half):
    S.T = range(50 * half, 50 * half + 50); return one(name, s)


def one(name, s):
    z = S.load("fixed10_s66")[0]; a, b = codes(name, s); out = {k: [] for k in ("T1", "FLAIR", *(f"{k}, {w}" for k in KIND for w in (WAYS if name != "contrastive" else WAYS[:1])))}
    if name != "contrastive": ba, ab, a0, b0 = mapped(a, b), mapped(b, a), a - a.mean(0), b - b.mean(0)
    for t in S.T:
        m = S.study(z, S.SEVEN, t); out["T1"].append(estimate(m, a)); out["FLAIR"].append(estimate(m, b))
        for k in KIND:
            f = flair(k, t, m.treatment); g = f[:, None]; out[f"{k}, one"].append(estimate(m, np.where(g, b, a)))
            if name != "contrastive":
                out[f"{k}, to T1"].append(estimate(m, np.where(g, ba, a))); out[f"{k}, to FLAIR"].append(estimate(m, np.where(g, b, ab))); out[f"{k}, apart"].append(estimate(m, np.column_stack((np.where(g, 0, a0), np.where(g, b0, 0))), (f.astype(float),)))
    return f"{name}|{s}", out, tell(a, b)


def tell(a, b):
    """Can the scan be told from the code? AUC on held-out people (both scans of a person in one fold), the better of a straight-line and a curved classifier."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    x, y, g = np.vstack((a, b)), np.r_[np.zeros(len(a)), np.ones(len(b))], np.tile(np.arange(len(a)), 2); f = lambda c: roc_auc_score(y, cross_val_predict(make_pipeline(StandardScaler(), c), x, y, groups=g, cv=GroupKFold(5), method="decision_function"))
    return [f(LogisticRegression(max_iter=2000)), f(SVC())]


def run(procs, half):
    """half 0 or 1: the studies in two halves that do not depend on each other; the rule puts them back together."""
    t = time.time(); R, A = {}, {}; S.T = range(50 * half, 50 * half + 50); cs = sorted(CODES, key=lambda c: (c[0] != "components", c[0] != "autoencoder", -c[1]))
    for k, o, a in Parallel(n_jobs=procs, batch_size=1)(delayed(piece)(*c, half) for c in cs): R[k], A[k] = o, a
    (H / f"either_{half}.json").write_text(json.dumps({"error": R, "auc": A})); print(f"half {half}: {len(R)} codes in {time.time() - t:.0f} s")


def rule():
    D, D1 = (json.loads((H / f"either_{h}.json").read_text()) for h in (0, 1)); E = {n: {k: v + D1["error"][n][k] for k, v in e.items()} for n, e in D["error"].items()}; L = []; assert all(len(v) == 100 for e in E.values() for v in e.values()); say = lambda s: (L.append(s), print(s)); a = lambda fam, k: np.array([E[n][k] for n in FAMILY[fam]]); rng = np.random.default_rng(307); f = lambda x, d: f"{x:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
    dr = [(rng.integers(0, 10, 10), rng.integers(0, 10, 10), rng.integers(0, 100, 100)) for _ in range(10000)]; rm = lambda x: np.sqrt((x**2).mean(1)).mean(); best, loss, boot = {}, {}, {}
    for fam in FAMILY:
        A = np.array([D["auc"][n] for n in FAMILY[fam]]).max(1).mean(); say(f"\n{fam} ({len(FAMILY[fam])} codes): everyone T1 {a(fam, 'T1').mean():.3f}, everyone FLAIR {a(fam, 'FLAIR').mean():.3f}; telling the scan from the code, AUC {A:.2f}")
        for k in KIND:
            ways = [w for w in WAYS if f"{k}, {w}" in E[FAMILY[fam][0]]]; b = {w: a(fam, f"{k}, {w}").mean() for w in ways}; w = min(b, key=lambda q: abs(b[q])); best[fam, k] = w; m = a(fam, f"{k}, {w}") - (a(fam, "T1") + a(fam, "FLAIR")) / 2
            boot[fam, k] = np.array([m[np.ix_(i if fam == "contrastive" else j if len(m) > 1 else [0], s)].mean() for i, j, s in dr]); loss[fam, k] = m.mean()
            say(f"  {k:6s} mix: " + ", ".join(f"{q} {v:.3f} (error {rm(a(fam, f'{k}, {q}')):.3f})" for q, v in b.items()) + f"; best way: {w}; mixing loss {f(loss[fam, k], boot[fam, k])}")
    ok = [np.abs(np.percentile(boot["contrastive", k], [2.5, 97.5])).max() < .02 for k in KIND]; say(f"\nM1, either scan will do: {'passes' if all(ok) else 'does not pass'} ({', '.join(f'{k} {bool(o)}' for k, o in zip(KIND, ok))})")
    for fam in list(FAMILY)[1:]:
        for k in KIND:
            d = boot[fam, k] - boot["contrastive", k]; x = loss[fam, k] - loss["contrastive", k]; lo, hi = np.percentile(d, [2.5, 97.5]); say(f"M2, {fam}, {k}: loses {f(x, d)} more than the contrastive code: {'pays' if x >= .02 and lo > 0 else 'mixes as well' if -.02 < lo and hi < .02 else 'not settled'}")
    say("\nDescribed, bias in the mixed study, other code's best way minus the contrastive code"); [say(f"  {fam}, {k}: {f(a(fam, f'{k}, {best[fam, k]}').mean() - a('contrastive', f'{k}, one').mean(), np.array([a(fam, f'{k}, {best[fam, k]}')[np.ix_(j if len(FAMILY[fam]) > 1 else [0], s)].mean() - a('contrastive', f'{k}, one')[np.ix_(i, s)].mean() for i, j, s in dr[:3000]]))}") for fam in list(FAMILY)[1:] for k in KIND]
    (H / "either.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__": run(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1] == "run" else rule()
