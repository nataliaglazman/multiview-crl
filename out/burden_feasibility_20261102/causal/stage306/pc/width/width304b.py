"""Stage 304, quick check U2 (rules in NOTES.md, written first): does extra width cost precision when people are few? New simulated studies, and the
benchmark's learner with fixed penalties and with penalties tuned by cross-validation. No training.
    python width304b.py gate ; python width304b.py 250|1000 PROCS ; python width304b.py rule"""
import json, sys, time
import numpy as np
from joblib import Parallel, delayed
import width304 as U
H = U.H; WIDTHS = (("contrastive", 10), ("contrastive", 16), ("contrastive", 24), ("contrastive", 32), ("second", 10), ("second", 128)); GRID = (1.0, 10.0, 100.0, 1000.0)
SETUP = {250: (range(10, 20), 4), 1000: (range(10, 30), 1)}  # new studies; groups of people


def learner(kind):
    """The estimator's own models, or the same ones with their penalties chosen by cross-validation (the fixed value up to 1,000 times stronger)."""
    import eval.causal.effect_estimation as EE
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, Ridge, RidgeCV
    EE.LogisticRegression = LogisticRegression if kind == "fixed" else lambda max_iter: LogisticRegressionCV(Cs=[1 / g for g in GRID], cv=3, scoring="neg_log_loss", max_iter=max_iter)
    EE.Ridge = Ridge if kind == "fixed" else lambda alpha: RidgeCV(alphas=[alpha * g for g in GRID])


def errors(z, adj, own, block, tasks, groups):
    """Estimate minus truth for each study: the benchmark's own steps (tabular_benchmark.benchmark), one block at a time."""
    import eval.causal.tabular_benchmark as TB
    out = []
    for r in groups:
        for t in tasks:
            m = TB.simulate_tabular(z[r], seed=t, effect=1.0, heterogeneity=0.0, confounding=1.0, overlap=0.1, image_adjacency=adj, own_noise=own[r]); w = m.covariates
            x = w if block is None else np.column_stack((w, block[r]))
            out.append(TB.estimate_ate(m.treatment, m.outcome, x, TB.make_folds(m.treatment, 5, 0), learner="rbf", clip=0.025, seed=0, tabular_width=w.shape[1])["ate"] - m.ate)
    return out


def noisy(x, seed, width):
    """Unrelated units with a real unit's spread, up to `width` units per scan."""
    r = np.random.default_rng([3042, seed, width]); add = lambda a: np.column_stack((a, np.sqrt(np.mean(a.std(0) ** 2)) * r.standard_normal((len(a), width - a.shape[1]))))
    return np.column_stack((add(x["T1"]), add(x["FLAIR"])))


def one(code, kind, people):
    _, z, _, adj, own, x = U.load(code); tasks, k = SETUP[people]; learner(kind)
    groups = [np.arange(len(z))] if k == 1 else np.array_split(np.random.default_rng(3042).permutation(len(z)), k); name = f"{code[0]}{code[1]}_s{code[2]}"
    B = {name: x["both"]}
    if code == ("contrastive", 10, 66): B.update({"true factors": z, "nothing": None})
    if code[:2] == ("contrastive", 10) and kind == "fixed": B.update({f"noise{w}_s{code[2]}": noisy(x, code[2], w) for w in U.PADS})
    return {f"{k_} / {kind}": errors(z, adj, own, b, tasks, groups) for k_, b in B.items()}


def gate():
    E, Q = (json.loads((H / f"{n}.json").read_text()) for n in ("effects", "quarters")); worst = 0; learner("fixed")
    for c in (("contrastive", 32, 77), ("second", 128, 167), ("contrastive", 10, 70)):
        _, z, _, adj, own, x = U.load(c); k = f"{c[0]}{c[1]}_s{c[2]} / both"; g = np.array_split(np.random.default_rng(304).permutation(len(z)), 4)
        worst = max(worst, np.abs(np.array(errors(z, adj, own, x["both"], range(10), [np.arange(len(z))])) - E[k][0]).max(), np.abs(np.array(errors(z, adj, own, x["both"], range(10), g[:1])) - Q[k][0]).max())
    json.dump({"largest": float(worst), "passes": bool(worst <= 1e-9)}, open(H / "gate_u2.json", "w")); print(f"gate: largest difference from U's estimates {worst:.1e}")


def run(people, procs):
    t = time.time(); jobs = [((m, w, s), kind, people) for kind in ("tuned", "fixed") for m, w in sorted(WIDTHS, key=lambda a: -a[1]) for s in U.SEEDS[m, w]]; res = {}
    for o in Parallel(n_jobs=procs)(delayed(one)(*j) for j in jobs): res.update(o)
    json.dump(res, open(H / f"u2_{people}.json", "w")); print(f"{people} people: {len(res)} arms in {time.time() - t:.0f} s")


def word(r):
    return "extra width costs precision" if r[0] >= 1.25 and r[1] > 1 else "extra width costs no precision" if r[0] < 1.10 and r[2] < 1.25 else "not decided"


def rule():
    g = json.loads((H / "gate_u2.json").read_text()); D = {n: json.loads((H / f"u2_{n}.json").read_text()) for n in SETUP}; rng = np.random.default_rng(3042)
    L = [f"Gate: {'passes' if g['passes'] else 'FAILS'} (largest difference from U's estimates {g['largest']:.1e})", "", "Both scans, new studies                | error of one study (RMSE): 250 people fixed / tuned, 1,000 people fixed / tuned | average bias, same order"]
    arr = lambda n, m, w, k: np.array([D[n][f"{m}{w}_s{s} / {k}"] for s in U.SEEDS.get((m, w), U.SEEDS["contrastive", 10])]); rm = lambda a: np.sqrt((a ** 2).mean(-1)); cells = [(n, k) for n in (250, 1000) for k in ("fixed", "tuned")]
    for m, w in WIDTHS: L.append(f"{U.LABEL.get(m, m):28s} {w:4d} units | " + " / ".join(f"{rm(arr(n, m, w, k)).mean():.3f}" for n, k in cells) + " | " + " / ".join(f"{arr(n, m, w, k).mean():+.3f}" for n, k in cells))
    for m in ("true factors", "nothing"): L.append(f"{m:39s} | " + " / ".join(f"{rm(np.array(D[n][f'{m} / {k}'])):.3f}" for n, k in cells) + " | " + " / ".join(f"{np.mean(D[n][f'{m} / {k}']):+.3f}" for n, k in cells))
    for w in U.PADS: L.append(f"10 units + noise units       {w:4d} units | " + " / ".join(f"{rm(arr(n, 'noise', w, 'fixed')).mean():.3f}" for n in (250, 1000)) + " (fixed, 250 / 1,000 people) | " + " / ".join(f"{arr(n, 'noise', w, 'fixed').mean():+.3f}" for n in (250, 1000)))
    L.append("\nRatio of RMSE, wide / 10 units [95%, codes and studies resampled]" + ("" if g["passes"] else ": THE GATE FAILS, no verdict"))
    for t, wide, ref in (("A, 24 and 32 units against 10", (("contrastive", 24), ("contrastive", 32)), ("contrastive", 10)), ("B, 128 units against 10, simpler network", (("second", 128),), ("second", 10))):
        for n in SETUP:
            for k in ("tuned", "fixed"):
                a, b = np.concatenate([arr(n, *w, k) for w in wide]), arr(n, *ref, k); S = a.shape[1]; q = []
                for _ in range(10000):
                    s = rng.integers(0, S, S); q.append(rm(a[rng.integers(0, len(a), len(a))][:, s]).mean() / rm(b[rng.integers(0, len(b), len(b))][:, s]).mean())
                r = (rm(a).mean() / rm(b).mean(), *np.percentile(q, [2.5, 97.5])); L.append(f"  {t}; {n:4d} people; {k}: {r[0]:.2f} [{r[1]:.2f}, {r[2]:.2f}]" + (f": {word(r)}" if k == "tuned" else f" (no rule: would read '{word(r)}')"))
    print("\n".join(L)); (H / "rules_u2.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    {"gate": gate, "rule": rule}[sys.argv[1]]() if sys.argv[1] in ("gate", "rule") else run(int(sys.argv[1]), int(sys.argv[2]))
