"""Stage 329 once more, without gentle329.py and ways323.py: both ways to adjust, one study at a time in plain NumPy, and the rules from the saved errors.

  python check329.py RESULT.json          the rules recounted; the gentler and the usual numbers of two codes and two studies recounted from the codes
"""
import json
import sys

import numpy as np

LINES = {"half": .025, "change": .01}


def rbf(p, q, g):
    return np.exp(-g * (((p[:, None] - q[None]) ** 2).sum(-1)))


def scaled(fit, other, common_from=None):
    mean, sd = fit.mean(0), fit.std(0)
    if common_from is not None:
        sd[common_from:] = np.sqrt((sd[common_from:] ** 2).mean())
    sd = np.where(sd == 0, 1, sd)
    return (fit - mean) / sd, (other - mean) / sd


def logistic(x, a, c, steps=60):
    """Penalized logistic regression by Newton's method: the penalty is |b|^2 / 2 against c times the loss, no penalty on the constant."""
    z, b = np.column_stack([np.ones(len(x)), x]), np.zeros(x.shape[1] + 1)
    keep = np.eye(len(b))
    keep[0, 0] = 0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-z @ b))
        move = np.linalg.solve(c * (z.T * (p * (1 - p))) @ z + keep, c * z.T @ (a - p) - keep @ b)
        b = b + move
        if np.abs(move).max() < 1e-11:
            break
    return b


def ridge(x, y, penalty):
    mean = x.mean(0)
    b = np.linalg.solve((x - mean).T @ (x - mean) + penalty * np.eye(x.shape[1]), (x - mean).T @ (y - y.mean(0)))
    return lambda q: y.mean(0) + (q - mean) @ b


def paper(m, x, light):
    """The paper's doubly robust estimate minus the truth, every penalty times light."""
    from sklearn.model_selection import StratifiedKFold

    a, y = m.treatment.astype(int), m.outcome
    v = np.column_stack((m.covariates, x))
    score = np.empty(len(a))
    for fold, (fit, held) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(a, a)):
        p, q = scaled(v[fit], v[held], common_from=3)
        g, picked = 1 / v.shape[1], np.random.RandomState(fold).permutation(len(fit))[: min(128, len(fit))]
        marks = p[picked]
        u, s, w = np.linalg.svd(rbf(marks, marks, g))
        turn = (u / np.sqrt(np.maximum(s, 1e-12)) @ w).T
        p, q = (np.column_stack((k, rbf(k, marks, g) @ turn)) for k in (p, q))
        b = logistic(p, a[fit], 1 / light)
        e = np.clip(1 / (1 + np.exp(-(b[0] + q @ b[1:]))), .025, .975)
        m0, m1 = (ridge(p[a[fit] == arm], y[fit][a[fit] == arm], light)(q) for arm in (0, 1))
        t = a[held]
        score[held] = m1 - m0 + t * (y[held] - m1) / e - (1 - t) * (y[held] - m0) / (1 - e)
    return score.mean() - m.ate


def adni(m, x, grid, usual=False):
    """ADNI's way for one study: straight line, then a kernel on what it leaves, both penalties chosen by leaving one person out; gentler: the outcome's choices for all, a tenth of each."""
    n = len(m.outcome)
    targets = np.column_stack((m.treatment, m.covariates, m.outcome)).astype(float)
    left = targets.copy()
    for held in np.array_split(np.random.default_rng(141).permutation(n), 5):  # 141: the seed of the study's folds since stage 187
        fit = np.setdiff1d(np.arange(n), held)
        p, q = scaled(x[fit], x[held])
        p, q = scaled(p, q)
        t, k = targets[fit], len(fit)
        centre = np.eye(k) - 1 / k

        def line(penalty, y):
            hat = 1 / k + centre @ p @ np.linalg.solve(p.T @ p + penalty * np.eye(p.shape[1]), p.T @ centre)
            rest = y - hat @ y
            return ((rest / (1 - np.diag(hat))) ** 2).sum(), rest

        def curve(g, penalty, rest):
            gram = rbf(p, p, g / p.shape[1])
            hat = gram @ np.linalg.inv(gram + penalty * np.eye(k))
            return (((rest - hat @ rest) / (1 - np.diag(hat))) ** 2).sum()

        chosen = []
        for j in range(targets.shape[1]):
            y = t[:, j]
            first = min(grid["ridge"], key=lambda c: line(c, y)[0])
            rest = line(first, y)[1]
            chosen.append((first, *min(((g, c) for g in grid["gammas"] for c in grid["alphas"]), key=lambda s: curve(*s, rest))))
        for j in range(targets.shape[1]):
            first, g, c = chosen[j] if usual else (chosen[-1][0] / 10, chosen[-1][1], chosen[-1][2] / 10)
            y = t[:, j]
            b = np.linalg.solve(p.T @ p + first * np.eye(p.shape[1]), p.T @ (y - y.mean()))
            rest = y - y.mean() - p @ b
            left[held, j] -= y.mean() + q @ b + rbf(q, p, g / p.shape[1]) @ np.linalg.solve(rbf(p, p, g / p.shape[1]) + c * np.eye(k), rest)
    return np.linalg.lstsq(np.column_stack((left[:, :4], np.ones(n))), left[:, 4], rcond=None)[0][0] - m.ate


def rules(d, draws=4000, seed=1):
    """The words from the saved errors, with other random draws."""
    rng = np.random.default_rng(seed)
    get = lambda kind, how, size, way: np.array([d["errors"][f"{kind}; {how}; {size}; {way}"][s] for s in sorted(d["errors"][f"{kind}; {how}; {size}; {way}"], key=int)])
    ways = {"the paper's way": ("paper 1", "paper 0.1"), "ADNI's way": ("ADNI as now", "ADNI a tenth")}
    two = lambda x: np.quantile(x, [.025, .975])
    words = {}
    for how in ("both", "T1", "FLAIR"):
        for way, (_, gentle) in ways.items():
            a, c = get("autoencoder", how, 1000, gentle), get("contrastive", how, 1000, gentle)
            s = rng.integers(0, 100, (draws, 100))
            i, j = rng.integers(0, len(a), (draws, len(a))), rng.integers(0, len(c), (draws, len(c)))
            lo, hi = two(np.array([a[i[k]][:, s[k]].mean() - c[j[k]][:, s[k]].mean() for k in range(draws)]))
            g = a.mean() - c.mean()
            words["1", how, way] = "holds" if g >= .025 and lo > 0 else "goes" if hi < .025 else "partly"
    typical = lambda x: np.sqrt((x * x).mean(1)).mean()
    for kind in ("contrastive", "autoencoder"):
        for way, (usual, gentle) in ways.items():
            for size in (1000, 250):
                x, y = get(kind, "both", size, gentle), get(kind, "both", size, usual)
                k = x.shape[1]
                s, i = rng.integers(0, k, (draws, k)), rng.integers(0, len(x), (draws, len(x)))
                if size == 1000:
                    lo, hi = two(np.array([abs(x[i[r]][:, s[r]].mean()) - abs(y[i[r]][:, s[r]].mean()) for r in range(draws)]))
                    v = abs(x.mean()) - abs(y.mean())
                    words["2", kind, way] = "less" if v <= -.01 and hi < 0 else "more" if v >= .01 and lo > 0 else "no clear change"
                lo, hi = two(np.array([typical(x[i[r]][:, s[r]]) / typical(y[i[r]][:, s[r]]) for r in range(draws)]))
                v = typical(x) / typical(y)
                words["3", kind, way, size] = "nothing" if v < 1.1 and hi < 1.25 else "something" if v >= 1.25 and lo > 1 else "not decided"
    return words


def main(path):
    import gentle329 as G
    import score260

    d, worst = json.load(open(path)), 0.0
    G.NOW["people"] = G.people()
    studies = G.draw(np.arange(len(G.NOW["people"][0])), (0, 1))
    for kind in ("contrastive", "autoencoder"):
        x = G.views(kind, 70)["both"]
        for t, m in enumerate(studies):
            for name, mine in (("paper 1", paper(m, x, 1)), ("paper 0.1", paper(m, x, .1)), ("ADNI as now", adni(m, x, score260.GRIDS["wide"], True)), ("ADNI a tenth", adni(m, x, score260.GRIDS["wide"]))):
                far = abs(mine - d["errors"][f"{kind}; both; 1000; {name}"]["70"][t])
                worst = max(worst, far)
                print(f"{kind} 70, study {t}, {name}: {mine:+.6f}, apart {far:.1e}")
    for k, v in rules(d).items():
        print("rule", *k, v.upper())
    print(f"largest distance {worst:.1e}:", "THE SAME" if worst < 2e-3 else "NOT THE SAME")


if __name__ == "__main__":
    main(sys.argv[1])
