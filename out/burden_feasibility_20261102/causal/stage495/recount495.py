"""Stage 495, gate 3: the formula made and counted again. Raw numbers of a few people by scipy; the weights by Cholesky, scipy's SVD and sklearn's falling line; graphs by the second reader and PC (stages 433, 488, 489); own intervals and words.
Shared with the first program: the raw numbers of everybody (checked on a few people), who the people are, their folds and measures, the made-up studies, the draws of people.
  python recount495.py numbers | fit | graphs | compare"""
import json
import sys

import numpy as np

import new495 as N
import recount489 as R9

O, SEEDS, T = N.O, N.SEEDS, 1.25
R9.MAIN = {"k": ("againk", False, 0), "m": ("againm", False, 0)}


def by_hand(x, brain, filters):
    """One scan's numbers, from the words of stage 476's rules."""
    from scipy.ndimage import convolve, gaussian_filter

    mask = np.zeros(x.size, bool)
    mask[brain] = True
    mask = mask.reshape(x.shape)
    keep = np.zeros_like(mask)
    keep[::2, ::2, ::2] = mask[::2, ::2, ::2]
    near, v, maps = gaussian_filter(mask.astype(np.float64), 2.5, mode="constant")[keep], np.where(mask, x.astype(np.float64), 0), []
    for m, w in enumerate(filters):
        gap, blur = ((1, 0), (2, .7), (3, 1.4))[m // 4]
        wide = np.zeros((2 * gap + 1,) * 3)
        wide[::gap, ::gap, ::gap] = w
        maps.append(np.abs(convolve(gaussian_filter(v, blur, mode="constant") if blur else v, wide, mode="constant")))
    return np.concatenate([gaussian_filter(np.where(mask, q, 0), 2.5, mode="constant")[keep] / near for q in (*maps, v)])


def numbers():
    from joblib import Parallel, delayed

    import recount495 as me

    both, n, _ = N.scans()
    f = np.random.default_rng(1).normal(size=(12, 3, 3, 3))
    f -= f.mean((1, 2, 3), keepdims=True)
    f /= np.sqrt((f**2).sum((1, 2, 3), keepdims=True))
    rows, far = [0, n // 2, n - 1, n, (n + len(both[0])) // 2, len(both[0]) - 1], {}
    for x, view in zip(both, N.VIEWS):
        brain, theirs = np.load(O / f"local/brain_{view}.npy"), np.load(O / f"local/raw_{view}.npy", mmap_mode="r")
        mine = np.stack(Parallel(n_jobs=6)(delayed(me.by_hand)(np.asarray(x[r]), brain, f) for r in rows))
        far[view] = float((np.abs(mine - theirs[rows]) / np.maximum(theirs[:n].std(0), 1e-12)).max())
    (O / "again_raw.json").write_text(json.dumps(far))
    print("RAW NUMBERS", far, flush=True)


def coordinates(raw, n):
    """Scaled numbers as places on the training people's patterns."""
    from scipy.linalg import eigh

    k = raw.shape[1] // 13
    gram = np.zeros((len(raw), n))
    for m in range(13):
        x = np.asarray(raw[:, m * k:(m + 1) * k], np.float64)
        spread = x[:n].std(axis=0)
        x = (x - x[:n].mean(axis=0)) / np.clip(spread, np.percentile(spread, 5), None)
        x = np.minimum(np.maximum(x, -5), 5)
        x -= x[:n].mean(axis=0)
        gram += np.dot(x, x[:n].T)
    lam, u = eigh(gram[:n])
    good = lam > lam.max() * 1e-9
    return np.dot(gram, u[:, good]) / np.sqrt(lam[good]), lam[good].mean() / n


def pairs(a, b, ua, ub, alpha):
    """Directions of a and b that agree best, held back by alpha."""
    from scipy.linalg import cholesky, solve_triangular, svd

    a, b = a - a.mean(0), b - b.mean(0)
    la, lb = (cholesky(x.T @ x / len(x) + alpha * u * np.eye(x.shape[1]), lower=True) for x, u in ((a, ua), (b, ub)))
    middle = solve_triangular(lb, solve_triangular(la, a.T @ b / len(a), lower=True).T, lower=True).T
    left, r, right = svd(middle, full_matrices=False, lapack_driver="gesvd")
    on = r > 1e-6 * r[0]
    return solve_triangular(la.T, left[:, on]), solve_triangular(lb.T, right[on].T)


def fit():
    from joblib import Parallel, delayed
    from sklearn.isotonic import IsotonicRegression

    import recount495 as me

    note = json.loads((O / "formula.json").read_text())
    n, at = note["training people"], N.scans()[2]
    (a, ua), (b, ub) = (coordinates(np.load(O / f"local/raw_{v}.npy", mmap_mode="r"), n) for v in N.VIEWS)
    parts, alphas = np.array_split(np.random.default_rng(476).permutation(n), 5), np.logspace(-3, 2, 21)
    r = Parallel(n_jobs=6)(delayed(me.left_out)(a[:n], b[:n], ua, ub, alpha, o) for alpha in alphas for o in parts)
    lines = []
    for i in range(len(alphas)):
        five = r[5 * i:5 * i + 5]
        lines.append(np.mean([x[:min(map(len, five))] for x in five], axis=0))
    best = int(np.argmax([(np.clip(x, 0, None) ** 2).sum() for x in lines]))
    s = np.clip(IsotonicRegression(increasing=False).fit_transform(np.arange(len(lines[best])), lines[best]), 0, None)
    k = min(int((np.cumsum(s**2) / (s**2).sum() < .99).sum()) + 1, 512, int((s > 0).sum()))
    wa, wb = pairs(a[:n], b[:n], ua, ub, alphas[best])
    unit = [x @ w[:, :k] / (x[:n] @ w[:, :k]).std(0) for x, w in ((a, wa), (b, wb))]
    far = {"held back": abs(float(alphas[best]) - note["held back"])}
    for v, name in (("k", "formula"), ("m", "formulam")):
        loud = (s[:k] / s[0]) ** (1 + 2 * note["turned down"][v])
        q = int((np.cumsum(loud**2) / (loud**2).sum() < .99).sum()) + 1
        code = np.stack([x[at, :q] * loud[:q] / np.sqrt((loud[:q] ** 2).mean()) for x in unit])
        turn = np.linalg.qr(np.random.default_rng(398).standard_normal((q, q)))[0]
        with np.load(O / f"local/{name}_42.npz") as d:
            first = d["clean"]
        far[f"{v}, numbers kept"] = abs(first.shape[2] - q)
        if first.shape == code.shape:  # which way round a mixture counts is free; the first program's way, because the fixed turn after it is not free of it (AMENDMENT.md)
            code = code * np.sign(((first @ turn.T) * code).sum((0, 1)))
            far[f"{v}, numbers"] = float(np.abs(first - code @ turn).max() / first.std())
        np.savez(O / f"local/again{v}_42.npz", clean=code @ turn)
        one, two = (sum(c @ c.T for c in x) for x in (first, code))
        far[f"{v}, products between people"] = float(np.abs(one - two).max() / np.abs(np.diag(one)).mean())
    (O / "again_fit.json").write_text(json.dumps(far))
    print("FIT AGAIN", far, flush=True)


def left_out(a, b, ua, ub, alpha, out):
    inside = np.setdiff1d(np.arange(len(a)), out)
    wa, wb = pairs(a[inside], b[inside], ua, ub, alpha)
    x, y = a[out] @ wa, b[out] @ wb
    x, y = x - x.mean(0), y - y.mean(0)
    return (x * y).sum(0) / np.sqrt((x**2).sum(0) * (y**2).sum(0) + 1e-300)


def one(version):
    R9.one(version, 42)


def graphs():
    from joblib import Parallel, delayed

    import recount495 as me

    Parallel(n_jobs=2)(delayed(me.one)(v) for v in R9.MAIN)
    print("AGAIN DONE", flush=True)


def words(score, stand):
    """score(version) -> (copies, 1 + subsets); stand: is the formula fitted here good enough. Every word of RULES.md, once more."""
    def gap(a, b):
        x, y = score(a), score(b)
        if len(x) < len(y):
            x = np.repeat(x, len(y), 0)
        return R9.graph_ends(x - y)

    def network(a, b):
        mean, low, high = gap(a, b)
        if high < .05:
            return "FORMULA DOES AS WELL"
        if not stand:
            return "NOT READ"
        return "NEEDS THE NETWORK" if mean >= .05 and low > 0 else "CAN'T TELL"

    def better(a, b):
        mean, low, high = gap(a, b)
        return "BETTER GRAPH" if mean >= .05 and low > 0 else "WORSE GRAPH" if mean <= -.05 and high < 0 else "NO CLEAR DIFFERENCE"

    out = {"stand-in": "GOOD ENOUGH" if stand else "TOO WEAK", "1": network("n", "m"), "2": network("s", "k"), "3, m": better("m", "c"), "3, k": better("k", "c")}
    if out["1"] == "FORMULA DOES AS WELL":
        out["in one line"] = "the better graph comes from what is asked for, not from the network" if out["3, m"] == "BETTER GRAPH" else "the formula does as well as the network; its own lead over the usual network is not shown"
    else:
        out["in one line"] = "the better graph takes the network" if out["1"] == "NEEDS THE NETWORK" else "can't tell whether the better graph takes the network"
    return out


def compare():
    far, score, extra = {}, {}, {}
    for v in N.F1.VERSIONS:
        rows = []
        for s in (42,) if v in N.ONE_COPY else SEEDS:
            with np.load(O / f"parts/{v}_{s}_side.npz") as d:
                rows.append(d["score"])
                first = {k: d[k] for k in ("whole", "own", "found")}
                extra[v] = [float(d[k][0]) for k in ("agreement", "measures")]
            if v in R9.MAIN:
                twice = json.loads((O / f"again/{v}_{s}.json").read_text())
                far[f"F1 {v}"] = abs(twice["F1"] - float(rows[-1][0]))
                for w in first:
                    far[f"{w} {v}"] = float(np.nanmax(np.abs(np.array(twice[w]) - first[w][0])))
        score[v] = np.stack(rows)
    raw, again, known = (json.loads(f.read_text()) for f in (O / "again_raw.json", O / "again_fit.json", N.HERE / "known.json"))
    stand = extra["k"][0] >= known["exact formula"]["agreement"] - .03 and extra["k"][1] >= known["exact formula"]["253 measures"] - .010
    mine, theirs = words(lambda v: score[v], stand), json.loads((O / "answer.json").read_text())["words"]
    top = {w: max(x for k, x in far.items() if k.startswith(w)) for w in ("F1", "whole", "own", "found")} | {"raw numbers": max(raw.values()), "weights": max(again.values())}
    out = {"largest distances": top, "words, second program": mine, "same words": mine == theirs}
    out["ok"] = bool(top["raw numbers"] <= .02 and top["weights"] <= .002 and max(top["F1"], top["whole"], top["own"]) <= .002 and mine == theirs)
    (O / "again.json").write_text(json.dumps(out, indent=1))
    print("SECOND PROGRAM", "AGREES" if out["ok"] else "DIFFERS", json.dumps(top), "same words:", mine == theirs, flush=True)


if __name__ == "__main__":
    import recount495 as me

    {"numbers": me.numbers, "fit": me.fit, "graphs": me.graphs, "compare": me.compare}[sys.argv[1]]()
