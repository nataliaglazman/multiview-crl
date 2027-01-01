"""Stage 490, second program: questions 1 and 2 again for LD and the agnostic network (seed 42), with its own pairing, its own two parts, plain ridge (scikit-learn) and strengths from separate halves of the people.
Shares with the first program the codes, the people, the folds and the measures' own parts.   python recount490.py all | compare"""
import json
import sys

import numpy as np

import labels490 as B

O, NETS = B.O, [("detail", 42), ("agnostic", 42)]
PENALTY = np.logspace(-1, 6, 22)


def pairs(x, y, fit, watch):
    """Paired directions of two codes by whitening with a penalty; the penalty is the one whose first 64 pairs agree best in `watch`."""
    from scipy.linalg import svd

    best = None
    cx, cy = x[fit] - x[fit].mean(0), y[fit] - y[fit].mean(0)
    (ux, sx, vx), (uy, sy, vy) = (svd(c, full_matrices=False) for c in (cx, cy))
    for g in np.logspace(-3, 1.5, 10) * len(fit):
        a, b = ux * (sx / np.sqrt(sx**2 + g)), uy * (sy / np.sqrt(sy**2 + g))
        l, r, m = svd(a.T @ b)
        p, q = vx.T / np.sqrt(sx**2 + g) @ l, vy.T / np.sqrt(sy**2 + g) @ m.T
        s, t = (x - x[fit].mean(0)) @ p, (y - y[fit].mean(0)) @ q
        c = np.array([np.corrcoef(i, j)[0, 1] for i, j in zip(s[watch].T, t[watch].T)])
        if best is None or c[:64].mean() > best[0]:
            best = c[:64].mean(), s, t, c
    return best[1:]


def parts(code, held, fold):
    """T1's and FLAIR's left-over: what stays of a code once the agreeing scores are regressed out (fitted on the training people)."""
    train, new = np.flatnonzero(~held), np.flatnonzero(held)
    watch = np.intersect1d(new, fold)
    x, y = ((c - c[train].mean(0)) / c[train].std(0) for c in code)
    s, t, c = pairs(x, y, train, watch)
    calm = np.convolve(np.r_[np.full(7, c[:8].mean()), c, np.full(7, c[-8:].mean())], np.ones(15) / 15, "valid")
    k = int(np.argmax(calm < .5)) if (calm < .5).any() else len(c)
    out = []
    for z, u in ((x, s[:, :k]), (y, t[:, :k])):
        line = np.linalg.lstsq(np.column_stack([np.ones(len(train)), u[train]]), z[train], rcond=None)[0]
        out.append(z - np.column_stack([np.ones(len(z)), u]) @ line)
    return out, k, np.hstack([s[:, :k], t[:, :k]]), y


def halves(x, zs, times=60):
    """Sum of all squared covariances between x's numbers and those of each z: products of covariances from two separate halves of the people, so chance cancels."""
    r, n, out = np.random.default_rng(4900), len(x), 0.0
    k, ls = x @ x.T, [z @ z.T for z in zs]
    for _ in range(times):
        o = r.permutation(n)
        a, b = o[: n // 2], o[n // 2 :]
        mid = lambda m: (lambda c: c - c.mean(0) - c.mean(1)[:, None] + c.mean())(m[np.ix_(a, b)])
        out += sum((mid(k) * mid(l)).sum() for l in ls) / (len(a) - 1) / (len(b) - 1) / times
    return out


def line(x, y, fit, new, each=True):
    from sklearn.linear_model import RidgeCV

    m, s = x[fit].mean(0), x[fit].std(0) + 1e-12
    x = (x - m) / s / np.sqrt(x.shape[1])
    return RidgeCV(PENALTY / 1e4, alpha_per_target=each).fit(x[fit], y[fit]).predict(x[new])


def one(net):
    p, code = B.people(), np.load(O / "codes.npy", mmap_mode="r")
    held, train, new, own = p.held, np.flatnonzero(~p.held), np.flatnonzero(p.held), p.targets[:, 253:506]
    mine = np.asarray(code[B.POOL.index(net)]).astype(float)
    says = [np.hstack([(lambda z: (z - z[train].mean(0)) / (z[train].std(0) + 1e-12))(np.asarray(code[B.POOL.index(q), v]).astype(float)) for q in B.WITNESSES]) for v in range(2)]
    e, told, ks = np.zeros((2, 2)), {x: np.empty((len(held), 253)) for x in ("whole", "agreeing")}, []
    for fit, o in p.folds:
        left, k, scores, flair = parts(mine, held, fit)
        ks.append(k)
        rest = [x[new] - line(scores, x, train, new, False) for x in says]
        e += [[halves(left[v][new], [rest[u]]) for u in range(2)] for v in range(2)]
        for x, z in (("whole", flair), ("agreeing", flair - left[1])):
            told[x][o] = line(z, own, fit, o)
    low = float(np.sqrt(max(e[0, 1], 0) * max(e[1, 0], 0) / e[0, 0] / e[1, 1]))
    r2 = {x: float((1 - ((own[new] - g[new]) ** 2).sum(0) / ((own[new] - own[new].mean(0)) ** 2).sum(0)) @ p.weight) for x, g in told.items()}
    out = {"low guess": low, "high guess": low**.5, "loss, own FLAIR": r2["whole"] - r2["agreeing"], "own parts, whole and agreeing": list(r2.values()), "agreeing pairs": float(np.mean(ks))}
    (O / f"again/{net[0]}_{net[1]}.json").write_text(json.dumps(out, indent=1) + "\n")
    print("AGAIN", *net, flush=True)


def compare():
    """The second program has no intervals: its value must lie on the same side of every line that decides the first one's word."""
    a, different, seen = json.loads((O / "answer.json").read_text()), [], {}
    for k, s in NETS:
        q, b = a[k]["left .5"], json.loads((O / f"again/{k}_{s}.json").read_text())
        low, high, own = (q[x][3][0] for x in ("low guess", "high guess", "loss, own FLAIR"))
        seen[k] = {"low guess": [low, b["low guess"]], "high guess": [high, b["high guess"]], "loss, own FLAIR": [own, b["loss, own FLAIR"]], "agreeing pairs": [q["agreeing pairs"][0], b["agreeing pairs"]]}
        for x, lines in (("low guess", (.10, .5)), ("high guess", (.5,)), ("loss, own FLAIR", (.01,))):
            different += [f"{k}: {x} on the other side of {t}" for t in lines if (seen[k][x][0] > t) != (seen[k][x][1] > t)]
    (O / "again/compare.json").write_text(json.dumps({"different": different, "first and second": seen}, indent=1) + "\n")
    print("SAME WORDS" if not different else f"DIFFERENT: {different}")


if __name__ == "__main__":
    if sys.argv[1] == "all":
        from joblib import Parallel, delayed

        import recount490 as me

        Parallel(n_jobs=2)(delayed(me.one)(n) for n in NETS)
        print("AGAIN DONE")
    else:
        compare()
