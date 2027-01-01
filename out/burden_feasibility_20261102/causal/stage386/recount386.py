"""Stage 386: W0 and the chosen ways on the 272 counted again with other code (numbers instead of similarity matrices, scikit-learn, scipy), and the WHERE counts in plain Python.
   python recount386.py OUT.json --choice CHOICE.json --result RESULT.json --where WHERE.json --adni DIR --anchors CSV --freesurfer CSV --manifest CSV [--jobs 8]"""
import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import eigh
from scipy.optimize import lsq_linear
from sklearn.linear_model import RidgeCV
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler

ALPHAS = [10 ** (-3 + i / 2) for i in range(17)]
FILES = ["stage330/joined/F16_s42.npz", "stage330/joined/F16_s1.npz", "stage330/joined/F16_s2.npz", "stage352/joined/Ap_s42.npz"]


def scale(f, h):
    s = StandardScaler().fit(f)
    return s.transform(f), s.transform(h)


def loo_ridge(f, h, y):
    """scikit-learn's ridge with its own leave-one-out errors: predictions and each measure's lowest mean squared error."""
    r = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(f, y)
    return np.asarray(r.predict(h)).reshape(len(h), -1), -np.asarray(r.best_score_)


def keep_best(options, y):
    best, out = None, None
    for f, h in options:
        p, e = loo_ridge(f, h, y)
        if best is None:
            best, out = e, p
        else:
            new = e < best * (1 - 1e-9)
            out[:, new], best = p[:, new], np.where(new, e, best)
    return out


def blocks(af, bf, ah, bh, how):
    """Per region: scaled numbers (fitting, held)."""
    (af, ah), (bf, bh), out = scale(af, ah), scale(bf, bh), []
    for r in range(16):
        c = slice(32 * r, 32 * r + 32)
        if how == "average":
            out.append(scale(af[:, c] + bf[:, c], ah[:, c] + bh[:, c]))
        else:
            out.append((np.hstack([af[:, c], bf[:, c]]), np.hstack([ah[:, c], bh[:, c]])))
    return out


def sets():
    r = np.random.default_rng(386)  # the rules' 249 sets, written down again
    out = [[1.0] * 16]
    for e in (2, 5, 20):
        for i in range(16):
            out.append([float(e) if j == i else 1.0 for j in range(16)])
    out += r.dirichlet([.3] * 16, 100).tolist() + r.dirichlet([1.] * 16, 100).tolist()
    return [np.array(w) * 16 / sum(w) for w in out]


def directions(x, y, shrink):
    """CCA as an eigenproblem on x's side."""
    n, p = x.shape
    sx, sy, c = x.T @ x / n + shrink * np.eye(p), y.T @ y / n + shrink * np.eye(p), x.T @ y / n
    val, a = eigh(c @ np.linalg.solve(sy, c.T), sx)
    a = a[:, ::-1]
    return a, np.linalg.solve(sy, c.T @ a)


def agree(af, bf, ah, bh, how):
    n, best = len(af), (-1, None, None)
    parts = np.array_split(np.random.default_rng([386, 3]).permutation(n), 5)
    for s in (.01, .1, .3, 1, 3):
        rs = []
        for part in parts:
            inn = np.setdiff1d(np.arange(n), part)
            (xf, xo), (yf, yo) = scale(af[inn], af[part]), scale(bf[inn], bf[part])
            a, b = directions(xf, yf, s)
            u, v = xo @ a, yo @ b
            rs.append([np.corrcoef(u[:, k], v[:, k])[0, 1] for k in range(u.shape[1])])
        r = np.clip(np.mean(rs, 0), 0, None)
        r[n - max(map(len, parts)) - 1:] = 0  # more directions than people can show: arbitrary, so left out
        if (r @ r) > best[0]:
            best = (r @ r, s, r)
    (xf, xh), (yf, yh) = scale(af, ah), scale(bf, bh)
    a, b = directions(xf, yf, best[1])
    (u, uh), (v, vh) = scale(xf @ a, xh @ a), scale(yf @ b, yh @ b)
    return [((u + v) / 2 * best[2], (uh + vh) / 2 * best[2])] if how == "average" else [(u * best[2], uh * best[2]), (v * best[2], vh * best[2])]


def read(way, how, af, bf, ah, bh, y):
    if way in ("W3", "W4"):
        cuts = [slice(0, 512)] if way == "W4" else [slice(32 * r, 32 * r + 32) for r in range(16)]
        parts = [p for c in cuts for p in agree(af[:, c], bf[:, c], ah[:, c], bh[:, c], how)]
        f, h = (np.hstack([p[i] for p in parts]) for i in (0, 1))
        k = np.sqrt((512 if how == "average" else 1024) / (f**2).sum(1).mean())
        return loo_ridge(f * k, h * k, y)[0]
    b = blocks(af, bf, ah, bh, how)
    if way == "W0":
        return loo_ridge(np.hstack([f for f, _ in b]), np.hstack([h for _, h in b]), y)[0]
    if way == "W1":
        return keep_best(((np.hstack([f * w**.5 for (f, _), w in zip(b, ws)]), np.hstack([h * w**.5 for (_, h), w in zip(b, ws)])) for ws in sets()), y)
    if way == "W2":
        n, oof, held = len(y), [], []
        parts = np.array_split(np.random.default_rng([386, 2]).permutation(n), 5)
        for f, h in b:
            o = np.zeros(y.shape)
            for part in parts:
                inn = np.setdiff1d(np.arange(n), part)
                xf, xo = scale(f[inn], f[part])
                o[part] = loo_ridge(4 * xf, 4 * xo, y[inn])[0]
            oof.append(o), held.append(loo_ridge(4 * f, 4 * h, y)[0])
        oof, held, out = np.array(oof), np.array(held), np.zeros((len(ah), y.shape[1]))
        for j in range(y.shape[1]):
            m = y[:, j].mean()
            w = lsq_linear((oof[:, :, j] - oof[:, :, j].mean(1)[:, None]).T, y[:, j] - m, bounds=(0, np.inf), method="bvls").x
            out[:, j] = m + (held[:, :, j] - m).T @ w
        return out

    def curved():
        """The RBF part turned into numbers by its eigenvectors (Nystroem with everybody), so that the same ridge reads it."""
        x, xh = np.hstack([f for f, _ in b]), np.hstack([h for _, h in b])
        n = len(x)
        up = np.triu_indices(n, 1)
        mid = [np.median(((f[:, None] - f[None]) ** 2).sum(-1)[up]) for f, _ in b]
        for g in (.0625, .125, .25, .5, 1.):
            k, kh = sum(rbf_kernel(f, f, g / m) for (f, _), m in zip(b, mid)), sum(rbf_kernel(h, f, g / m) for (f, h), m in zip(b, mid))
            val, vec = np.linalg.eigh(k)
            keep = val > 1e-9 * val[-1]
            f, h = vec[:, keep] * val[keep] ** .5, kh @ vec[:, keep] / val[keep] ** .5
            size = (n * x.shape[1] / ((f - f.mean(0)) ** 2).sum()) ** .5
            for part in (.1, .3, .6, .9):
                yield np.hstack([x * (1 - part) ** .5, f * size * part**.5]), np.hstack([xh * (1 - part) ** .5, h * size * part**.5])

    return keep_best(curved(), y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--jobs", type=int, default=8)
    for f in ("--choice", "--result", "--where", "--adni", "--anchors", "--freesurfer", "--manifest"):
        p.add_argument(f, required=True)
    a = p.parse_args()
    import both304 as B

    codes = []
    for f in FILES:
        with np.load(Path(a.adni) / f) as d:
            codes.append(np.concatenate([d["code_train"], d["code_val"], d["code_test"]], 1).astype(float))
            ids = d["ids_train"].astype(str), np.concatenate([d["ids_val"], d["ids_test"]]).astype(str)
    names, rows, y, _, seed = B.table("whole", ids, a)
    measures = json.loads((Path(__file__).resolve().parent / "measures371.json").read_text())["measures"]
    y = np.column_stack([y[:, list(names).index(m["name"])] for m in measures])
    new = np.flatnonzero(rows >= len(ids[0]))
    n, folds = len(y), None
    import code_to_code as T

    folds = T.fold_list(n)
    choice, first = json.loads(Path(a.choice).read_text())["choice"], json.loads(Path(a.result).read_text())
    want = {m: {"W0": "W0 side", "chosen": c} for m, c in choice.items()}
    runs = {"contrastive": [0, 1, 2], "autoencoder": [3]}
    todo = sorted({(c, i) for m in want for c in want[m].values() for i in runs[m]})
    job = lambda c, i, h: (*c.split(), *(codes[i][v][rows][np.setdiff1d(np.arange(n), h)] for v in (0, 1)), *(codes[i][v][rows][h] for v in (0, 1)), y[np.setdiff1d(np.arange(n), h)])  # noqa: E731
    got = Parallel(n_jobs=a.jobs)(delayed(read)(*job(c, i, h)) for c, i in todo for h in folds)
    times = np.vstack([np.ones(len(new)), [np.bincount(i, minlength=len(new)) for i in np.random.default_rng(seed).integers(0, len(new), (1000, len(new)))]])
    fam, value = [m["family"] for m in measures], {}
    for q, (c, i) in enumerate(todo):
        p = np.zeros(y.shape)
        for h, part in zip(folds, got[5 * q : 5 * q + 5]):
            p[h] = part
        t, e = y[new], (y[new] - p[new]) ** 2
        k = times.sum(1)[:, None]
        r2 = 1 - (times @ e) / (times @ t**2 - (times @ t) ** 2 / k)
        value[c, i] = sum(r2[:, [f == g for f in fam]].mean(1) for g in sorted(set(fam))) / 4
    out, far, words = {}, 0, {}
    for w in ("W0", "chosen"):
        c = np.array([value[want["contrastive"][w], i] for i in runs["contrastive"]])
        gap = c.mean(0) - value[want["autoencoder"][w], 3]
        copies = (c[:, 0] - value[want["autoencoder"][w], 3][0]).tolist()
        out[w] = {"gap": [gap[0], *np.percentile(gap[1:], [2.5, 97.5])], "copies": copies, "contrastive": c[:, 0].tolist(), "autoencoder": value[want["autoencoder"][w], 3][0]}
        words[w] = "EDGE" if gap[0] >= .01 and out[w]["gap"][1] > 0 and min(copies) > 0 else "NO EDGE THAT COUNTS" if out[w]["gap"][2] < .01 else "CANNOT TELL"
        there = first["gaps"]["both scans; 253, families alike"][w]
        far = max(far, *(abs(u - v) for u, v in zip(out[w]["gap"], there["gap"])), *(abs(u - v) for u, v in zip(copies, there["copies"])))
        for m, mine in (("contrastive", c[:, 0].tolist()), ("autoencoder", [out[w]["autoencoder"]])):
            far = max(far, *(abs(u - v) for u, v in zip(mine, first["codes"][f"{m}; {w}; both scans; 253, families alike"]["copies"])))
    # where, in plain Python
    d = json.loads(Path(a.where).read_text())
    count = {}
    for s in ("F16_42", "F16_1", "F16_2", "Ap_42"):
        good = bad = 0
        for g, r, w in zip(d["groups"]["plain"][f"{s} T1"], d["right"], d["wrong"]):
            if 1 <= len(g) <= 4:
                good += sum(r[i] for i in g) > 0
                bad += sum(w[i] for i in g) == len(g)
        count[s] = [good, bad]
    out["where"] = count
    mine = [sum(count[s][k] for s in ("F16_42", "F16_1", "F16_2")) / 3 - count["Ap_42"][k] for k in (0, 1)]
    there = first["where"]["plain; T1"]
    out["same where"] = abs(mine[0] - there["right"][0]) < 1e-9 and abs(mine[1] - there["wrong"][0]) < 1e-9
    out["same words"] = words == {k: first["words"][k] for k in words}
    out["largest difference"] = far
    Path(a.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    ok = far <= .002 and out["same words"] and out["same where"]
    print(f"RECOUNT {'AGREES' if ok else 'DISAGREES'}: largest difference {far:.1e}, same words {out['same words']}, same where {out['same where']}", flush=True)


if __name__ == "__main__":
    main()
