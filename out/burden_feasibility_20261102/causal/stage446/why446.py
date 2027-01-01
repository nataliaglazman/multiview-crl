"""Stage 446, follow-up of arm 1 (described only: the difference had been seen before). Simulated people, saved codes of stage 385.   python why446.py OUT.json

Readings of all 1,000 people (five folds, the reader never sees the person it reads). Graphs from random 177, 311 or 500 of them, the same people for every network, and from all 1,000.
Intervals hold the luck of the networks (Welch) and of the simulated people (from how the random groups differ)."""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import t as T

import sim446 as S

DRAWS, SIZES = 40, (177, 311, 500, 1000)
NAMES = ["whole brain", "ventricle", "lesion burden", "thickness", "temporal", "left-right", "sulcal widening"]
BURDEN, SULCAL = 2, 6
VERSIONS = ("T1", "FLAIR", "average of both", "both codes, one reader")
CUTS = (.01, .05)


def readings(name):
    with np.load(S.CODES / f"{name}.npz") as d:
        z, adj, x1, x2 = d["z_content"].astype(float), d["causal_adj"] != 0, d["emb_view1"].astype(float), d["emb_view2"].astype(float)
    fold, out = np.random.default_rng([446, 20]).permutation(len(z)) % 5, np.zeros((3, *z.shape))
    for f in range(5):
        a, b = fold != f, fold == f
        for i, x in enumerate((x1, x2, np.column_stack([x1, x2]))):
            out[i][b], = S.reader(x[a], z[a], [x[b]], np.arange(a.sum()) % 5)
    return name, out, z, np.array([(adj | adj.T)[i, j] for i, j in S.PAIRS])


def sd(v):
    return (v - v.mean(0)) / v.std(0)


def forms(r, z, target, seed):
    """The readings as they are, and changed. target: how well (r) the autoencoder with shifts reads the two factors, by scan."""
    out = {"as read": r}
    for title, cols in (("true burden put in", [BURDEN]), ("true sulcal widening put in", [SULCAL]), ("both put in", [BURDEN, SULCAL])):
        v = r.copy()
        v[:, :, cols] = z[:, cols]
        out[title] = v
    rng = np.random.default_rng([446, 21, seed])
    for title, shared in (("noise of one scan added to both", False), ("the same noise added in both scans", True)):
        v, e = r.copy(), rng.standard_normal((3, len(z), 7))
        for i in range(2):
            for c in (BURDEN, SULCAL):
                x = sd(r[i][:, c])
                q = np.corrcoef(x, z[:, c])[0, 1]
                v[i][:, c] = x + np.sqrt(max((q / target[i, c]) ** 2 - 1, 0)) * sd(e[0 if shared else i][:, c])
        v[2] = r[2]
        out[title] = v
    return out


def one(name, r, z, target, draws):
    kind = "contrastive" if name.startswith("con") else "autoencoder"
    res = {}
    for title, v in forms(r, z, target, sum(map(ord, name))).items():
        if kind == "autoencoder" and "noise" in title:
            continue
        x = [v[0], v[1], (sd(v[0]) + sd(v[1])) / 2, v[2]]
        got = np.zeros((len(SIZES), len(VERSIONS), len(S.ALPHAS) if title == "as read" else 2, DRAWS, 21), bool)
        for i, n in enumerate(SIZES):
            for k in range(DRAWS if n < 1000 else 1):
                for j, y in enumerate(x):
                    if title != "as read" and j == 3 and "noise" in title:
                        continue
                    p = S.plain(y[draws[i][k]])
                    for a, alpha in enumerate(S.ALPHAS if title == "as read" else CUTS):
                        got[i, j, a, k] = S.pc(p, alpha)
        got[SIZES.index(1000), :, :, 1:] = got[SIZES.index(1000), :, :, :1]
        res[title] = got
    return name, res


def main():
    names = [n for k in S.KINDS.values() for n in k]
    S.ALPHAS = np.r_[np.logspace(-30, -3, 28), np.linspace(.002, .5, 40), .01, .05]
    R = {n: v for n, *v in Parallel(n_jobs=10)(delayed(readings)(n) for n in names)}
    z, true = R[names[0]][1:]
    assert all(np.array_equal(v[1], z) for v in R.values())
    draws = [[np.sort(np.random.default_rng([446, 22, n, k]).permutation(1000)[:n]) for k in range(DRAWS)] for n in SIZES]
    r_of = {n: np.array([[np.corrcoef(R[n][0][i][:, c], z[:, c])[0, 1] for c in range(7)] for i in range(3)]) for n in names}
    target = np.mean([r_of[n] for n in S.KINDS["autoencoder with shifts"]], 0)
    alphas = S.ALPHAS
    got = dict(Parallel(n_jobs=10)(delayed(run)(alphas, n, R[n][0], z, target, draws) for n in names))
    truth = np.zeros((len(SIZES), 2, DRAWS, 21), bool)
    for i, n in enumerate(SIZES):
        for k in range(DRAWS if n < 1000 else 1):
            p = S.plain(z[draws[i][k]])
            for a, alpha in enumerate(CUTS):
                truth[i, a, k] = S.pc(p, alpha)
    truth[-1, :, 1:] = truth[-1, :, :1]
    out = {"what": __doc__.split("\n")[0], "r of the readings with the truth (T1, FLAIR, both codes)": {k: np.mean([r_of[n] for n in ns], 0).round(3).tolist() for k, ns in S.KINDS.items()}, "factors": NAMES,
           "true factors": {f"{n} people, cutoff {c}": {"true links found": round(float(truth[i, a][:, true].sum(-1).mean()), 2), "false links": round(float(truth[i, a][:, ~true].sum(-1).mean()), 2)} for i, n in enumerate(SIZES) for a, c in enumerate(CUTS)}}

    def gap(x, y, n):  # x, y: networks x draws
        g = x.mean(0) - y.mean(0)
        f = {177: .177 / .823, 311: .311 / .689, 500: 1.0}
        people = g.std(ddof=1) * np.sqrt(f[n]) if n in f else None
        a, b = x.mean(1).var(ddof=1) / len(x), y.mean(1).var(ddof=1) / len(y)
        df = (a + b) ** 2 / (a**2 / (len(x) - 1) + b**2 / (len(y) - 1)) if a + b > 0 else 30
        return float(g.mean()), a + b, people, df

    def interval(x, y, n, borrowed=None):
        m, nets, people, df = gap(x, y, n)
        people = borrowed if people is None else people
        h = T.ppf(.975, df) * np.sqrt(nets) if people is None else T.ppf(.975, df) * np.sqrt(nets + people**2)
        return [round(m, 2), round(m - h, 2), round(m + h, 2)], people

    ways = {"one scan": [0, 1], "average of both": [2], "both codes, one reader": [3]}
    cut_at = {c: len(S.ALPHAS) - 2 + a for a, c in enumerate(CUTS)}
    count = lambda n, title, i, js, a, m: got[n][title][i][js][:, a][..., m].sum(-1).mean(0)  # noqa: E731, by draw
    out["A"], out["A, same number of true links"] = {}, {}
    for w, js in ways.items():
        for c in CUTS:
            keep = {}
            for i, n in enumerate(SIZES):
                v = {k: {q: np.array([count(x, "as read", i, js, cut_at[c], m) for x in ns]) for q, m in (("true links found", true), ("false links", ~true))} for k, ns in S.KINDS.items()}
                row = {k: {q: round(float(x.mean()), 2) for q, x in u.items()} for k, u in v.items()}
                for other in ("autoencoder with shifts", "older autoencoder"):
                    for q in ("true links found", "false links"):
                        row[f"contrastive minus {other}, {q}"], keep[other, q] = interval(v["contrastive"][q], v[other][q], n, keep.get((other, q), 0) * (1 / 2) ** .5 if n == 1000 else None)
                out["A"][f"{w}, {n} people, cutoff {c}"] = row
        for i, n in enumerate(SIZES):
            curve = {k: np.array([[count(x, "as read", i, js, a, m) for a in range(len(S.ALPHAS))] for x in ns for m in (true, ~true)]).reshape(len(ns), 2, len(S.ALPHAS), DRAWS) for k, ns in S.KINDS.items()}
            for want_of in ("autoencoder with shifts", "older autoencoder"):
                want = curve[want_of][:, 0, -1].mean()
                fs = {}
                for k in ("contrastive", want_of):
                    per = []
                    for x in curve[k]:
                        hits = np.maximum.accumulate(x[0, :-2].mean(1))
                        if hits[-1] < want:
                            continue
                        a = int(np.argmax(hits >= want))
                        q = 0 if a == 0 or hits[a] == hits[a - 1] else (want - hits[a - 1]) / (hits[a] - hits[a - 1])
                        per.append(x[1, max(a - 1, 0)] + q * (x[1, a] - x[1, max(a - 1, 0)]))
                    fs[k] = np.array(per)
                if min(map(len, fs.values())) > 1:
                    out["A, same number of true links"][f"{w}, {n} people, {want_of}'s mean of {want:.2f}"] = {**{k: round(float(x.mean()), 2) for k, x in fs.items()}, "networks": {k: len(x) for k, x in fs.items()}, "contrastive minus autoencoder, false links": interval(fs["contrastive"], fs[want_of], n)[0]}
    five = SIZES.index(500)
    out["which pairs, 500 people, one scan, cutoff .05"] = {f"{NAMES[a]} - {NAMES[b]}": {"true link": bool(true[q]), **{k: round(float(np.mean([got[n]["as read"][five][:2, cut_at[.05], :, q].mean() for n in ns])), 3) for k, ns in S.KINDS.items()}, "true factors": round(float(truth[five, 1, :, q].mean()), 3)} for q, (a, b) in enumerate(S.PAIRS)}
    out["B, 500 people, cutoff .05"] = {}
    titles = list(got[names[0]])
    for w, js in list(ways.items())[:2]:
        r = out["B, 500 people, cutoff .05"][w] = {}
        for title in titles:
            r[title] = {}
            at = lambda x, t: count(x, t, five, js, cut_at[.05] if t == "as read" else 1, ~true)  # noqa: E731
            hit = lambda x, t: count(x, t, five, js, cut_at[.05] if t == "as read" else 1, true)  # noqa: E731
            for k, ns in S.KINDS.items():
                if title in got[ns[0]]:
                    r[title][k] = {"true links found": round(float(np.mean([hit(x, title) for x in ns])), 2), "false links": round(float(np.mean([at(x, title) for x in ns])), 2)}
            for other in ("autoencoder with shifts", "older autoencoder"):
                o = title if title in got[S.KINDS[other][0]] else "as read"
                r[title][f"contrastive minus {other}{'' if o == title else ' as read'}, false links"] = interval(np.array([at(x, title) for x in S.KINDS["contrastive"]]), np.array([at(x, o) for x in S.KINDS[other]]), 500)[0]
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print("DONE")


def run(alphas, *args):
    import why446 as W
    W.S.ALPHAS = alphas
    return W.one(*args)


if __name__ == "__main__":
    main()
