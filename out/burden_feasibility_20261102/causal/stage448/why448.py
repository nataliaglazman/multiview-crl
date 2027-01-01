"""Stage 448, follow-up to stage 446's style test (described only, no verdict; rules: RULES.md, "Follow-up"): what sits in the part of the parcels' links that only one scan shows? Runs last in stage 448's job, on saved patterns; group numbers only.

  python why448.py O --adni A [--jobs J]

b: FreeSurfer's lesion load (T1's dark spots, ST128SV) and its square taken out, in the unseen people who have it. c: the first 1, 2, 3 patterns that a scan's 16 parcels share and the other scan does not predict (found in training people) taken out, both scans' at once. Beside each as many random numbers; for c also as many random mixtures of the same leftovers. d: T1 and FLAIR apart; neighbours, left-right partners, all other pairs.
No simple look measure of the scans (brightness, grey-white contrast, noise) is saved, so a is left out.
"""
import argparse
import json
from pathlib import Path

import brain434 as B
import inner448 as I
import numpy as np
import parcels446 as P

WHICH, SHOW = P.STYLE[0], ("one-scan part", "within one scan", "across the scans", "T1 alone: one-scan part", "FLAIR alone: one-scan part", "neighbours: one-scan part", "left-right partners: one-scan part", "other pairs: one-scan part")


def classes():
    """The 120 pairs of parcels: 0 others, 1 share a border of at least 100 faces, 2 mirror images of each other (each covers the other's mirror image most)."""
    with np.load(Path(__file__).resolve().parents[1] / "stage330/maps330.npz") as d:
        big = d["GEO16"].astype(int)
    touch, flip = np.zeros((P.G, P.G)), np.zeros((P.G, P.G))
    for ax in range(3):
        x, y = np.moveaxis(big, ax, 0)[:-1].ravel(), np.moveaxis(big, ax, 0)[1:].ravel()
        on = (x >= 0) & (y >= 0) & (x != y)
        np.add.at(touch, (x[on], y[on]), 1)
    x, y = big.ravel(), big[::-1].ravel()
    on = (x >= 0) & (y >= 0)
    np.add.at(flip, (x[on], y[on]), 1)
    best, out = flip.argmax(1), []
    for i, j in P.E.combos(P.G, 2):
        out.append(2 if best[i] == j and best[j] == i else 1 if touch[i, j] + touch[j, i] >= 100 else 0)
    return np.array(out)


def tell(x, base, kind):
    v, taken = P.E.clean(np.concatenate(list(np.concatenate(list(x), 0)), 1), base)
    s = P.four(P.strength(v.T @ v, len(v) - taken)[0])
    w, c = P.two(s)
    part = lambda at: 1 - c[at].mean() / w[at].mean() if at.any() else np.nan  # noqa: E731
    every = np.ones(120, bool)
    return np.array([part(every), w.mean(), c.mean(), 1 - c.mean() / s[0].mean(), 1 - c.mean() / s[1].mean(), *(part(kind == k) for k in (1, 2, 0))])


def leftovers(x, train):
    """Each scan's 64 numbers less what the other scan's predict (least squares in training people, age and sex beside); the main patterns of what is left, and random mixtures of it. Scores for everybody."""
    d, z = P.D.d, [np.concatenate(list(v), 1) for v in x]
    use = np.arange(x.shape[2])
    more, scores, mixed, spread = np.column_stack([np.ones(len(use)), B.ages(d, use)]), [], [], []
    for v in (0, 1):
        q = np.column_stack([more, z[1 - v]])
        left = z[v] - q @ np.linalg.lstsq(q[train], z[v][train], rcond=None)[0]
        sd = left[train].std(0)
        left = left / sd
        load = np.linalg.svd(left[train], full_matrices=False)[2][:3]
        scores.append(left @ load.T)
        mixed.append(left @ np.random.default_rng([448, 9, v]).standard_normal((left.shape[1], 3)))
        t = scores[-1][train] / np.linalg.norm(scores[-1][train], axis=0)
        r = ((t.T @ left[train]) ** 2 / (left[train] ** 2).sum(0)).cumsum(0)  # share of each number that the first 1, 2, 3 patterns explain
        spread.append(r.reshape(3, P.G, -1).mean(2))
    return np.stack(scores), np.stack(mixed), np.array(spread)


def one(name, reps):
    """Every version of one network: (versions, 1 + repeats, numbers)."""
    d, kind = P.D.d, classes()
    x = P.D.code[name][f"main|{P.K_SCAN}"]
    use, base = P.style_people(WHICH)
    s, m, spread = leftovers(x, np.flatnonzero(~d.held))
    noise = np.random.default_rng([448, 10]).standard_normal((x.shape[2], 6))
    side = lambda a, k: np.column_stack([a[0][:, :k], a[1][:, :k]])[use]  # noqa: E731
    todo = {"as it is": (use, base)}
    for k in (1, 2, 3):
        todo[f"without {k} shared one-scan patterns a scan"] = use, np.column_stack([base, side(s, k)])
        todo[f"without {k} random mixtures a scan"] = use, np.column_stack([base, side(m, k)])
        todo[f"beside {2 * k} random numbers"] = use, np.column_stack([base, noise[use, : 2 * k]])
    y = np.full(x.shape[2], np.nan)
    names = [c["name"] for c in json.loads((Path(__file__).resolve().parents[1] / "stage371/measures371.json").read_text())["measures"]]
    y[d.fs_rows] = d.fs_y[:, names.index("ST128SV")]
    have = np.isfinite(y[use])
    y = (y - np.nanmean(y[use])) / np.nanstd(y[use])
    few, b = use[have], base[have]
    todo |= {"people with FreeSurfer, as it is": (few, b), "people with FreeSurfer, without lesion load": (few, np.column_stack([b, y[few], y[few] ** 2])), "people with FreeSurfer, beside 2 random numbers": (few, np.column_stack([b, noise[few, :2]]))}
    out = []
    for who, c in todo.values():
        z = x[:, :, who]
        rows = [tell(z, c, kind)]
        for i in range(reps):
            w = np.sort(np.random.default_rng([446, 5, i] if len(who) == len(use) else [448, 11, i]).permutation(len(who))[: round(B.PART * len(who))])
            rows.append(tell(z[:, :, w], c[w], kind))
        out.append(rows)
    return list(todo), np.array(out), spread, [len(use), len(few)]


def main():
    q = argparse.ArgumentParser()
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    I.ready(a)
    P.K_SCAN = I.SCAN
    old = {f"{k}{s}": f"{w}_{s}" for k, w in (("C", "contrastive"), ("A", "autoencoder"), ("U", "untrained")) for s in I.KINDS[k][1]}
    nets = {n: I.P_NAME[n] for n in I.networks()}
    for n, f in old.items():
        nets[f"code {n}"] = f"code {f}"
        with np.load(a.adni / f"stage446/local/{f}.npz") as d:
            P.D.code[f"code {f}"] = {f"main|{I.SCAN}": d[f"main|{I.SCAN}"]}
    got = dict(zip(nets, P.go_with(run, [(f, I.REPEATS) for f in nets.values()], a.jobs)))
    names, kind = got["c42"][0], classes()
    models = {**{f"{m}, final codes": [f"code {n}" for n in ns] for m, ns in I.MODELS.items() if ns[0][0] in "CAU"}, **{f"{m}, 8 mm layer": ns for m, ns in I.MODELS.items()}}
    out = {"what": "described only; numbers: value, low, high (people)", "people, and with FreeSurfer": got["c42"][3], "pairs of parcels: neighbours, partners, others": [int((kind == k).sum()) for k in (1, 2, 0)], "models": {}, "contrastive - autoencoder": {}, "share of a parcel's leftover numbers that the first 1, 2, 3 patterns explain, training people": {}}
    mean = lambda ns: np.mean([got[n][1] for n in ns], 0)  # noqa: E731
    ends = lambda v: P.fine([v[0], v[0] - 3.92 * v[1:].std(ddof=1), v[0] + 3.92 * v[1:].std(ddof=1)])  # noqa: E731
    for m, ns in models.items():
        x = mean(ns)
        out["models"][m] = {t: {s: ends(x[i, :, j]) for j, s in enumerate(SHOW)} for i, t in enumerate(names)}
        z = np.mean([got[n][2] for n in ns], 0)
        out["share of a parcel's leftover numbers that the first 1, 2, 3 patterns explain, training people"][m] = {v: {"middle parcel": P.fine(np.median(z[i], 1)), "lowest parcel": P.fine(z[i].min(1)), "highest parcel": P.fine(z[i].max(1))} for i, v in enumerate(("T1", "FLAIR"))}
    for t, (x, y) in {"region networks, final codes": (models["16 region networks, contrastive, final codes"], models["16 region networks, autoencoder, final codes"]), "whole brain, 8 mm layer": (I.MODELS["contrastive"], I.MODELS["autoencoder"])}.items():
        g = mean(x) - mean(y)
        out["contrastive - autoencoder"][t] = {n: ends(g[i, :, 0]) for i, n in enumerate(names)}
    B.write(a.o / "why.json", out)
    print("WHY", len(out["models"]), flush=True)


def run(j):
    return one(*j)


if __name__ == "__main__":
    import why448 as me

    me.main()
