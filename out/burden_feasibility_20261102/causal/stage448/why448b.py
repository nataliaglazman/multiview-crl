"""Stage 448, the follow-up to stage 446's style test again (described only; rules: RULES_why.md): what sits in the part of the parcels' links that only one scan shows? why448.py with its row mistake corrected. Saved patterns, group numbers only.

  python why448b.py O --adni A [--part codes|layers] [--jobs J]

b: FreeSurfer's lesion load (T1's dark spots, ST128SV) and its square taken out, in the unseen people who have it; beside it the same lesion loads handed to other people (EXCHANGES draws). c: the first 1, 2, 3 patterns that a scan's 16 parcels share and the other scan does not predict (found in training people) taken out, both scans' at once. Beside each as many random numbers; for c also as many random mixtures of the same leftovers. d: T1 and FLAIR apart; neighbours, left-right partners, all other pairs.
No simple look measure of the scans (brightness, grey-white contrast, noise) is saved, so a is left out.
"""
import argparse
import json
from pathlib import Path

import brain434 as B
import inner448 as I
import numpy as np
import parcels446 as P

EXCHANGES = 20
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


def lesions(d):
    """FreeSurfer's lesion load at the cohort's places. fs_rows are rows of the whole table, not places in the cohort."""
    names = [c["name"] for c in json.loads((Path(__file__).resolve().parents[1] / "stage371/measures371.json").read_text())["measures"]]
    y, at = np.full(len(d.rows), np.nan), {int(r): i for i, r in enumerate(d.fs_rows)}
    for i, r in enumerate(d.rows):
        if int(r) in at:
            y[i] = d.fs_y[at[int(r)], names.index("ST128SV")]
    return y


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
    y = lesions(d)
    have = np.isfinite(y[use])
    few, b = use[have], base[have]
    y = (y[few] - y[few].mean()) / y[few].std()
    todo |= {"people with FreeSurfer, as it is": (few, b), "people with FreeSurfer, without lesion load": (few, np.column_stack([b, y, y**2]))}
    for i in range(EXCHANGES):
        t = y[np.random.default_rng([448, 12, i]).permutation(len(few))]
        todo[f"lesion load of other people {i}"] = few, np.column_stack([b, t, t**2])
    out = []
    for who, c in todo.values():
        z = x[:, :, who]
        rows = [tell(z, c, kind)]
        for i in range(reps):
            w = np.sort(np.random.default_rng([446, 5, i] if len(who) == len(use) else [448, 11, i]).permutation(len(who))[: round(B.PART * len(who))])
            rows.append(tell(z[:, :, w], c[w], kind))
        out.append(rows)
    out, names = np.array(out), list(todo)
    swap = [i for i, n in enumerate(names) if n.startswith("lesion load of other people")]
    keep = [i for i in range(len(names)) if i not in swap]
    return [names[i] for i in keep] + ["people with FreeSurfer, without other people's lesion load"], np.concatenate([out[keep], out[swap].mean(0)[None]]), spread, [len(use), len(few)]


def main():
    q = argparse.ArgumentParser()
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=16)
    q.add_argument("--part", choices=["codes", "layers"], default="codes")
    a = q.parse_args()
    I.ready(a)
    P.K_SCAN = I.SCAN
    old = {f"{k}{s}": f"{w}_{s}" for k, w in (("C", "contrastive"), ("A", "autoencoder"), ("U", "untrained")) for s in I.KINDS[k][1]}
    nets = {} if a.part == "codes" else {n: I.P_NAME[n] for n in I.networks()}
    for n, f in old.items() if a.part == "codes" else ():
        nets[f"code {n}"] = f"code {f}"
        with np.load(a.adni / f"stage446/local/{f}.npz") as d:
            P.D.code[f"code {f}"] = {f"main|{I.SCAN}": d[f"main|{I.SCAN}"]}
    got = dict(zip(nets, P.go_with(run, [(f, I.REPEATS) for f in nets.values()], a.jobs)))
    first, kind = got[next(iter(nets))], classes()
    names = first[0]
    models = {m: [f"code {n}" for n in ns] for m, ns in I.MODELS.items() if ns[0][0] in "CAU"} if a.part == "codes" else dict(I.MODELS)
    con, aut, _ = ("16 region networks, contrastive", "16 region networks, autoencoder", "16 region networks, untrained")
    pairs = {"16 region networks, autoencoder - contrastive": (aut, con)} | ({"whole brain, autoencoder - contrastive": ("autoencoder", "contrastive"), "tuned, autoencoder - contrastive": ("tuned autoencoder, 2 mm", "tuned contrastive, 2 mm")} if a.part == "layers" else {})
    out = {"what": "described only; numbers: value, low, high (people)", "people, and with FreeSurfer": first[3], "pairs of parcels: neighbours, partners, others": [int((kind == k).sum()) for k in (1, 2, 0)], "models": {}, "autoencoder - contrastive": {}, "share of a parcel's leftover numbers that the first 1, 2, 3 patterns explain, training people": {}}
    mean = lambda ns: np.mean([got[n][1] for n in ns], 0)  # noqa: E731
    ends = lambda v: P.fine([v[0], v[0] - 3.92 * v[1:].std(ddof=1), v[0] + 3.92 * v[1:].std(ddof=1)])  # noqa: E731
    for m, ns in models.items():
        x = mean(ns)
        out["models"][m] = {t: {s: ends(x[i, :, j]) for j, s in enumerate(SHOW)} for i, t in enumerate(names)}
        z = np.mean([got[n][2] for n in ns], 0)
        out["share of a parcel's leftover numbers that the first 1, 2, 3 patterns explain, training people"][m] = {v: {"middle parcel": P.fine(np.median(z[i], 1)), "lowest parcel": P.fine(z[i].min(1)), "highest parcel": P.fine(z[i].max(1))} for i, v in enumerate(("T1", "FLAIR"))}
    of = {m: mean(ns) for m, ns in models.items()}
    for t, (x, y) in pairs.items():
        of[t] = of[x] - of[y]
        out["autoencoder - contrastive"][t] = {n: ends(of[t][i, :, 0]) for i, n in enumerate(names)}
    # a: how much further the one-scan part falls without lesion load than without other people's; c: without shared one-scan patterns than without random mixtures
    was, less, other = (names.index(f"people with FreeSurfer, {t}") for t in ("as it is", "without lesion load", "without other people's lesion load"))
    out["lesions"], out["shared patterns"] = {}, {}
    for m, x in of.items():
        fall = x[other, :, 0] - x[less, :, 0]
        out["lesions"][m] = {"one-scan part": ends(x[was, :, 0]), "without other people's lesion load": ends(x[other, :, 0]), "without lesion load": ends(x[less, :, 0]), "falls further by": ends(fall), "word": "goes with lesions" if ends(fall)[0] >= .02 and ends(fall)[1] > 0 else "can't tell"}
        out["shared patterns"][m] = {}
        for k in (1, 2, 3):
            i, j = names.index(f"without {k} shared one-scan patterns a scan"), names.index(f"without {k} random mixtures a scan")
            fall = ends(x[j, :, 0] - x[i, :, 0])
            out["shared patterns"][m][k] = {"without random mixtures": ends(x[j, :, 0]), "without shared patterns": ends(x[i, :, 0]), "falls further by": fall}
        if m in pairs:
            fall = out["shared patterns"][m][2]["falls further by"]
            big = ends(x[0, :, 0])
            out["shared patterns"][m]["word"] = "looks alike all over one scan" if big[1] > 0 and big[0] >= .05 and fall[1] > 0 and fall[0] >= big[0] / 2 else "can't tell"
    out["neighbours - other pairs, one-scan part"] = {m: ends(mean(ns)[0, :, 5] - mean(ns)[0, :, 7]) for m, ns in models.items()}
    B.write(a.o / f"why_{a.part}.json", out)
    print("WHY", a.part, len(out["models"]), json.dumps({m: v["word"] for m, v in out["lesions"].items()}), flush=True)


def run(j):
    return one(*j)


if __name__ == "__main__":
    import why448b as me

    me.main()
