"""Stage 448 (rules: RULES.md): causal graphs from the 8 mm layer, the one before the last, against the codes; contrastive against autoencoder. Saved numbers only, processor only, nothing is trained.

  python inner448.py kernels|cuts|repeat|whole|words|brain|reading|choose|known|places|style|real|result O --adni A [--jobs J]

O/local keeps files with one row a person and stays on the cluster. The json files hold group numbers only. PC, the group rule and the test within and across scans are stage 446's program, imported unchanged.
"""
import argparse
import json
import os
import time
from collections import Counter
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import brain434 as B
import numpy as np
import parcels446 as P

TRIAL = int(os.environ.get("S434_ANY", 0))
N_TRAIN = TRIAL or B.N_TRAIN
ROUNDS, SOME, INNER, CHOOSE, KNOWN, PLACES, REPEATS, SHUFFLES, BOOT = (int(v) for v in os.environ.get("S448_SIZES", "400,100,10,6,8,4,100,100,2000").split(","))
SIX, THREE, FAR, G = (42, 1, 2, 3, 4, 5), (42, 1, 2), 20.0, 16
LAYERS = {"code": "code", "last": "last layer", "p8": "8 mm layer"}
KINDS = {  # letter: (what, seeds, layers)
    "c": ("contrastive", SIX, ("code", "last", "p8")), "a": ("autoencoder", SIX, ("code", "last", "p8")), "u": ("untrained", SIX, ("code", "last", "p8")),
    "n": ("tuned contrastive, 2 mm", THREE, ("code", "p8")), "t": ("tuned autoencoder, 2 mm", THREE, ("code", "p8")), "v": ("untrained, 2 mm", THREE, ("code", "p8")),
    "C": ("16 region networks, contrastive", THREE, ("code", "p8")), "A": ("16 region networks, autoencoder", (42,), ("code", "p8")), "U": ("16 region networks, untrained", THREE, ("code", "p8"))}
STRENGTHS, TRUE, KS = (.05, .10, .15, .20, .30), (0, .04, .08, .16), (30, 60, 120)
LAMBDAS = np.logspace(-4, 5, 28)  # times the mean of the kernel's own values
LINE, FOLDS = .05, 5
CUTS, SCAN = (3, 5, 10), 4
VIEWS = ("both", "T1", "FLAIR")
MODELS = {KINDS[k][0]: [f"{k}{s}" for s in KINDS[k][1]] for k in KINDS}
PAIRS = {"8 mm layer: contrastive - autoencoder": ("p8_c", "p8_a"), "code: contrastive - autoencoder": ("code_c", "code_a"), "last layer: contrastive - autoencoder": ("last_c", "last_a"),
         "contrastive: 8 mm layer - code": ("p8_c", "code_c"), "autoencoder: 8 mm layer - code": ("p8_a", "code_a"), "contrastive: 8 mm layer - untrained": ("p8_c", "p8_u"), "autoencoder: 8 mm layer - untrained": ("p8_a", "p8_u"),
         "contrastive: code - untrained": ("code_c", "code_u"), "autoencoder: code - untrained": ("code_a", "code_u"),
         "tuned, 8 mm layer: contrastive - autoencoder": ("p8_n", "p8_t"), "tuned, code: contrastive - autoencoder": ("code_n", "code_t"),
         "regions, 8 mm layer: contrastive - autoencoder": ("p8_C", "p8_A"), "regions, code: contrastive - autoencoder": ("code_C", "code_A")}


def networks(kinds=KINDS):
    return [f"{k}{s}" for k in kinds for s in KINDS[k][1]]


def layers_of(net):
    return KINDS[net[0]][2]


def codes():
    return [f"{f}_{n}" for n in networks() for f in layers_of(n)]


def rows_of(f, key="code"):
    """A saved code's file: (2, people, numbers)."""
    with np.load(f) as d:
        return np.concatenate([d[f"{key}_{t}"] for t in ("train", "val", "test")], axis=1), np.concatenate([d[f"ids_{t}"] for t in ("train", "val", "test")]).astype(str)


def numbers(A, net, layer, who):
    """(2 scans, 1552 people, numbers); for the 8 mm layer also each number's place: (box, or -1; parcel, or -1)."""
    k, s = net[0], int(net[1:])
    place = None
    if k in "CAU":
        i = THREE.index(s)
        if layer == "code":
            x, ids = rows_of(A / {"C": f"stage330/joined/F16_s{s}.npz", "A": "stage352/joined/Ap_s42.npz", "U": f"stage330/joined/U16_s{s}.npz"}[k])
            if not np.array_equal(ids, who):
                raise SystemExit(f"{net}: other people or another order")
        else:
            if not np.array_equal(np.load(A / "stage400/ids.npy").astype(str), who):
                raise SystemExit(f"{net}: other people or another order")
            parts = [np.load(A / f"stage400/avg/{'a' if k == 'A' else k.lower() + str(i)}_g{g:02d}.npz")["p8"] for g in range(G)]
            place = np.repeat(np.arange(G), [p.shape[2] * p.shape[3] for p in parts])
            x = np.concatenate([p.reshape(2, len(who), -1) for p in parts], axis=2)
    else:
        folder, name = ("stage406", net) if k in "cau" else ("stage437", f"{'u' if k == 'v' else k}{s}")
        if not np.array_equal(np.load(A / f"{folder}/ids.npy").astype(str), who):
            raise SystemExit(f"{net}: other people or another order")
        with np.load(A / f"{folder}/{name}.npz") as d:
            x = d[layer]
        if layer == "p8":
            place = np.repeat(box_parcels(A)[0], x.shape[2] // len(box_parcels(A)[0]))
    if x.shape[:2] != (2, len(who)) or not np.isfinite(x).all():
        raise SystemExit(f"{net} {layer}: another size, or not finite")
    return x, place


_boxes = []


def box_parcels(A):
    """The parcel that covers most of each of the 256 boxes, and the share of the box inside it."""
    if not _boxes:
        with np.load(A / "stage212/parcels212.npz") as d, np.load(Path(__file__).resolve().parents[1] / "stage330/maps330.npz") as e:
            small, big = d["GEO256"], e["GEO16"]
        if small.shape != big.shape:
            raise SystemExit("the two maps have other sizes")
        on, size = (small >= 0) & (big >= 0), np.zeros((small.max() + 1, G))
        np.add.at(size, (small[on], big[on]), 1)
        _boxes.extend([size.argmax(1), size.max(1) / size.sum(1)])
    return _boxes


def held(x, train):
    """Each number scaled on the training people, kept within 20 (stage 406's way with long sets); numbers that never change are left out."""
    m, sd = x[train].mean(0), x[train].std(0)
    on = sd > 1e-6 * sd.max()
    return np.clip((x[:, on] - m[on]) / sd[on], -FAR, FAR), on


# --- tables of products between people, and cuts ----------------------------------------------------------------------------


def kernel_one(A, O, net):
    who, train = np.load(A / "stage384/ids.npy").astype(str), np.arange(N_TRAIN)
    for layer in layers_of(net):
        x, _ = numbers(A, net, layer, who)
        z = [held(v.astype(np.float64), train)[0] for v in x]
        B.put(O / f"local/k_{layer}_{net}.npz", k=np.array([v @ v.T for v in z]), wide=np.array([v.shape[1] for v in z]))


def kernels(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=min(a.jobs, 16))(delayed(kernel_one)(a.adni, a.o, n) for n in networks())
    d = B.cohort(a.adni / "stage434")
    x = np.zeros((len(np.load(a.adni / "stage384/ids.npy")), d.fs_y.shape[1]))
    x[d.fs_rows] = d.fs_y
    fit = d.fs_rows[d.fs_rows < N_TRAIN]
    z = (x - x[fit].mean(0)) / x[fit].std(0)
    z[~np.isin(np.arange(len(z)), d.fs_rows)] = 0
    B.put(a.o / "local/k_FreeSurfer.npz", k=np.array([z @ z.T, 0 * z @ z.T]), wide=np.array([z.shape[1], 0]))
    boxes, inside = box_parcels(a.adni)
    B.write(a.o / "boxes.json", {"boxes a parcel": np.bincount(boxes, minlength=G).tolist(), "share of a box inside its parcel, mean and smallest": [round(float(inside.mean()), 3), round(float(inside.min()), 3)], "boxes with less than half inside": int((inside < .5).sum())})
    print("KERNELS", len(codes()) + 1, flush=True)


def table(O, name, view):
    if name == "FreeSurfer":
        return B.take(O / "local/k_FreeSurfer.npz")["k"][0]
    k = B.take(O / f"local/k_{name}.npz")["k"]
    return k.sum(0) if view == "both" else k[VIEWS.index(view) - 1]


def patterns(k, fit, most):
    """The main patterns of all people (stage 434's `shorten`, from the table of products)."""
    w, v = np.linalg.eigh(k[np.ix_(fit, fit)])
    w, v = w[::-1][:most], v[:, ::-1][:, :most]
    return k[:, fit] @ v / np.sqrt(np.maximum(w, 1e-12 * w[0]))


def cut_one(A, O, net):
    """A network's 8 mm layer cut to a few patterns a parcel, no label used: main patterns of each scan (training people), turned so that T1's and FLAIR's come in pairs (stage 446's 'main')."""
    who, train, d = np.load(A / "stage384/ids.npy").astype(str), np.arange(N_TRAIN), B.cohort(A / "stage434")
    x, place = numbers(A, net, "p8", who)
    first, both = np.zeros((2, G, len(who), max(CUTS))), np.zeros((G, len(who), max(CUTS)))
    for g in range(G):
        z = [held(v[:, place == g].astype(np.float64), train)[0] for v in x]
        for v in range(2):
            first[v, g] = P.main_patterns(z[v], train, max(CUTS))
        both[g] = P.main_patterns(np.column_stack(z), train, max(CUTS))
    out, agree = {}, {}
    for k in (*CUTS, SCAN):
        two = np.zeros((2, G, len(who), k))
        for g in range(G):
            two[:, g] = P.paired(first[0, g][:, :k], first[1, g][:, :k], train, k)
        out[f"main|{k}"], out[f"joined|{k}"] = two[:, :, d.rows], both[:, d.rows, :k]
        new = d.rows[d.held]
        agree[k] = np.array([P.agreement(two[0, g][new], two[1, g][new]) for g in range(G)])
        if k in CUTS:
            (O / f"read/cut{k}").mkdir(parents=True, exist_ok=True)
            B.put(O / f"read/cut{k}/{net}.npz", code=two.transpose(0, 2, 1, 3).reshape(2, len(who), -1))
    B.put(O / f"local/{P_NAME[net]}.npz", **out)
    return net, {k: [round(float(v.mean()), 3), round(float((v >= P.AGREE).mean()), 3)] for k, v in agree.items()}


P_NAME = {n: f"{KINDS[n[0]][0]}_{n[1:]}" for n in networks()}


def cuts(a):
    from joblib import Parallel, delayed

    got = Parallel(n_jobs=min(a.jobs, 16))(delayed(cut_one)(a.adni, a.o, n) for n in networks())
    B.write(a.o / "patterns.json", {"kept patterns a parcel": {f"main|{k}": [k] * G for k in (*CUTS, SCAN)}, "agreement of T1 and FLAIR in unseen people: mean, share of patterns at .4 or more": {P_NAME[n]: v for n, v in got}})
    print("CUTS", len(got), flush=True)


# --- the whole layer as one brain node, known answers -----------------------------------------------------------------------


def base_of(d, use, ages=True):
    z = d.z[use]
    age = (z[:, 0] - 73) / 8
    return np.column_stack([np.ones(len(use)), (~d.held[use]).astype(float), *([age, age**2, z[:, 1]] if ages else [])])


class Left:
    """What is left of made-up markers once they are predicted from all numbers of a layer, for people who were not in the fit (ridge; age, age's square, sex and 'trained on' are fitted beside it, without a penalty).
    k: products between the people `every` (fitting people first, then the pool in the order of `pool`)."""

    def __init__(s, k, base, n_first, folds):
        s.parts, n = [], len(base)
        for f in range(FOLDS):
            out = n_first + np.flatnonzero(folds == f)
            fit = np.setdiff1d(np.arange(n), out)
            b = base[fit]
            on = np.ptp(b, axis=0) > 0
            on[0] = True
            q, _ = np.linalg.qr(b[:, on])
            w = base[out][:, on] @ np.linalg.pinv(b[:, on])
            if k is None:
                s.parts.append((out - n_first, out, fit, w, None))
                continue
            c = k[np.ix_(fit, fit)]
            across = k[np.ix_(out, fit)] - w @ c
            c = c - q @ (q.T @ c)
            c = c - (c @ q) @ q.T
            v, u = np.linalg.eigh((c + c.T) / 2)
            v, u = np.maximum(v[q.shape[1]:], 0), u[:, q.shape[1]:]  # the smallest are the base's own
            u = u - q @ (q.T @ u)
            lam = LAMBDAS * v.mean()
            stay = lam[:, None] / (v + lam[:, None])
            s.parts.append((out - n_first, out, fit, w, (u.T.astype(np.float32), across @ u, v, lam, stay**2 / stay.mean(1)[:, None] ** 2)))

    def ready(s, y):
        """The markers seen by each fold."""
        return [(y[out] - w @ y[fit], None if m is None else m[0] @ y[fit].astype(np.float32)) for _, out, fit, w, m in s.parts]

    def of(s, seen, total):
        """seen: for each fold (leftover beside the base, U'y). Returns the leftovers of all the pool, and the penalties taken."""
        left, taken = np.zeros((total, seen[0][0].shape[1])), []
        for (at, _, _, _, m), (y, z) in zip(s.parts, seen):
            if m is not None:
                best = (m[4].astype(np.float32) @ (z * z)).argmin(0)
                taken.append(best)
                y = y - (m[1] / 1.0) @ (z / (m[2][:, None] + m[3][best][None]))
            left[at] = y
        return left, np.array(taken)


def mix(one, two, s, t):
    """Fold by fold: s * one + t * two."""
    return [(s * a + t * b, None if x is None else np.float32(s) * x + np.float32(t) * y) for (a, x), (b, y) in zip(one, two)]


def setting(A):
    d = B.cohort(A / "stage434")
    first, pool = np.flatnonzero(d.fs & ~d.held), np.flatnonzero(d.fs & d.held)
    every = np.r_[first, pool]
    y = B.drivers(d, every, [*B.seven_at(), *range(d.fs_y.shape[1])])
    folds = np.random.default_rng([448, 1]).permutation(len(pool)) % FOLDS
    return d, first, pool, every, y, folds


def wrong_of(l1, l2, who):
    """p below .05? The sum of products over its own spread; all the pool, and the people drawn."""
    from scipy.stats import norm
    line, c = norm.isf(.025), l1 * l2
    return np.array([np.abs(v.sum(0)) > line * np.sqrt((v**2).sum(0)) for v in (c, c[who])]), c


def tested(y1, y2, q0, q, extra):
    """Partial correlation beside a block, in the same people (F test); q0 spans the base, q the block beside it."""
    y1, y2 = (y - q @ (q.T @ y) for y in (y1, y2)) if q is not None else (y1, y2)
    free = len(y1) - q0.shape[1] - extra
    c, s1, s2 = (y1 * y2).sum(0), (y1**2).sum(0), (y2**2).sum(0)
    return B.p_of(np.log1p(-c**2 / s1 / s2), 1, 1, free) < B.ALPHA, y1 * y2 * (len(y1) - q0.shape[1]) / free


def whole_one(A, O, name, view, rounds, how="all"):
    """how: 'all' (training people and the other folds are fitted on), 'unseen' (only the other folds), 'shuffled' (people of the layer exchanged)."""
    path = O / f"local/whole_{name}_{view}_{how}.npz"
    if path.exists():
        return
    d, first, pool, every, y, folds = setting(A)
    rows, n1, total = d.rows[every], len(first), len(pool)
    k = None if name == "nothing" else table(O, name, view)
    blocks = None
    if k is not None:
        if how == "shuffled":
            r = np.random.default_rng([448, 2])
            rows = np.r_[r.permutation(rows[:n1]), r.permutation(rows[n1:])]
        train = np.arange(N_TRAIN) if name != "FreeSurfer" else d.fs_rows[d.fs_rows < N_TRAIN]
        blocks = patterns(k, train, max(KS))[rows[n1:]]
        k = k[np.ix_(rows, rows)]
    if how == "unseen":
        y, every, n1 = y[n1:], pool, 0
        k = None if k is None else k[len(first):, len(first):]
    ridge, plain = Left(k, base_of(d, every), n1, folds), Left(k, base_of(d, every, False), n1, folds)
    out = {}
    for title, m in (("itself", ridge), ("itself, age and sex left in", plain)):  # the measure itself: 1 - R2
        got, _ = m.of(m.ready(y), total)
        none, _ = Left(None, base_of(d, every, title == "itself"), n1, folds).of(Left(None, base_of(d, every, title == "itself"), n1, folds).ready(y), total)
        out[title] = np.array([(got**2).sum(0), (none**2).sum(0)])
    ys, y7, y253 = ridge.ready(y), slice(0, 7), slice(7, None)
    sets = {"seven": (np.repeat(np.arange(7), INNER)), "all": 7 + np.arange(y.shape[1] - 7)}
    base = B.span(np.column_stack([B.ages(d, pool), np.ones(total)]))
    share = {(w, h): np.zeros((2, total, len(set(ix)))) for w, ix in sets.items() for h in range(len(STRENGTHS))}  # halves of the rounds x people x measures
    wrong = {w: np.zeros((rounds, len(STRENGTHS), 2)) for w in sets}
    before = {w: np.zeros((len(STRENGTHS), total)) for w in sets}
    each = {w: np.zeros((len(STRENGTHS), len(set(ix)))) for w, ix in sets.items()}
    true, wrong_k, true_k = np.zeros((rounds, len(TRUE), 2)), {w: np.zeros((rounds, len(KS) * 2, len(STRENGTHS))) for w in sets}, np.zeros((rounds, len(KS) * 2, len(TRUE)))
    share_k, start_k = {w: np.zeros((len(KS), len(STRENGTHS))) for w in sets}, {w: np.zeros(len(STRENGTHS)) for w in sets}
    ends = np.zeros(2)
    for o in range(rounds):
        r = np.random.default_rng([448, 3, o])
        who, noise = r.permutation(total)[: min(P_SIZE(A), round(.9 * total))], {}
        rand = r.standard_normal((total, max(KS)))
        for w, ix in sets.items():
            noise[w] = [r.standard_normal((len(first) + total, len(ix)))[-len(every):] for _ in range(2)]
        if blocks is not None:
            q0 = B.span(base[who])
            qs = [B.span(x[:, :K][who] - q0 @ (q0.T @ x[:, :K][who])) for x in (blocks, rand) for K in KS]
        for w, ix in sets.items():
            ns = [ridge.ready(e) for e in noise[w]]
            mine = [(a[:, ix], None if z is None else z[:, ix]) for a, z in ys]
            for h, s in enumerate(STRENGTHS):
                seen = [mix(mine, e, np.sqrt(s), np.sqrt(1 - s)) for e in ns]
                left, start = [ridge.of(e, total) for e in seen], np.zeros((2, total, len(ix)))
                for q, e in enumerate(seen):
                    for part, (v, _) in zip(ridge.parts, e):
                        start[q, part[0]] = v
                before[w][h] += (start[0] * start[1]).reshape(total, len(set(ix)), -1).mean(2).sum(1) / rounds
                hit, c = wrong_of(left[0][0], left[1][0], who)
                if left[0][1].size:
                    ends += [np.mean([np.mean(t == 0) for _, t in left]), np.mean([np.mean(t == len(LAMBDAS) - 1) for _, t in left])]
                wrong[w][o, h] = hit.mean(1)
                c = c.reshape(total, len(set(ix)), -1).mean(2)
                share[w, h][o % 2] += c / rounds * 2
                each[w][h] += hit[1].reshape(len(set(ix)), -1).mean(1) / rounds
                if blocks is not None:
                    pair = [np.sqrt(s) * y[-total:][:, ix] + np.sqrt(1 - s) * e[-total:] for e in noise[w]]
                    p0 = [v[who] - q0 @ (q0.T @ v[who]) for v in pair]
                    for i, q in enumerate(qs):
                        hit, c = tested(*p0, q0, q, q.shape[1])
                        wrong_k[w][o, i, h] = hit.mean()
                        if i < len(KS):
                            share_k[w][i, h] += c.sum()
                    start_k[w][h] += (p0[0] * p0[1]).sum()
        e1, e2 = noise["seven"]
        n1_, n2_ = (ridge.ready(e) for e in (e1, e2))
        for j, t in enumerate(TRUE):
            hit, _ = wrong_of(ridge.of(n1_, total)[0], ridge.of(mix(n1_, n2_, np.sqrt(t), np.sqrt(1 - t)), total)[0], who)
            true[o, j] = hit.mean(1)
            if blocks is not None:
                pair = e1[-total:], np.sqrt(t) * e1[-total:] + np.sqrt(1 - t) * e2[-total:]
                p0 = [v[who] - q0 @ (q0.T @ v[who]) for v in pair]
                for i, q in enumerate(qs):
                    true_k[o, i, j] = tested(*p0, q0, q, q.shape[1])[0].mean()
    B.put(path, rounds=rounds, drawn=len(who), pool=total, fitted=len(every) - total, itself=out["itself"], plain=out["itself, age and sex left in"], true=true, true_k=true_k, ends=ends / (rounds * len(STRENGTHS) * 2),
          **{f"share_{w}": np.array([share[w, h] for h in range(len(STRENGTHS))]) for w in sets}, **{f"wrong_{w}": wrong[w] for w in sets}, **{f"each_{w}": each[w] for w in sets},
          **{f"wrongk_{w}": wrong_k[w] for w in sets}, **{f"sharek_{w}": share_k[w] / np.maximum(start_k[w], 1e-12) for w in sets}, **{f"before_{w}": before[w] for w in sets})
    print(name, view, how, flush=True)


def P_SIZE(A):
    return len(B.set_of(B.cohort(A / "stage434"), "blood", "unseen", "two"))


def whole_jobs():
    six = [c for c in codes() if c.split("_")[1][0] in "cau"]
    out = [("nothing", "both", ROUNDS, "all"), ("FreeSurfer", "both", ROUNDS, "all"), ("nothing", "both", ROUNDS, "unseen")]
    out += [(c, "both", ROUNDS, "all") for c in codes()]
    out += [(f"p8_{k}{s}", "both", SOME, "unseen") for k in "ca" for s in SIX] + [(f"p8_{k}42", "both", SOME, "shuffled") for k in "cau"]
    return out + [(c, v, SOME, "all") for c in six for v in ("T1", "FLAIR")]


def whole(a):
    from joblib import Parallel, delayed
    import inner448 as me

    Parallel(n_jobs=a.jobs)(delayed(me.whole_one)(a.adni, a.o, *j) for j in whole_jobs())
    print("WHOLE", len(whole_jobs()), flush=True)


# --- the words ---------------------------------------------------------------------------------------------------------------


def shares_of(d, w):
    """(strengths, 1 + BOOT): the false association left, as a ratio of sums over measures; the people drawn again in the same way for every code."""
    c, c0 = d[f"share_{w}"].mean(1).sum(2), d[f"before_{w}"]  # strengths x people
    n = c.shape[1]
    r = np.random.default_rng([448, 4]).multinomial(n, np.ones(n) / n, BOOT)
    m = np.vstack([np.ones(n), r]).T
    return (c @ m) / (c0 @ m)


def drawn(x):
    """(copies, 1 + BOOT) -> the mean, with the copies drawn again too."""
    pick = np.random.default_rng([448, 5, len(x)]).integers(0, len(x), (x.shape[1] - 1, len(x)))
    return np.r_[x[:, 0].mean(), x[pick, np.arange(1, x.shape[1])[:, None]].mean(1)]


def ends(v):
    return {"gap": round(float(v[0]), 4), "low": round(float(np.quantile(v[1:], .025)), 4), "high": round(float(np.quantile(v[1:], .975)), 4)}


def word(main, links, true):
    """main, links: gaps (below 0 is better). true: how much more often true links of .16 are found."""
    if main["high"] < 0:
        good = links["gap"] <= -LINE and links["high"] < 0
        return ("BETTER, AND WORTH HAVING" if true >= -LINE else "BETTER, BUT IT FINDS FEWER TRUE LINKS") if good else "BETTER, BUT SMALL"
    if main["low"] > 0:
        return "WORSE, AND IT COUNTS" if links["gap"] >= LINE and links["low"] > 0 else "WORSE, BUT SMALL"
    return "CAN'T TELL"


def words(a):
    O, f3 = a.o, P.fine
    get = lambda c, v="both", how="all": B.take(O / f"local/whole_{c}_{v}_{how}.npz")  # noqa: E731
    none = {h: get("nothing", "both", h) for h in ("all", "unseen")}
    got = {(c, v, h): get(c, v, h) for c, v, _, h in whole_jobs() if c != "nothing"}
    n, pool = int(none["all"]["drawn"]), int(none["all"]["pool"])
    factor = np.sqrt(n / (pool - n))
    out = {"people drawn": n, "of": pool, "fitted beside them": int(none["all"]["fitted"]), "strengths": STRENGTHS, "true links": TRUE, "patterns": KS, "table": {}, "gaps": {}}
    groups = {}
    for (c, v, h) in got:
        groups.setdefault((c.rstrip("0123456789") if c != "FreeSurfer" else c, v, h), []).append(c)
    groups = {("nothing", "both", "all"): ["nothing"], **groups}
    for (g, v, h), cs in groups.items():
        ds = [got[c, v, h] if c != "nothing" else none["all"] for c in cs]
        r = {"copies": len(ds)}
        for w in ("seven", "all"):
            s = np.array([shares_of(d, w).mean(0) for d in ds])
            r[w] = {"false association left": ends(drawn(s)) | {"by strength": f3(np.mean([shares_of(d, w)[:, 0] for d in ds], 0)), "copies": f3(s[:, 0])},
                    "the measure itself left": f3(np.mean([d["itself"][0, slice(0, 7) if w == "seven" else slice(7, None)].sum() / d["itself"][1, slice(0, 7) if w == "seven" else slice(7, None)].sum() for d in ds])),
                    "wrong links": f3(np.mean([d[f"wrong_{w}"][:, :, 1].mean() for d in ds])), "wrong links by strength": f3(np.mean([d[f"wrong_{w}"][:, :, 1].mean(0) for d in ds], 0)), "wrong links, everybody in the pool": f3(np.mean([d[f"wrong_{w}"][:, :, 0].mean() for d in ds])),
                    "wrong links with 30, 60, 120 patterns": f3(np.mean([d[f"wrongk_{w}"].mean((0, 2)) for d in ds], 0)[: len(KS)]), "with as many random numbers": f3(np.mean([d[f"wrongk_{w}"].mean((0, 2)) for d in ds], 0)[len(KS):]),
                    "false association left with 30, 60, 120 patterns": f3(np.mean([d[f"sharek_{w}"].mean(1) for d in ds], 0)), "with patterns, by strength": f3(np.mean([d[f"wrongk_{w}"].mean(0) for d in ds], 0)[: len(KS)])}
        r["seven"]["wrong links by measure"] = f3(np.mean([d["each_seven"].mean(0) for d in ds], 0))
        r["true links found"], r["true links with 30, 60, 120 patterns"] = f3(np.mean([d["true"][:, :, 1].mean(0) for d in ds], 0)), f3(np.mean([d["true_k"].mean(0) for d in ds], 0)[: len(KS)])
        r["true links with random numbers"] = f3(np.mean([d["true_k"].mean(0) for d in ds], 0)[len(KS):])
        r["penalty at the smallest, largest"] = f3(np.mean([d["ends"] for d in ds], 0))
        w = families()
        r["253 measures, families alike, age and sex left in: share left"] = None if w is None else round(float(np.mean([(d["plain"][0, 7:] / d["plain"][1, 7:]) @ w for d in ds])), 4)
        out["table"][f"{g}|{v}|{h}"] = r
    for title, (x, y) in PAIRS.items():
        for v, h in (("both", "all"), ("both", "unseen"), ("T1", "all"), ("FLAIR", "all")):
            xs, ys = groups.get((x, v, h)), groups.get((y, v, h))
            if not xs or not ys:
                continue
            ys = ys if len(ys) == len(xs) else ys * len(xs)
            q = out["gaps"][f"{title}|{v}|{h}"] = {"pairs": len(xs)}
            t = np.mean([got[i, v, h]["true"][:, -1, 1].mean() - got[j, v, h]["true"][:, -1, 1].mean() for i, j in zip(xs, ys)])
            for w in ("seven", "all"):
                m = min(got[xs[0], v, h][f"wrong_{w}"].shape[0], got[ys[0], v, h][f"wrong_{w}"].shape[0])
                s = np.array([shares_of(got[i, v, h], w).mean(0) - shares_of(got[j, v, h], w).mean(0) for i, j in zip(xs, ys)])
                l = np.array([(got[i, v, h][f"wrong_{w}"][:m, :, 1] - got[j, v, h][f"wrong_{w}"][:m, :, 1]).mean(1) for i, j in zip(xs, ys)])  # noqa: E741
                se = np.hypot(factor * l.mean(0).std(ddof=1), l.mean(1).std(ddof=1) / np.sqrt(len(l)) if len(l) > 1 else 0)
                links = {"gap": round(float(l.mean()), 4), "low": round(float(l.mean() - 1.96 * se), 4), "high": round(float(l.mean() + 1.96 * se), 4)}
                main = ends(drawn(s))
                q[w] = {"false association left": main, "pairs, false association": f3(s[:, 0]), "wrong links": links, "true links of .16": f3(t), "word": word(main, links, t)}
                for i, K in enumerate(KS):
                    e = np.array([(got[p, v, h][f"wrongk_{w}"][:m, i] - got[z, v, h][f"wrongk_{w}"][:m, i]).mean(1) for p, z in zip(xs, ys)])
                    se = np.hypot(factor * e.mean(0).std(ddof=1), e.mean(1).std(ddof=1) / np.sqrt(len(e)) if len(e) > 1 else 0)
                    q[w][f"wrong links, {K} patterns"] = {"gap": round(float(e.mean()), 4), "low": round(float(e.mean() - 1.96 * se), 4), "high": round(float(e.mean() + 1.96 * se), 4)}
    B.write(O / "whole.json", out)
    print("WORDS", json.dumps({k: out["gaps"][k]["seven"]["word"] for k in list(out["gaps"])[:1]}), flush=True)


def families():
    try:
        import read400 as R
        return R.weights_of_groups()[R.MAIN][:253]
    except ImportError:
        return None


# --- the checks against earlier stages, and the readings -------------------------------------------------------------------------


def repeat(a):
    """Stage 434's check and one real graph again, from its saved codes, through this program's tables of products."""
    A, O = a.adni, a.o
    old, d = A / "stage434", B.cohort(A / "stage434")
    if not (O / "local/people.npz").exists():
        (O / "local/people.npz").symlink_to((old / "local/people.npz").resolve())
    K = json.loads((old / "pilot.json").read_text())["chosen"]
    pool, names, far, blocks = np.flatnonzero(d.held & d.fs), B.runs([*B.KINDS, "FreeSurfer"]), {}, {}
    for n in ("c42", "e42", "u42"):
        x = np.load(old / f"local/code_{n}.npy")
        z = held(x, np.arange(N_TRAIN))[0]
        blocks[n] = patterns(z @ z.T, np.arange(N_TRAIN), K)[d.rows]
    saved = B.take(old / "local/known_main_0.npz")
    g = B.rates({n: x[pool] for n, x in blocks.items()}, B.drivers(d, pool, B.seven_at()), B.ages(d, pool), int(saved["n"]), 1000, B.SHARES, B.S_CAUSE, saved["link"].shape[0], int(os.environ.get("S448_INNER434", B.INNER)))
    at = [names.index(n) for n in blocks]
    far["made-up markers: link, false link"] = [float(np.abs(g[w][:, : len(at)] - saved[w][:, at]).max()) for w in ("link", "false")]
    for n, x in blocks.items():
        use = B.set_of(d, "blood", "unseen", "two")
        nodes, base = B.table_of(d, "blood", use, "two")
        t = B.Tables(nodes, x[use], base)
        r = B.take(old / f"local/real_blood_unseen_main_{n}.npz")
        far[f"real graph {n}: shares and p, links that differ"] = [float(np.abs(B.summary(t)[0] - r["brain"]).max()), int((B.pc(t) != r["pc"]).sum())]
    ok = max(far["made-up markers: link, false link"]) < .002 and all(v[0] < 1e-6 and v[1] == 0 for k, v in far.items() if k.startswith("real"))
    B.write(O / "repeat.json", {"largest differences to stage 434": far, "ok": bool(ok)})
    print("REPEAT", (O / "repeat.json").read_text().replace("\n", ""), flush=True)


def reading_one(folder, block):
    import read406 as X

    X.BIASED = []
    X.part(folder, block)


def reading(a):
    """How much of the 253 measures the cut patterns still read: stage 406's reader; and stage 406's own readings of three 8 mm layers again."""
    from joblib import Parallel, delayed
    import inner448 as me
    import read400 as R

    O, A, jobs = a.o, a.adni, []
    for f in [O / "read/full", *(O / f"read/cut{k}" for k in CUTS)]:
        (f / "parts").mkdir(parents=True, exist_ok=True), (f / "local").mkdir(exist_ok=True)
        if not (f / "local/people.npz").exists():
            (f / "local/people.npz").symlink_to((A / "stage400/local/people.npz").resolve())
    for n in ("c42", "a42", "u42"):
        if not (O / f"read/full/{n}.npz").exists():
            (O / f"read/full/{n}.npz").symlink_to((A / f"stage406/{n}.npz").resolve())
        jobs.append((O / "read/full", f"p8_{n}"))
    jobs += [(O / f"read/cut{k}", f"code_{n}") for k in CUTS for n in networks()]
    Parallel(n_jobs=min(a.jobs, 14))(delayed(me.reading_one)(*j) for j in jobs)
    w = R.weights_of_groups()[R.MAIN]
    far = max(float(np.abs(np.load(O / f"read/full/parts/p8_{n}.npz")["unread"] - np.load(A / f"stage406/parts/p8_{n}.npz")["unread"]).max()) for n in ("c42", "a42", "u42"))
    out = {"stage 406's readings again, largest difference": far, "ok": far <= 1e-4, "R2, 253 measures, families alike, both scans": {}, "gaps": {}}
    val = {(k, n): (1 - np.load(O / f"read/cut{k}/parts/code_{n}.npz")["unread"]) @ w for k in CUTS for n in networks()}
    for k in CUTS:
        for name, ns in MODELS.items():
            out["R2, 253 measures, families alike, both scans"][f"{name}, {k} patterns a parcel"] = ends(drawn(np.array([val[k, n] for n in ns])))
        for title, (x, y) in {"contrastive - autoencoder": "ca", "contrastive - untrained": "cu", "autoencoder - untrained": "au", "tuned contrastive - tuned autoencoder": "nt"}.items():
            out["gaps"][f"{title}, {k} patterns a parcel"] = ends(drawn(np.array([val[k, f"{x}{s}"] - val[k, f"{y}{s}"] for s in KINDS[x][1]])))
    B.write(O / "reading.json", out)
    print("READING", far, flush=True)


# --- the whole layer as one node of the real graph --------------------------------------------------------------------------------


REAL_SETS = [("blood", "unseen", "main"), ("all", "unseen", "main"), ("blood", "unseen", "site and settings"), ("blood", "unseen", "double")]


def block_one(O, c, rows):
    B.put(O / f"local/block_{c}.npz", train=patterns(table(O, c, "both"), np.arange(N_TRAIN), 60)[rows])


def brain(a):
    from joblib import Parallel, delayed
    import inner448 as me

    a.K, d, nets = 30, B.cohort(a.o), [c for c in codes() if c.split("_")[1][0] in "cau"]
    Parallel(n_jobs=min(a.jobs, 16))(delayed(me.block_one)(a.o, c, d.rows) for c in nets)
    Parallel(n_jobs=a.jobs)(delayed(B.real_one)(a, g, w, v, c) for g, w, v in REAL_SETS for c in nets)
    out, factor = {}, np.sqrt(B.PART / (1 - B.PART))
    for g, w, v in REAL_SETS:
        marks = B.GRAPHS[g]
        some = ["APOE4", *marks, "cognition"]
        X = {c: B.take(a.o / f"local/real_{g}_{w}_{v}_{c}.npz") for c in nets}
        r = out[f"{g}|{w}|{v}"] = {"people": int(X[nets[0]]["n"]), "models": {}, "gaps": {}}
        at = [some.index(m) for m in marks]
        for f in LAYERS:
            for k in "cau":
                x = [X[f"{f}_{k}{s}"] for s in SIX]
                mid = np.median([y["brain"] for y in x], 0)
                r["models"][f"{KINDS[k][0]}, {LAYERS[f]}"] = {m: {"p": float(f"{mid[i, 0]:.3g}"), "largest p": float(f"{mid[i, 1]:.3g}"), "share": round(float(mid[i, 2]), 4), "share beside the others": round(float(mid[i, 3]), 4), "linked by PC in repeats": round(float(np.mean([y["pc_s"][:, -1, 2 + i].mean() for y in x])), 3)} for i, m in enumerate(some)}
                if "shuffled" in x[0]:
                    r["models"][f"{KINDS[k][0]}, {LAYERS[f]}"]["people shuffled, linked by PC"] = round(float(np.mean([y["shuffled"][:, 2].mean() for y in x])), 4)
        col = lambda f, k: np.array([np.r_[X[f"{f}_{k}{s}"]["brain"][at, 3].mean(), X[f"{f}_{k}{s}"]["brain_s"][:, at, 3].mean(1)] for s in SIX])  # noqa: E731, B023
        for title, (x, y) in PAIRS.items():
            if x.split("_")[1] in "cau" and y.split("_")[1] in "cau":
                q = B.gap_of(col(*x.split("_")), col(*y.split("_")), factor)
                r["gaps"][title] = {i: P.fine(q[i]) for i in ("gap", "low", "high")} | {"word": B.say(q, B.LINE_REAL)}
    B.write(a.o / "brain.json", out)
    print("BRAIN", len(out), flush=True)


# --- the 16 parcels ----------------------------------------------------------------------------------------------------------------

P_VIEWS = ("T1", "FLAIR", "average", "joined")


def ready(a):
    """Stage 446's program with this stage's numbers in it."""
    P.FILES, P.MODELS = {P_NAME[n]: "" for n in networks()}, {k: [P_NAME[n] for n in v] for k, v in MODELS.items()}
    P.TRAINED, P.K_SCAN, P.KS = [P_NAME[n] for n in networks() if n[0] not in "uvU"], SCAN, CUTS
    a.code = Path(__file__).resolve().parents[1]
    P.load(a)


def choose(a):
    """How many patterns a parcel, and beside how many other nodes at most: stage 446's rule on made-up markers (a right parcel minus a wrong one, markers of .16, unseen people), mean of the seed-42 pair and of T1, FLAIR and the average. Out: more than .06 false links. Within .01 of the best: fewer patterns, then fewer other nodes."""
    nets, got, rows = [P_NAME["c42"], P_NAME["a42"]], {}, {}
    jobs = [("known_one", f"{n}/{v}", "unseen", i, f"main|{k}", (.16,), 7) for k in CUTS for n in nets for v in P_VIEWS[:3] for i in range(CHOOSE)]
    for j, x in zip(jobs, P.go(jobs, a.jobs)):
        got.setdefault((j[4], j[1]), []).append(x)
    for k in CUTS:
        t = [P.tell(got[f"main|{k}", f"{n}/{v}"], (.16,)) for n in nets for v in P_VIEWS[:3]]
        for i, deep in enumerate(P.DEEPS):
            m = [x[i]["share held"]["0.16"]["measures"] for x in t]
            rows[k, deep] = float(np.mean([x["a right parcel"] - x["a wrong parcel too or alone"] for x in m])), float(np.mean([x[i]["no cause"]["false links per link"] for x in t]))
    fair = {q: v for q, v in rows.items() if v[1] <= .06}
    if not fair:
        raise SystemExit("too many false links in every setting")
    best = max(v[0] for v in fair.values())
    k, deep = min(q for q, v in fair.items() if v[0] >= best - .01)
    B.write(a.o / "choice.json", {"cut": f"main|{k}", "patterns a parcel": k, "deep": deep, "scores": {f"{q} patterns, beside at most {e}": [round(x, 4) for x in v] for (q, e), v in rows.items()}})
    print("CHOICE", k, deep, flush=True)


def known(a):
    di, got, out = P.DEEPS.index(P.D.pick["deep"]), {}, {}
    jobs = [("known_one", f"{P_NAME[n]}/{v}", "unseen", i, P.D.pick["cut"], P.HELD, 1) for n in networks() for v in P_VIEWS for i in range(KNOWN)]
    for j, x in zip(jobs, P.go(jobs, a.jobs)):
        got.setdefault(j[1], []).append(x)
    for model, ns in P.MODELS.items():
        for v in P_VIEWS:
            x = [y for n in ns for y in got[f"{n}/{v}"]]
            out[f"{model}|{v}"] = {"people": P.D.size["unseen"], "copies": len(ns), **P.tell(x, P.HELD)[di], "a right parcel by copy, .16": P.fine([P.tell(got[f"{n}/{v}"], P.HELD)[di]["share held"]["0.16"]["measures"]["a right parcel"] for n in ns])}
    B.write(a.o / "known.json", out)
    print("KNOWN", len(out), flush=True)


GROUPED = ("contrastive", "autoencoder", "tuned contrastive, 2 mm", "tuned autoencoder, 2 mm", "16 region networks, contrastive", "16 region networks, autoencoder")


def places(a):
    """Stage 446's `places` on this stage's models: all copies of a model read together."""
    P.GROUPED, P.PLACES = [f"{n}/{v}" for n in GROUPED for v in P_VIEWS[:3]], PLACES
    P.D.known = {"unseen": P.D.known["unseen"]}
    P.places(a)


def style(a):
    """Part 3. Links between parcels within one scan and across the two: stage 446's test on four main patterns a parcel. The 16 region networks also from their final codes (stage 446's own files)."""
    which, got, step, reps = P.STYLE[0], {}, 25, max(4 * REPEATS, 8)
    nets, old = {n: P_NAME[n] for n in networks()}, {f"{k}{s}": f"{w}_{s}" for k, w in (("C", "contrastive"), ("A", "autoencoder"), ("U", "untrained")) for s in KINDS[k][1]}
    for n, f in old.items():
        nets[f"code {n}"] = f"code {f}"
        with np.load(a.adni / f"stage446/local/{f}.npz") as d:
            P.D.code[f"code {f}"] = {f"main|{SCAN}": d[f"main|{SCAN}"]}
    jobs = [("style_one", f, which, i, min(i + step, reps)) for f in nets.values() for i in range(0, reps, step)] + [("style_point", f, which) for f in nets.values()]
    for j, r in zip(jobs, P.go(jobs, a.jobs)):
        got.setdefault((j[1], j[0]), []).append(r)
    X = {n: np.vstack([got[f, "style_point"][0], np.concatenate(got[f, "style_one"])]) for n, f in nets.items()}
    out = {"people": len(P.style_people(which)[0]), "repeats": reps, "models": {}, "gaps": {}}
    for model, ns in {**MODELS, **{f"{m}, final codes": [f"code {n}" for n in ns] for m, ns in MODELS.items() if ns[0][0] in "CAU"}}.items():
        m = np.mean([X[n] for n in ns], 0)
        sd = 2 * m[1:].std(0, ddof=1)
        out["models"][model] = {s: {"value": P.fine(m[0, i]), "low": P.fine(m[0, i] - 1.96 * sd[i]), "high": P.fine(m[0, i] + 1.96 * sd[i]), "copies": P.fine([X[n][0, i] for n in ns])} for i, s in enumerate(P.SAYS)}
    pairs = {f"{t}, 8 mm layer": [(f"{x}{s}", f"{y}{s}") for s in KINDS[x][1]] for t, (x, y) in {"contrastive - autoencoder": "ca", "contrastive - untrained": "cu", "autoencoder - untrained": "au", "tuned contrastive - tuned autoencoder": "nt"}.items()}
    pairs["regions, 8 mm layer: contrastive - autoencoder"] = [(f"C{s}", "A42") for s in THREE]
    pairs |= {f"regions, {KINDS[k][0].split(', ')[1]}: 8 mm layer - code": [(f"{k}{s}", f"code {k}{s}") for s in KINDS[k][1]] for k in "CAU"}
    pairs |= {f"regions, contrastive {s}: 8 mm layer - code": [(f"C{s}", f"code C{s}")] for s in THREE}
    for title, ps in pairs.items():
        for i in (3, 7):
            g = B.gap_of(np.array([X[x][:, i] for x, _ in ps]), np.array([X[y][:, i] for _, y in ps]), 2.0)
            out["gaps"][f"{title}: {P.SAYS[i]}"] = {q: P.fine(g[q]) for q in ("gap", "low", "high")} | {"word": B.say(g, .05)}
    main = P.SAYS[3]
    g, back = out["gaps"][f"contrastive - autoencoder, 8 mm layer: {main}"], [out["gaps"][f"regions, contrastive {s}: 8 mm layer - code: {main}"] for s in THREE]
    out["words"] = {"contrastive's inner layer is cleaner than the autoencoder's": "YES" if g["high"] < 0 and g["gap"] <= -.05 else "NO, IT IS WORSE" if g["low"] > 0 and g["gap"] >= .05 else "NOT SHOWN",
                    "style comes back inside": "YES" if all(q["low"] > 0 and q["gap"] >= .05 for q in back) else "NOT SHOWN"}
    before = json.loads((a.adni / "stage446/style.json").read_text())["real"][which]["codes"]
    out["stage 446's codes again, largest difference"] = max(abs(before[f]["strengths"][main]["value"] - float(X[f"code {n}"][0, 3])) for n, f in old.items())
    B.write(a.o / "style.json", out)
    print("STYLE", json.dumps(out["words"]), flush=True)


def style_point(name, which):
    use, base = P.style_people(which)
    return P.summary(*P.one_scan(P.D.code[name][f"main|{SCAN}"][:, :, use], base)[:2])


P.style_point = style_point


def real(a):
    """The real graphs of the 16 parcels: every trained network and one untrained."""
    k, deep, step = P.D.pick["cut"], P.D.pick["deep"], 25
    nets = [P_NAME[n] for n in networks() if n[0] not in "uvU" or n == "u42"]
    every = [f"{n}/{v}" for n in nets for v in P_VIEWS]
    reps = {n: max(REPEATS // 4, 1) if n.endswith("joined") else REPEATS for n in every}
    jobs = [("real_one", n, g, k, deep, -1, 0) for n in every for g in P.GRAPHS] + [("real_one", n, g, k, deep, i, min(i + step, reps[n])) for n in every for g in P.GRAPHS for i in range(0, reps[n], step)]
    jobs += [("shuffled_one", f"{P_NAME[n]}/{v}", g, k, deep, i) for n in ("c42", "a42") for v in P_VIEWS for g in ("unseen", "everyone") for i in range(SHUFFLES)]
    jobs += [("marker_places", f"{n}/{v}", g, k) for n in GROUPED for v in P_VIEWS[:3] for g in P.GRAPHS]
    got, out = {}, {"graphs": {}, "shuffled": {}, "places": {}}
    for j, r in zip(jobs, P.go(jobs, a.jobs)):
        got.setdefault((j[0], j[1], j[2], j[0] == "real_one" and j[5] < 0), []).append(r)
    for g in P.GRAPHS:
        use, _, base, names = P.setting(g)
        r = out["graphs"][g] = {"people": len(use), "columns always adjusted for": int(base.shape[1]), "nodes": [f"g{i:02d}" for i in range(G)] + names, "models": {}, "copies": {}}
        one = {}
        for n in every:
            near, _, strict, alone = got["real_one", n, g, True][0]
            one[n] = near, strict, np.array(alone), np.sum([x[0] for x in got["real_one", n, g, False]], 0) / reps[n]
        for model, ns in P.MODELS.items():
            for v in P_VIEWS:
                x = [one[f"{n}/{v}"] for n in ns if f"{n}/{v}" in one]
                if x:
                    r["models"][f"{model}/{v}"] = {"copies": len(x), "copies with the link": np.sum([y[0] for y in x], 0).astype(int).tolist(), "copies with the link at .01": np.sum([y[1] for y in x], 0).astype(int).tolist(), "share": P.fine(np.mean([y[3] for y in x], 0)),
                                                   "p of parcels with APOE4, markers, cognition, only age and sex beside, middle copy": [[float(f"{q:.3g}") for q in row] for row in np.median([y[2] for y in x], 0)]}
    for (kind, n, g, _), r in got.items():
        if kind == "shuffled_one":
            out["shuffled"][f"{n}|{g}"] = P.fine(np.mean(r))
        if kind == "marker_places":
            out["places"][f"{n}|{g}"] = r[0]
    out["arrows"] = "not shown: in stage 446 fewer than half of the arrows at made-up markers were right"
    B.write(a.o / "real.json", out)
    print("REAL", len(jobs), flush=True)


def result(a):
    out = {n: json.loads((a.o / f"{n}.json").read_text()) for n in ("boxes", "patterns", "repeat", "whole", "brain", "reading", "choice", "known", "places", "style", "real", "again")}
    t, kn = out["whole"]["table"], out["known"]
    g = out["gates"] = {
        "stage 434 repeats": out["repeat"]["ok"], "stage 406's readings repeat": out["reading"]["ok"], "second program": out["again"]["ok"],
        "two markers without a link, smallest and largest rate": [f(v["true links found"][0] for v in t.values()) for f in (min, max)], "the same with patterns": [f(x[0] for v in t.values() if not v["true links with 30, 60, 120 patterns"][0][0] == 0 for x in v["true links with 30, 60, 120 patterns"]) for f in (min, max)],
        "shuffled people: false association left": {k: v["seven"]["false association left"]["gap"] for k, v in t.items() if k.endswith("shuffled")},
        "parcels: false links of markers without a cause, largest": max(v["no cause"]["false links per link"] for v in kn.values()), "parcels: a shuffled parcel's links, largest": max(v["parcel shuffled"]["linked after PC"] for v in kn.values()), "all parcels shuffled": out["real"]["shuffled"]}
    g["stage 446's style test repeats, largest difference"] = out["style"]["stage 446's codes again, largest difference"]
    g["part 3 may be read"] = bool(g["stage 446's style test repeats, largest difference"] < 1e-3 and g["second program"])
    g["part 1 may be read"] = bool(g["stage 434 repeats"] and g["stage 406's readings repeat"] and g["second program"] and .03 <= g["two markers without a link, smallest and largest rate"][0] and g["two markers without a link, smallest and largest rate"][1] <= .07 and min(g["shuffled people: false association left"].values()) >= .97)
    g["part 2 may be read"] = bool(g["second program"] and max(g["parcels: false links of markers without a cause, largest"], g["parcels: a shuffled parcel's links, largest"], *g["all parcels shuffled"].values()) <= .07)
    B.write(a.o / "result.json", out)
    print("RESULT", json.dumps(g), flush=True)


def main():
    q = argparse.ArgumentParser()
    q.add_argument("do", choices=["kernels", "cuts", "repeat", "whole", "words", "brain", "reading", "choose", "known", "places", "style", "real", "result"])
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    import inner448 as me

    t = time.time()
    if a.do in ("choose", "known", "places", "style", "real"):
        ready(a)
    getattr(me, a.do)(a)
    print(a.do, round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    main()
