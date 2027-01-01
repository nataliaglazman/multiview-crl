"""Stage 397 (RULES.md): does matching left with right (method 3) hold faint sizes better than matching T1 with FLAIR of one side (method 2), or than compression (method 1)?
Linear maps on principal components of the saved 2 mm scans; no network. Group results only in what is printed and in result.json; what recount397.py needs stays in PARTS (cluster).

  python pair397.py real RESULT.json PARTS --adni DIR --jobs 6
  python pair397.py worlds OUT.json --jobs 6          # the made-up checks a, b, c (lab PC)
  python pair397.py dry OUT.json PARTS --jobs 6       # one made-up world with the real shapes

World = dict: scans[view][side] = {region: (people, voxels)}; train, fit, new: rows of the scans; near: {region: predictors (fit+new, p)}; y: {region: (names, side of each, (fit+new, m))};
visits (optional) = scans the same way, [visit][view][side]. Side 0 = left, 1 = right (flipped)."""
import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
VIEWS, SIDES = ("t1", "flair"), (0, 1)
BASE, UNITS, WIDTHS, RIDGES, FOLDS, SEED, DRAWS, LINE, ENOUGH = 256, 32, (16, 32, 64), (0.001, 0.01, 0.1, 1.0, 10.0), 5, 397, 2000, 0.02, 0.05
PENALTIES = 10.0 ** np.arange(-1, 6.01, 0.5)
V_BASE, V_UNITS = 64, 16
PAIRINGS = {"T1-FLAIR": 0, "left-right": 1}


def folds(n, seed=SEED, k=FOLDS):
    return np.array_split(np.random.default_rng(seed).permutation(n), k)


# --- maps, no label ------------------------------------------------------------------------------------------------------


def components(x, k):
    """(mean, voxels x k) of the rows of x, through the people-by-people products."""
    m = x.mean(0)
    z = (x - m).astype(np.float64)
    w, u = np.linalg.eigh(z @ z.T)
    at = np.argsort(w)[::-1][:k]
    return m, (z.T @ u[:, at]) / np.sqrt(w[at])


def root(s, ridge):
    w, u = np.linalg.eigh(s + ridge * np.trace(s) / len(s) * np.eye(len(s)))
    return (u / np.sqrt(w)) @ u.T


def cca(x, y, ridge, k):
    """Maps of x and of y (columns: matched directions, the best matched first)."""
    x, y = x - x.mean(0), y - y.mean(0)
    n = len(x)
    a, b = root(x.T @ x / n, ridge), root(y.T @ y / n, ridge)
    u, _, v = np.linalg.svd(a @ (x.T @ y / n) @ b)
    return a @ u[:, :k], b @ v[:k].T


def rebuild(x, y, ridge, k):
    """Reduced-rank regression of y on x: x's map to k numbers, and those numbers' map to y."""
    x, y = x - x.mean(0), y - y.mean(0)
    s, c = x.T @ x / len(x), x.T @ y / len(x)
    b = np.linalg.solve(s + ridge * np.trace(s) / len(s) * np.eye(len(s)), c)
    v = np.linalg.eigh(c.T @ b)[1][:, ::-1][:, :k]
    return b @ v, v.T


def agree(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0) + 1e-30)


def choose(blocks, score, seed=SEED):
    """The ridge with the highest mean score over five folds of people. blocks: [(x, y)], each with one row per person, all blocks the same people."""
    got = np.zeros((FOLDS, len(RIDGES)))
    n = len(blocks[0][0])
    for f, h in enumerate(folds(n, seed)):
        r = np.setdiff1d(np.arange(n), h)
        cat = lambda i, at: np.concatenate([b[i][at] for b in blocks])  # noqa: E731
        xr, yr, xh, yh = cat(0, r), cat(1, r), cat(0, h), cat(1, h)
        for j, ridge in enumerate(RIDGES):
            got[f, j] = score(xr, yr, xh, yh, ridge)
    return RIDGES[int(got.mean(0).argmax())]


def cca_score(k):
    def score(xr, yr, xh, yh, ridge):
        a, b = cca(xr, yr, ridge, k)
        return agree(xh @ a, yh @ b).mean()

    return score


def rebuild_score(xr, yr, xh, yh, ridge):
    a, v = rebuild(xr, yr, ridge, UNITS)
    return -((yh - yr.mean(0) - (xh - xr.mean(0)) @ a @ v) ** 2).sum()


def pooled(blocks):
    return np.concatenate([b[0] for b in blocks]), np.concatenate([b[1] for b in blocks])


# --- reading -------------------------------------------------------------------------------------------------------------


def ridge_path(x, y, z):
    """Predictions at z for every penalty: (penalties, rows, targets). Columns of x scaled on x's rows."""
    m, s, c = x.mean(0), x.std(0) + 1e-12, y.mean(0)
    x, z = (x - m) / s, (z - m) / s
    w, u = np.linalg.eigh(x.T @ x)
    b, zu = u.T @ (x.T @ (y - c)), z @ u
    return np.stack([zu @ (b / (np.maximum(w, 0) + p)[:, None]) + c for p in PENALTIES])


def read(x, y, z, parts):
    """Ridge fitted on (x, y), the penalty of each target chosen by five folds; predicted at z."""
    err = np.zeros((len(PENALTIES), y.shape[1]))
    for h in parts:
        r = np.setdiff1d(np.arange(len(x)), h)
        err += ((ridge_path(x[r], y[r], x[h]) - y[h]) ** 2).sum(1)
    return ridge_path(x, y, z)[err.argmin(0), :, np.arange(y.shape[1])].T


def r2(y, p, w=None):
    """R2 of each column; w: (draws, people) counts -> (draws, columns)."""
    w = np.ones((1, len(y))) if w is None else w
    n = w.sum(1, keepdims=True)
    out = 1 - (w @ (y - p) ** 2) / (w @ y**2 - (w @ y) ** 2 / n)
    return out


# --- one region ----------------------------------------------------------------------------------------------------------


def region_part(name, world):
    import hippo383

    t0 = time.time()
    train, fit, new = world["train"], world["fit"], world["new"]
    base, axes = {}, {}
    for v in VIEWS:
        both = np.concatenate([world["scans"][v][s][name][train] for s in SIDES]).astype(np.float32)
        m, a = components(both, BASE)
        axes[v] = m, a
        base[v] = [(world["scans"][v][s][name].astype(np.float32) - m) @ a for s in SIDES]
    learn = {v: [base[v][s][train] for s in SIDES] for v in VIEWS}
    names, side, y = world["y"][name]
    nf = len(fit)
    own = hippo383.own_parts(y, world["near"][name], [(np.arange(nf), np.arange(nf, len(y)), [(np.setdiff1d(np.arange(nf), h), h) for h in folds(nf, 383)])])[0]
    whole = world.get("whole", {}).get(name)  # described: hippocampus as a whole measure
    parts = folds(nf, 398)

    maps, ridges, matched = {}, {}, {}
    maps["compression"] = {v: np.eye(BASE)[:, : max(WIDTHS)] for v in VIEWS}
    for p, cross in PAIRINGS.items():
        blocks = [(learn["t1"][s], learn["flair"][s ^ cross]) for s in SIDES]
        ridges[p] = choose(blocks, cca_score(UNITS))
        a, b = cca(*pooled(blocks), ridges[p], max(WIDTHS))
        maps[p] = {"t1": a, "flair": b}
        matched[p] = agree(*(np.concatenate([base[v][s ^ (cross if v == "flair" else 0)][new] @ maps[p][v][:, :UNITS] for s in SIDES]) for v in VIEWS))
        q = "rebuilding, " + p
        back = [(y_, x_) for x_, y_ in blocks]
        ridges[q] = [choose(blocks, rebuild_score), choose(back, rebuild_score)]
        maps[q] = {"t1": rebuild(*pooled(blocks), ridges[q][0], UNITS)[0], "flair": rebuild(*pooled(back), ridges[q][1], UNITS)[0]}

    def codes(m, s, k, rows):
        return np.hstack([base[v][s][rows] @ m[v][:, :k] for v in VIEWS])

    def reading(code, target):
        got = np.zeros((len(new), target.shape[1]))
        for s in SIDES:
            c = np.flatnonzero(side == s)
            got[:, c] = read(code(s, fit), target[:nf, c], code(s, new), parts)
        return got

    methods = {(m, k): (lambda s, rows, m=m, k=k: codes(maps[m], s, k, rows)) for m in ("compression", *PAIRINGS) for k in WIDTHS}
    methods |= {("rebuilding, " + p, UNITS): (lambda s, rows, m="rebuilding, " + p: codes(maps[m], s, UNITS, rows)) for p in PAIRINGS}
    methods["whole base", 2 * BASE] = lambda s, rows: np.hstack([base[v][s][rows] for v in VIEWS])
    pred = {f"{m}|{k}": reading(f, own) for (m, k), f in methods.items()}
    pred_whole = {f"{m}|{k}": reading(f, whole) for (m, k), f in methods.items()} if whole is not None else {}

    # the reader's own direction: read from T1 alone and from FLAIR alone; does the second say the same, on the same side and on the other side?
    sizes = {p: np.zeros(len(names)) for p in PAIRINGS}
    for s in SIDES:
        c = np.flatnonzero(side == s)
        z = np.concatenate([base["flair"][s][new], base["flair"][1 - s][new]])
        one = read(base["t1"][s][fit], own[:nf, c], base["t1"][s][new], parts)
        two = read(base["flair"][s][fit], own[:nf, c], z, parts)
        sizes["T1-FLAIR"][c], sizes["left-right"][c] = agree(one, two[: len(new)]), agree(one, two[len(new) :])

    out = {"voxels": len(axes["t1"][0]), "ridges": ridges, "matched": {p: matched[p].tolist() for p in PAIRINGS}, "size agreement": {p: sizes[p].tolist() for p in PAIRINGS}}

    # two visits: the maps learned again on the people with two visits, every pairing on the same scans
    pred_v = {}
    if world.get("visits") is not None:
        b = [{v: [((world["visits"][i][v][s][name].astype(np.float32) - axes[v][0]) @ axes[v][1])[:, :V_BASE] for s in SIDES] for v in VIEWS} for i in (0, 1)]
        sets = {"T1-FLAIR": [(b[i]["t1"][s], b[i]["flair"][s]) for i in (0, 1) for s in SIDES], "left-right": [(b[i]["t1"][s], b[i]["flair"][1 - s]) for i in (0, 1) for s in SIDES],
                "two visits": [(b[i]["t1"][s], b[1 - i]["flair"][s]) for i in (0, 1) for s in SIDES]}
        m2 = {"compression": {v: np.eye(V_BASE)[:, :V_UNITS] for v in VIEWS}}
        out["visits"] = {"people": len(b[0]["t1"][0]), "ridges": {}}
        for p, blocks in sets.items():
            r = out["visits"]["ridges"][p] = choose(blocks, cca_score(V_UNITS))
            m2[p] = dict(zip(VIEWS, cca(*pooled(blocks), r, V_UNITS)))
        for m, w in m2.items():
            pred_v[m] = reading(lambda s, rows, w=w: np.hstack([base[v][s][rows][:, :V_BASE] @ w[v] for v in VIEWS]), own)

    keep = {"y": own[nf:], "side": side, "own": own, "whole": np.zeros(0) if whole is None else whole, "train": train, "fit": fit, "new": new, "parts": np.concatenate(parts), "sizes": np.array([len(p) for p in parts]),
            "ridge2": ridges["T1-FLAIR"], "ridge3": ridges["left-right"], **{f"base_{v}_{s}": base[v][s] for v in VIEWS for s in SIDES}}
    out["seconds"] = time.time() - t0
    return out, {"pred": pred, "whole": pred_whole, "visits": pred_v}, keep


# --- all regions ---------------------------------------------------------------------------------------------------------


def word(gap, low, high):
    return "yes" if gap >= LINE and low > 0 else "no" if high < LINE else "cannot tell"


def summary(got, world, seed=SEED):
    """Scores, gaps, intervals and words from every region's predictions."""
    regions = list(got)
    n = len(world["new"])
    w = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), DRAWS).astype(float)
    ends = lambda d: [float(x) for x in np.percentile(d, [2.5, 97.5])]  # noqa: E731
    out = {"people": {k: len(world[k]) for k in ("train", "fit", "new")}, "scores": {}, "by region": {}, "gaps": {}, "gaps by region": {}}

    def scores(kind):
        point, draws = {}, {}
        for m in got[regions[0]][1][kind]:
            y = {g: got[g][2]["y"] for g in regions}
            point[m] = np.array([r2(y[g], got[g][1][kind][m]).mean() for g in regions])
            draws[m] = np.stack([r2(y[g], got[g][1][kind][m], w).mean(1) for g in regions])
        return point, draws

    point, draws = scores("pred")
    for m in point:
        out["scores"][m] = [float(point[m].mean()), *ends(draws[m].mean(0))]
        out["by region"][m] = {g: float(x) for g, x in zip(regions, point[m])}

    def gap(point, draws, a, b):
        d = draws[a] - draws[b]
        return [float((point[a] - point[b]).mean()), *ends(d.mean(0))], {g: [float(point[a][i] - point[b][i]), *ends(d[i])] for i, g in enumerate(regions)}

    for k in WIDTHS:
        for q, (a, b) in {"A": ("left-right", "T1-FLAIR"), "B": ("left-right", "compression"), "T1-FLAIR minus compression": ("T1-FLAIR", "compression")}.items():
            out["gaps"][f"{q}|{k}"], out["gaps by region"][f"{q}|{k}"] = gap(point, draws, f"{a}|{k}", f"{b}|{k}")
    for p in PAIRINGS:
        out["gaps"][f"rebuilding, {p} minus matching|{UNITS}"] = gap(point, draws, f"rebuilding, {p}|{UNITS}", f"{p}|{UNITS}")[0]
    whole = out["scores"][f"whole base|{2 * BASE}"][0]
    out["words"] = {q: word(*out["gaps"][f"{q}|{UNITS}"]) if whole >= ENOUGH else "the test can't answer" for q in "AB"}
    out["pairing"] = {p: {"mean agreement of the 32 in new people": float(np.mean([np.mean(got[g][0]["matched"][p]) for g in regions])),
                          "by region: first, 16th, 32nd": {g: [got[g][0]["matched"][p][i] for i in (0, 15, 31)] for g in regions},
                          "sizes: mean agreement of the reader's direction": float(np.mean([np.mean(got[g][0]["size agreement"][p]) for g in regions])),
                          "share of sizes above the 32nd direction": float(np.mean(np.concatenate([np.array(got[g][0]["size agreement"][p]) > got[g][0]["matched"][p][UNITS - 1] for g in regions])))}
                      for p in PAIRINGS}
    for g in regions:
        names, side, _ = world["y"][g]
        if "Hippocampus" in names:
            at = [i for i, x in enumerate(names) if x == "Hippocampus"]
            y, whole_y = got[g][2]["y"], got[g][2]["whole"][len(world["fit"]) :]
            out["hippocampus"] = {k: {m: r2(t[:, at], p[:, at])[0].round(4).tolist() for m, p in got[g][1][kind].items()} for k, kind, t in (("own part, left and right", "pred", y), ("whole, left and right", "whole", whole_y))}
    if got[regions[0]][1]["visits"]:
        point, draws = scores("visits")
        out["two visits"] = {"people": got[regions[0]][0]["visits"]["people"], "scores": {m: [float(point[m].mean()), *ends(draws[m].mean(0))] for m in point},
                             "gaps": {f"two visits minus {b}": gap(point, draws, "two visits", b)[0] for b in ("T1-FLAIR", "left-right", "compression")} | {"left-right minus T1-FLAIR": gap(point, draws, "left-right", "T1-FLAIR")[0]}}
    out["regions"] = {g: {k: got[g][0][k] for k in ("voxels", "ridges", "seconds")} | {"sizes read": len(world["y"][g][0])} for g in regions}
    return out


def save(path, info, preds, keep):
    tmp = path.with_name(f".{path.name}")
    with open(tmp, "wb") as f:
        np.savez(f, info=json.dumps(info), **{f"{k}~{m}": x for k, d in preds.items() for m, x in d.items()}, **{f"keep~{k}": x for k, x in keep.items()})
    tmp.replace(path)


def load(path):
    preds, keep = {"pred": {}, "whole": {}, "visits": {}}, {}
    with np.load(path) as d:
        info = json.loads(str(d["info"]))
        for k in d.files:
            a, _, b = k.partition("~")
            if a in preds:
                preds[a][b] = d[k]
            elif a == "keep":
                keep[b] = d[k]
    return info, preds, keep


# --- the measures --------------------------------------------------------------------------------------------------------


def targets(table, codes, person, frozen, regions):
    """near and y of every region from the full table (people x 253) and age, sex, head size."""
    at = {c: i for i, c in enumerate(codes)}
    totals = set(frozen["totals left out of the predictors"])
    near, y, whole = {}, {}, {}
    for g in regions:
        rows = frozen["regions"][g]
        mine = {r["left"] for r in rows} | {r["right"] for r in rows}
        near[g] = np.column_stack([person, table[:, [i for c, i in at.items() if c not in mine and c not in totals]]])
        read_ = [(r["what"], 0, r["left"]) for r in rows] + [(r["what"], 1, r["right"]) for r in rows if r["read right"]]
        y[g] = [r[0] for r in read_], np.array([r[1] for r in read_]), table[:, [at[r[2]] for r in read_]]
        if g == "g09":
            whole[g] = y[g][2]
    return near, y, whole


# --- made-up people ------------------------------------------------------------------------------------------------------

STRONG, FAINT, TWIN = 1.0, 0.22, 0.85


def made_up(kind, seed, voxels=1500, visits=0):
    """kind 'a': loud patterns shared by T1 and FLAIR of one side, not by the two sides; 'b': by all four; 'c': as 'a', the measures' rows shuffled. Real numbers of people."""
    rng = np.random.default_rng([397, seed, "abc".index(kind)])
    frozen = json.loads((H / "measures397.json").read_text())
    codes = [x["name"] for x in json.loads((H / "measures371.json").read_text())["measures"]]
    n, loud, regions = 1552, 60, list(frozen["regions"])
    train, new = np.arange(1121), np.sort(rng.choice(np.arange(1121, n), 272, replace=False))
    fit = np.sort(rng.choice(train, 710, replace=False))
    person = rng.normal(size=(n, 3))
    general = np.column_stack([person, rng.normal(size=(n, 5))])  # what moves every measure
    at = {c: i for i, c in enumerate(codes)}
    table = general @ rng.normal(size=(8, 253)) * 0.35 + rng.normal(size=(n, 253)) * 0.6
    noise = lambda *s: rng.normal(size=s, scale=1.0).astype(np.float32)  # noqa: E731
    scans = {v: [{}, {}] for v in VIEWS}
    second = [{v: [{}, {}] for v in VIEWS} for _ in (0, 1)] if visits else None
    who = np.sort(rng.choice(train, visits, replace=False)) if visits else None
    for g in regions:
        rows = frozen["regions"][g]
        m = len(rows)
        shared = noise(n, m)
        size = [np.sqrt(TWIN) * shared + np.sqrt(1 - TWIN) * noise(n, m) for _ in SIDES]
        for s, key in enumerate(("left", "right")):
            for j, r in enumerate(rows):
                table[:, at[r[key]]] += size[s][:, j]
        pattern = noise(loud, voxels)
        first = noise(n, loud)
        folds_ = [first, first if kind == "b" else noise(n, loud)]
        look = {v: noise(m, voxels) for v in VIEWS}  # a size need not look alike in T1 and FLAIR
        only = {v: noise(40, voxels) for v in VIEWS}
        turn = {v: pattern if v == "t1" else 0.5 * pattern + 0.9 * noise(loud, voxels) for v in VIEWS}
        body = {(v, s): STRONG * (folds_[s] + 0.2 * noise(n, loud)) @ turn[v] + FAINT * (size[s] + 0.45 * noise(n, m)) @ look[v] for v in VIEWS for s in SIDES}
        for v in VIEWS:
            for s in SIDES:
                scans[v][s][g] = body[v, s] + 0.8 * noise(n, 40) @ only[v] + noise(n, voxels)
                for i in range(2 if visits else 0):
                    second[i][v][s][g] = body[v, s][who] + 0.8 * noise(visits, 40) @ only[v] + noise(visits, voxels)
    rows = np.concatenate([fit, new])
    table = table[rows]
    if kind == "c":
        table = table[rng.permutation(len(table))]
    table = (table - table[:710].mean(0)) / table[:710].std(0)
    near, y, whole = targets(table, codes, person[rows], frozen, regions)
    return {"scans": scans, "train": train, "fit": fit, "new": new, "near": near, "y": y, "whole": whole, "visits": second}


# --- the real people -----------------------------------------------------------------------------------------------------


def real(adni):
    import adni_anchors as A
    import hippo383
    import own_parts as O
    import shared_measures as SM

    frozen = json.loads((H / "measures397.json").read_text())
    bank = adni / "bank_n4_96"
    ids = {k: np.load(bank / f"{k}_ids.npy").astype(str) for k in ("train", "val", "test")}
    held = np.concatenate([ids["val"], ids["test"]])
    values, near_day, _ = A.load_anchors(adni / "stage105/anchors.csv", manifest=adni / "bank_n4_64/manifest.csv")
    raw, cols, _ = SM.raw_measures(adni / "stage105/anchors.csv", adni / "stage138/freesurfer.csv")
    codes, tr, he, x_tr, x_he, _, _ = O.table(raw, cols, ids["train"], held, {s for s in values if s in near_day})
    y_tr, y_he, _, _ = O.own(x_tr, x_he, 0)
    everyone = np.concatenate([ids["train"], held])
    fit, new = tr, len(ids["train"]) + he
    known = [x["name"] for x in json.loads((H / "measures371.json").read_text())["measures"]]
    print("CHECK people", {k: len(v) for k, v in ids.items()}, "read:", len(fit), "+", len(new), "measures:", len(codes), flush=True)
    if (len(ids["train"]), len(held), len(fit), len(new), len(codes)) != (1121, 431, 710, 272, 253) or set(codes) != set(known) or len(set(everyone)) != 1552:
        raise SystemExit("CHECK FAILED: people or measures")
    who = everyone[np.concatenate([fit, new])]
    born = hippo383.born_and_sex(adni / "stage112b/demographics.csv")
    with open(adni / "stage105/anchors.csv", newline="") as f:
        scanned = {r["subject"]: r["t1_date"] for r in csv.DictReader(f)}
    person = np.full((len(who), 3), np.nan)
    for i, s in enumerate(who):
        p = born.get(s, {})
        if "male" in p:
            person[i, 1] = p["male"]
        if "dob" in p and scanned.get(s):
            person[i, 0] = (date.fromisoformat(scanned[s][:10]) - p["dob"]).days / 365.25
        person[i, 2] = np.log(raw[s][0])
    print("CHECK age, sex, head size missing:", np.isnan(person).sum(0).tolist(), flush=True)
    person = np.where(np.isnan(person), np.nanmean(person[: len(fit)], 0), person)
    regions = list(frozen["regions"])
    near, y, whole = targets(np.vstack([y_tr, y_he]), codes, person, frozen, regions)
    print("CHECK predictors and sizes read:", {g: (near[g].shape[1], len(y[g][0])) for g in regions}, flush=True)

    maps = np.load(H / "maps330.npz")["GEO16"]
    masks = {g: maps == int(g[1:]) for g in regions}
    turned = {g: np.roll(np.flip(m, 0), 1, 0) for g, m in masks.items()}  # voxel i of a side is voxel 96 - i of the other
    for g in regions:
        if masks[g][0].any() or turned[g][0].any():
            raise SystemExit("CHECK FAILED: a region touches the scan's edge")

    def cut(files):
        out = [{g: [] for g in regions} for _ in SIDES]
        for f in files:
            x = np.load(f)
            if x.shape[1:] != (96, 96, 96) or not np.isfinite(x).all():
                raise SystemExit("CHECK FAILED: a scan file")
            for i in range(0, len(x), 100):
                b = x[i : i + 100]
                fl = np.roll(np.flip(b, 1), 1, 1)
                for g in regions:
                    out[0][g].append(b[:, masks[g]])
                    out[1][g].append(fl[:, masks[g]])
        return [{g: np.concatenate(v) for g, v in o.items()} for o in out]

    scans = {v: cut([bank / f"{k}_{v}.npy" for k in ("train", "val", "test")]) for v in VIEWS}
    for g in regions:
        mean = [np.stack([scans[v][s][g][:1121].astype(np.float32).mean(0) for v in VIEWS]) for s in SIDES]
        like = [float(np.corrcoef(mean[0][i], mean[1][i])[0, 1]) for i in (0, 1)]
        print(f"CHECK {g}: {int(masks[g].sum())} voxels; the mean left and flipped right scan agree {like[0]:.3f} T1, {like[1]:.3f} FLAIR", flush=True)
        if min(like) < 0.7:
            raise SystemExit("CHECK FAILED: the flipped side does not match")

    folder = adni / "stage319/visits"
    with open(folder / "people.csv", newline="") as f:
        subject = np.array([r["subject"] for r in csv.DictReader(f)])
    row = np.flatnonzero(np.load(folder / "keep.npy") & np.isin(subject, ids["train"]))
    order = {s: i for i, s in enumerate(everyone)}
    visits = []
    for i in (1, 2):
        got = {v: cut([folder / f"visit{i}_{v}.npy"]) for v in VIEWS}
        visits.append({v: [{g: x[row] for g, x in got[v][s].items()} for s in SIDES] for v in VIEWS})
    bank_rows = np.array([order[s] for s in subject[row]])
    a, b = (x.astype(np.float32) - x.astype(np.float32).mean(0) for x in (visits[0]["t1"][0]["g09"], scans["t1"][0]["g09"][bank_rows]))
    print(f"CHECK two visits: {len(row)} training people; first visit against the bank's scan of the same person, median agreement {np.median((a * b).sum(1) / np.sqrt((a**2).sum(1) * (b**2).sum(1))):.3f}", flush=True)
    return {"scans": scans, "train": np.arange(1121), "fit": fit, "new": new, "near": near, "y": y, "whole": whole, "visits": visits}


# --- commands ------------------------------------------------------------------------------------------------------------


def run(world, jobs, parts=None):
    """Every region; finished regions are saved in `parts` and taken from there."""
    from joblib import Parallel, delayed

    def one(g):
        f = parts and Path(parts) / f"{g}.npz"
        if f and f.exists():
            return load(f)
        got = region_part(g, world)
        if f:
            save(f, *got)
        return got

    regions = list(world["y"])
    got = dict(zip(regions, Parallel(n_jobs=jobs, backend="threading")(delayed(one)(g) for g in regions) if jobs > 1 else [one(g) for g in regions]))
    return summary(got, world)


def one_world(kind, seed):
    r = run(made_up(kind, seed), 1)
    return {"kind": kind, "seed": seed, "words": r["words"], "A": r["gaps"][f"A|{UNITS}"], "B": r["gaps"][f"B|{UNITS}"], "scores": {m: s[0] for m, s in r["scores"].items()},
            "above": {p: r["pairing"][p]["share of sizes above the 32nd direction"] for p in PAIRINGS}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("real", "worlds", "dry"))
    p.add_argument("out")
    p.add_argument("parts", nargs="?")
    p.add_argument("--adni", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--worlds", type=int, default=10)
    a = p.parse_args()
    if a.what == "worlds":
        from joblib import Parallel, delayed

        got = Parallel(n_jobs=a.jobs, verbose=5)(delayed(one_world)(k, s) for k in "abc" for s in range(a.worlds))
        yes = {k: sum(g["words"]["A"] == "yes" for g in got if g["kind"] == k) for k in "ab"}
        most = max(x for g in got if g["kind"] == "c" for x in g["scores"].values())
        res = {"a: A says yes": yes["a"], "b: A says yes": yes["b"], "c: highest score": most, "passes": bool(yes["a"] >= 0.9 * a.worlds and yes["b"] <= 0.1 * a.worlds and most <= 0.02), "worlds": got}
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
        for g in got:
            print(g["kind"], g["seed"], g["words"], "A", np.round(g["A"], 3), "B", np.round(g["B"], 3), {m: round(x, 3) for m, x in g["scores"].items() if m.split("|")[1] in ("32", "512")}, g["above"])
        print({k: v for k, v in res.items() if k != "worlds"})
        sys.exit(0 if res["passes"] else 1)
    Path(a.parts).mkdir(parents=True, exist_ok=True)
    t = time.time()
    world = real(a.adni) if a.what == "real" else made_up("a", 99, voxels=18200, visits=264)
    print(f"loaded in {time.time() - t:.0f} s", flush=True)
    res = run(world, a.jobs, a.parts)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("people", "scores", "gaps", "words", "pairing", "regions")}, indent=1))
    print(f"all in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
