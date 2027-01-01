"""Stage 314 (rules in causal/stage314/NOTES.md, written before this code or any result): are the contrastive model's matched T1 and FLAIR codes
read badly when they are laid side by side? Five ways to read two scans, for both models; the two models' codes joined; and each feature's
strength in the scans, the yardstick for faint features. Stage 304's reader, people, folds and resamples, unchanged. Nothing is trained.
Group results only: no subject ID, no per-person value.

  python ways314.py read OUT_DIR --procs N <stage 281's input flags>      # cluster: OUT_DIR/parts, result.json
  python ways314.py rule RESULT.json [--out TXT]
"""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import bias304 as L
import both304 as B
import breakdown312 as D
import core281 as C
import finer304 as F

RUNS = (42, 1, 2)
WAYS = ("T1", "FLAIR", "side", "code", "votes")  # the five ways in NOTES.md
QUARTERS = {"code25": 0.25, "code75": 0.75}  # the averaged code with this weight on T1
MAIN = {f"{c}{'' if w == 512 else w}": (w, c) for w in D.WIDTHS for c in "RA"}  # R, A, R256, A256, ...
OTHERS = ("R1", "A2", "A1", "E", "P")  # stage 304's other codes: 1 mm, extra people, both; the pair that differs only in the loss
JOINED = ("mixed", "twoR", "twoA")  # rule 3's mixed code and its two controls
SECOND = {42: 1, 1: 2, 2: 42}  # the second run in a control
BIAS = (("R", "side"), ("A", "side"), ("R", "code"), ("A1", "side"), ("A1", "FLAIR"), ("A1", "code"))
MARGIN, FAINT, ONE_SIDED = 0.01, 64, 2.0
FS, M = ("whole", "own"), 253
G = SimpleNamespace()  # what the forked workers read


# --- the codes and the ways to read them -----------------------------------------------------------------------------


def load(a):
    """{model: {run: representation}} on the same people in the same order, and their IDs (kept in memory only)."""
    wide, ids = D.load(a.adni)
    out = {m: {int(lab.rsplit("_s", 1)[1]): wide[w][lab] for lab in B.CODES[c]} for m, (w, c) in MAIN.items()}
    for c in OTHERS:
        reps, got = F.load(SimpleNamespace(adni=a.adni, code=c))
        assert all(np.array_equal(x, y) for x, y in zip(ids, got)), (c, "other people")
        out[c] = {s: reps[f"{c}_s{s}"] for s in RUNS}
    return out, ids


def scans(rep):
    """Everyone's T1 code and FLAIR code in the bank's order, each unit standardized in each scan on the trained-on people."""
    out = []
    for v in range(2):
        x = np.asarray(rep[3][v], dtype=np.float64)
        out.append((C.bank_rows(rep, v) - x.mean(0)) / (x.std(0) + 1e-12))
    return out


def averaged(rep, weight=0.5):
    t1, flair = scans(rep)
    return weight * t1 + (1 - weight) * flair


def useless(rep, n_train, run):
    """The T1 code beside another person's FLAIR code, shuffled among the trained-on people and among the new people."""
    x, z = (C.bank_rows(rep, v) for v in range(2))
    r = np.random.default_rng([314, run])
    return np.hstack([x, z[np.concatenate([r.permutation(n_train), n_train + r.permutation(len(z) - n_train)])]])


def designs(model, run):
    """What the reader is given: {way: (everyone, numbers)}. The averaged votes need no design of their own."""
    if model in JOINED:
        shared, own, other = averaged(G.codes["R256"][run]), G.codes["A256"], SECOND[run]
        return {"joined": np.hstack({"mixed": [shared, *scans(own[run])], "twoR": [shared, *scans(G.codes["R256"][other])],
                                     "twoA": [*scans(own[run]), *scans(own[other])]}[model])}
    rep = G.codes[model][run]
    out = {"T1": B.block(rep, "T1"), "FLAIR": B.block(rep, "FLAIR"), "side": B.block(rep, "both"), "code": averaged(rep)}
    out.update({k: averaged(rep, q) for k, q in QUARTERS.items()})
    if model in ("R", "A"):
        out["useless"] = useless(rep, G.n_train, run)
    return out


def match(rep):
    """How alike the two codes are: the correlation of a unit in T1 with the same unit in FLAIR, averaged over the units, on the
    trained-on and on the new people."""
    out = []
    for part in (3, 4):
        x, z = (np.asarray(rep[part][v], dtype=np.float64) for v in range(2))
        x, z = ((k - k.mean(0)) / (k.std(0) + 1e-12) for k in (x, z))
        out.append(float((x * z).mean(0).mean()))
    return out


# --- the reader ------------------------------------------------------------------------------------------------------


def left_out(x, y, penalties):
    """(people, columns): each person's error when a ridge with the penalty already chosen for the column is fitted without them."""
    n, xc, yc = len(x), x - x.mean(0), y - y.mean(0)
    u, s, _ = np.linalg.svd(xc, full_matrices=False)
    proj, sq, out = u.T @ yc, u**2, np.empty(y.shape)
    for p in np.unique(penalties):
        cols, d = penalties == p, s**2 / (s**2 + p)
        out[:, cols] = (yc[:, cols] - u @ (d[:, None] * proj[:, cols])) / (1 - 1 / n - sq @ d)[:, None]
    return out


class Reader:
    """Stage 304's kernel readout on the wide grid (bias304.reader), which also keeps, fold by fold, the fitted people's targets and
    their left-out errors in the linear step."""

    def __init__(self):
        self.errors, self.targets = [], []

    def __call__(self, x_fit, x_held, y_fit):
        import panel_check
        import score260

        g = score260.GRIDS["wide"]
        kern = panel_check.LooKernel(x_fit, x_held, gammas=g["gammas"], alphas=g["alphas"])
        p, _, penalties = score260.kprime_columns(kern, y_fit, g["ridge"])
        self.errors.append(left_out(kern.design_train[:, 1:], y_fit, np.asarray(penalties)))
        self.targets.append(y_fit)
        return {"linear": p, "kernel": p}


def best_way(pred, errors, targets, folds, new, tables):
    """Predictions by each fold's best way, picked per table on the fitted people no model was trained on. tables: name -> (its
    columns, the columns whose average picks). Also the picks, as places in WAYS."""
    out, picks = np.full(pred["T1"].shape, np.nan), {t: [] for t in tables}
    for f, held in enumerate(folds):
        n = new[np.setdiff1d(np.arange(len(new)), held)]
        y = targets[f][n]
        r2 = np.array([1 - (errors[w][f][n] ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0) for w in WAYS])
        for t, (cols, judge) in tables.items():
            k = int(r2[:, judge].mean(1).argmax())
            out[np.ix_(held, cols)] = pred[WAYS[k]][np.ix_(held, cols)]
            picks[t].append(k)
    return out, picks


def read(group, model, run):
    import adni_anchors as A
    import code_to_code as T

    rows, y, cov, seed, tables = G.groups[group]
    folds, new = T.fold_list(len(rows)), rows >= G.n_train
    pred, errors, targets, ys = {}, {}, None, None
    for way, x in designs(model, run).items():
        reader = Reader()
        ys, p = C.cross_predict(x[rows], y, folds, reader, cov)
        pred[way], errors[way], targets = p["kernel"], reader.errors, reader.targets
    picks = {}
    if model not in JOINED:
        pred["votes"] = (pred["T1"] + pred["FLAIR"]) / 2
        errors["votes"] = [(p + q) / 2 for p, q in zip(errors["T1"], errors["FLAIR"])]
        pred["best"], picks = best_way(pred, errors, targets, folds, new, tables)
    idx = A.boot_indices(int(new.sum()), seed=seed)
    return {"ways": list(pred), "r2": np.array([A.r2(ys[new], p[new]) for p in pred.values()]),
            "boot": np.array([A.boot_r2(ys[new], p[new], idx).astype(np.float32) for p in pred.values()]),
            "trained": np.array([A.r2(ys[~new], p[~new]) for p in pred.values()]), "picks": json.dumps(picks)}


# --- how strong a feature is in the scans ----------------------------------------------------------------------------


def shares(x, y):
    """The share of the scans' differences between people that goes with each column of y, less what chance gives. x: (people, voxels)."""
    x = x - x.mean(0)
    total = float(np.einsum("ij,ij->", x, x, dtype=np.float64)) / len(x)
    z = ((y - y.mean(0)) / y.std(0)).astype(x.dtype)
    b = (x.T @ z).astype(np.float64) / len(x)
    return (b**2).sum(0) / total - 1 / (len(x) - 1)


def strength(bank, ids):
    """Each FreeSurfer measure's and own part's share in T1 and FLAIR, and the same for shuffled people (what chance gives)."""
    import residual

    rows, y, *_ = G.groups["fs"]
    sample = np.asarray(np.load(f"{bank}/train_flair.npy", mmap_mode="r")[:200], dtype=np.float32)
    mask = (sample != 0).mean(0) >= 0.5
    got = [np.load(f"{bank}/{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")]
    assert np.array_equal(got[0], ids[0].astype(str)) and np.array_equal(np.concatenate(got[1:]), ids[1].astype(str)), "other people in the bank"
    ends, order, out = np.cumsum([0] + [len(x) for x in got]), np.random.default_rng(314).permutation(len(rows)), {}
    for key, scan in (("t1", "T1"), ("flair", "FLAIR")):
        files = [np.load(f"{bank}/{s}_{key}.npy", mmap_mode="r") for s in ("train", "val", "test")]
        x = np.empty((len(rows), int(mask.sum())), dtype=np.float32)
        for k, i in enumerate(rows):
            j = int(np.searchsorted(ends, i, side="right")) - 1
            x[k] = residual.standard(np.asarray(files[j][i - ends[j]], dtype=np.float32), mask)
        out[scan], out[scan + " by chance"] = shares(x, y), shares(x, y[order])
    return out


def bias(model, way, run):
    """Stage 304's simulated study on lesion load: price, bias left and share not read after adjusting for one code."""
    rows, y, _, seed, _ = G.groups["fs"]
    j = G.names.index(B.LESION)
    e = L.estimate({"x": designs(model, run)[way][rows]}, y[:, [j]], [B.LESION], rows >= G.n_train, seed)
    return {"price": e["price"][:, 0], "bias": e["bias"]["x"][:, 0], "unread": e["unread"]["x"][:, 0]}


def one(task):
    out, t0 = G.parts / ("_".join(str(x) for x in task) + ".npz"), time.time()
    if not out.exists():
        got = strength(G.bank, G.ids) if task[0] == "strength" else bias(*task[1:]) if task[0] == "bias" else read(*task)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, **got)
        tmp.replace(out)
    return task, time.time() - t0


def plan():
    codes = [(m, s) for m in (*MAIN, *OTHERS, *JOINED) for s in RUNS]
    return [("fs", *c) for c in codes] + [("strength",)] + [("wmh", *c) for c in codes] + [("bias", m, w, s) for m, w in BIAS for s in RUNS]


# --- joining the parts ------------------------------------------------------------------------------------------------


def part(*task):
    with np.load(G.parts / ("_".join(str(x) for x in task) + ".npz")) as d:
        return {k: d[k] for k in d.files}


def recorded_files(model, t, way):
    """Where stage 304 or 312 kept the same read."""
    h = {"side": "both"}.get(way, way)
    if model in OTHERS:
        return [f"stage304/finer/parts/{model}_{t}_{h}.npz"]
    w, c = MAIN[model]
    if w == 512:
        return [f"stage304/quick/parts/{t}_{h}_{c}.npz"]
    if w == 64:
        return [f"stage312/parts/64_{B.UCD if t == 'wmh' else t}_{h}_{lab}.npz" for lab in B.CODES[c]]
    return [f"stage304/widths/parts/w{w}_{t}_{h}_{c}.npz"]


def recorded(model, t, way):
    """The same read in stage 304 or 312: (runs, measures)."""
    got = []
    for f in (Path(G.adni) / x for x in recorded_files(model, t, way)):
        with np.load(f) as d:
            got.append(np.atleast_2d(d["r2"]))
    return np.concatenate(got)


def recorded_bias(c):
    """Stage 304's own bias on lesion load after adjusting for both scans' codes side by side: one value a run."""
    for f in sorted((Path(G.adni) / "stage304/bias/parts").glob(f"best_both_{c}_*of*.npz")):
        with np.load(f) as d:
            names = [str(x) for x in d["names"]]
            if B.LESION in names:
                return d["bias"][:, 0, names.index(B.LESION)]
    raise SystemExit("stage 304's lesion bias is missing")


def interval(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def rank_corr(x, y):
    rank = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(rank(x), rank(y))[0, 1])


def groups_of_features(s):
    """name -> columns: the average's 192 measures and their thirds by strength, own parts, one-sided features, each type."""
    own = {k: v[M:] for k, v in s.items()}
    strong, average = np.maximum(own["T1"], own["FLAIR"]), np.flatnonzero(G.readable["whole"])
    order = average[np.argsort(strong[average], kind="stable")]
    seen = strong > max(np.percentile(own[f"{v} by chance"], 95) for v in C.VIEWS)
    low = {v: np.maximum(own[v], 1e-12) for v in C.VIEWS}
    out = {"average": average, "faint third": order[:FAINT], "middle third": order[FAINT:-FAINT], "strong third": order[-FAINT:],
           "own parts": M + np.flatnonzero(G.readable["own"]), "own parts, faint third": M + order[:FAINT],
           "mostly in FLAIR": np.array([j for j in average if seen[j] and low["FLAIR"][j] >= ONE_SIDED * low["T1"][j]], dtype=int),
           "mostly in T1": np.array([j for j in average if seen[j] and low["T1"][j] >= ONE_SIDED * low["FLAIR"][j]], dtype=int),
           "all 253": np.arange(M)}
    types = {t: [G.names.index(x) for x in xs] for t, xs in json.loads(D.TYPES.read_text()).items()}
    assert sum(map(len, types.values())) == M
    return {**{k: v for k, v in out.items() if len(v)}, **{t: np.array(js) for t, js in types.items()}}, strong


def join():
    s = part("strength")
    sets, strong = groups_of_features(s)
    j_les, cells, boots, each, gate = G.names.index(B.LESION), {}, {}, {}, {}
    picks, runs, trained = {}, {}, {}
    for model in (*MAIN, *OTHERS, *JOINED):
        fs, wm = ([part(g, model, r) for r in RUNS] for g in ("fs", "wmh"))
        ways = [str(x) for x in fs[0]["ways"]]
        r2, boot, old = (np.array([p[k] for p in fs]) for k in ("r2", "boot", "trained"))  # (runs, ways, [resamples,] columns)
        r2w, bootw = (np.array([p[k] for p in wm]) for k in ("r2", "boot"))
        for i, w in enumerate(ways):
            mid, mb = np.median(r2[:, i], 0), np.median(boot[:, i], 0).astype(np.float64)
            each[model, w] = mid, mb
            for name, js in sets.items():
                boots[model, w, name] = mb[:, js].mean(1)
                cells.setdefault(model, {}).setdefault(w, {})[name] = [float(mid[js].mean()), *interval(boots[model, w, name])]
            boots[model, w, "UC Davis volume"] = np.median(bootw[:, i, :, 0], 0).astype(np.float64)
            cells[model][w]["UC Davis volume"] = [float(np.median(r2w[:, i, 0])), *interval(boots[model, w, "UC Davis volume"])]
            runs.setdefault(model, {})[w] = {k: r2[:, i, js].mean(1).tolist() for k, js in (("average", sets["average"]), ("faint third", sets["faint third"]),
                                                                                           ("lesions", [j_les]))}
            trained.setdefault(model, {})[w] = np.median(old[:, i], 0)[sets["average"]].mean().item()
        if model not in JOINED:
            picks[model] = {t: {w: sum(json.loads(str(p["picks"]))[t].count(k) for p in (fs if t != "wmh" else wm)) for k, w in enumerate(WAYS)} for t in (*FS, "wmh")}
            for w in ("T1", "FLAIR", "side"):
                i = ways.index(w)
                for t, new in (("whole", r2[:, i, :M]), ("own", r2[:, i, M:]), ("wmh", r2w[:, i])):
                    gate[f"{model} {t} {w}"] = float(np.abs(new - recorded(model, t, w)).max())

    def less(x, y):
        """x minus y, each (model, way), on every group of features, with the paired interval."""
        return {n: [cells[x[0]][x[1]][n][0] - cells[y[0]][y[1]][n][0], *interval(boots[(*x, n)] - boots[(*y, n)])] for n in cells[x[0]][x[1]]}

    def leads(x, y):
        (p, pb), (q, qb) = each[x], each[y]
        lo, hi = np.percentile(pb - qb, [2.5, 97.5], axis=0)
        return {t: {"delta": (p - q)[c].tolist(), "lo": lo[c].tolist(), "hi": hi[c].tolist(), "x": p[c].tolist(), "y": q[c].tolist()} for t, c in (("whole", slice(0, M)), ("own", slice(M, None)))}

    control = {n: max(("twoR", "twoA"), key=lambda m: cells[m]["joined"][n][0]) for n in cells["mixed"]["joined"]}
    out = {"gate": gate, "sets": {k: [G.names[j % M] for j in js] for k, js in sets.items() if k not in ("all 253",)},
           "strength": {k: {"whole": v[:M].tolist(), "own": v[M:].tolist()} for k, v in s.items()}, "names": G.names, "cells": cells, "runs": runs,
           "trained_on_people": trained, "picks": picks, "match": {m: [match(G.codes[m][r]) for r in RUNS] for m in (*MAIN, *OTHERS)},
           "rule1": less(("R", "code"), ("R", "side")), "rule2": less(("R", "best"), ("A", "best")),
           "rule3": {n: [*less(("mixed", "joined"), (c, "joined"))[n], c] for n, c in control.items()},
           "more": {m: {"code - side": less((m, "code"), (m, "side")), "votes - side": less((m, "votes"), (m, "side")), "side - T1": less((m, "side"), (m, "T1")),
                        "best - side": less((m, "best"), (m, "side")), "code - T1": less((m, "code"), (m, "T1"))} for m in (*MAIN, *OTHERS)},
           "useless numbers": {m: less((m, "useless"), (m, "T1")) for m in "RA"},
           "ahead by width": {str(w): less((f"R{'' if w == 512 else w}", "best"), (f"A{'' if w == 512 else w}", "best")) for w in D.WIDTHS},
           "mixed against each model": {m: less(("mixed", "joined"), (m, "best")) for m in "RA"},
           "finer and more people": {m: less((m, "best"), ("R", "best")) for m in ("R1", "A2", "A1")},
           "leads": {str(w): leads((f"R{'' if w == 512 else w}", "best"), (f"A{'' if w == 512 else w}", "best")) for w in D.WIDTHS},
           "reading follows strength": {m: {"whole": rank_corr(strong, each[m, "best"][0][:M]), "own": rank_corr(strong, each[m, "best"][0][M:])}
                                        for m in ("R", "A", "R1", "A1")}, "bias": {}}
    for m, w in BIAS:
        got = [part("bias", m, w, r) for r in RUNS]
        out["bias"][f"{m} {w}"] = {k: [float(np.median([g[k][0] for g in got])), *interval(np.median([g[k][1:] for g in got], 0))] for k in ("price", "bias", "unread")}
        if w == "side" and m in "RA":
            gate[f"{m} lesion bias"] = float(np.abs(np.array([g["bias"][0] for g in got]) - recorded_bias(m)).max())
    return out


def tables(ids, a):
    """What the workers read: FreeSurfer's measures and their own parts in one group (the same people), UC Davis volume in another."""
    (names, rows, whole, _, seed), (again, rows2, own, _, seed2), (_, rw, yw, cov, sw) = (B.table(t, ids, a) for t in (*FS, "wmh"))
    assert names == again and np.array_equal(rows, rows2) and seed == seed2 and len(names) == M
    readable = {t: F.readable_of(Path(a.adni) / "stage281/score.json", t, names) for t in FS}
    return names, readable, (rows, np.hstack([whole, own]), None, seed), (rw, yw, cov, sw)


def set_up(codes, ids, names, readable, fs, wmh, a, out_dir):
    G.codes, G.ids, G.n_train, G.names, G.readable, G.adni, G.bank = codes, ids, len(ids[0]), names, readable, a.adni, a.bank2
    G.parts = out_dir / "parts"
    G.parts.mkdir(parents=True, exist_ok=True)
    G.groups = {"fs": (*fs, {t: (k * M + np.arange(M), k * M + np.flatnonzero(readable[t])) for k, t in enumerate(FS)}),
                "wmh": (*wmh, {"wmh": (np.arange(1), np.arange(1))})}


def read_cmd(a):
    out_dir, t0 = Path(a.out), time.time()
    codes, ids = load(a)
    set_up(codes, ids, *tables(ids, a), a, out_dir)
    tasks, took = plan(), {}
    print(f"loaded {len(codes)} models; {int(G.readable['whole'].sum())} and {int(G.readable['own'].sum())} readable; {len(tasks)} parts; {time.time() - t0:.0f} s", flush=True)
    with mp.get_context("fork").Pool(a.procs) as pool:
        for i, (task, s) in enumerate(pool.imap_unordered(one, tasks, chunksize=1)):
            took.setdefault(task[0], []).append(s)
            if (i + 1) % 10 == 0 or i + 1 == len(tasks):
                print(f"{i + 1} of {len(tasks)} parts; {time.time() - t0:.0f} s; seconds a part {({k: round(float(np.mean(v))) for k, v in took.items()})}", flush=True)
    (out_dir / "result.json").write_text(json.dumps(join()))
    print(f"RESULT joined; {time.time() - t0:.0f} s", flush=True)


# --- the rules --------------------------------------------------------------------------------------------------------


def word(d, up, down, level):
    return up if d[0] >= MARGIN and d[1] > 0 else down if d[0] <= -MARGIN and d[2] < 0 else level


RULES = (("RULE 1, averaged code minus side by side, contrastive", "rule1", ("averaging helps", "averaging costs", "no clear difference")),
         ("RULE 2, contrastive minus autoencoder, each read its best way", "rule2", ("contrastive ahead", "autoencoder ahead", "about even")),
         ("RULE 3, mixed code minus the better control", "rule3", ("they add to each other",) + ("no more than a second run does",) * 2))


def rule(path, out=None):
    d = json.loads(Path(path).read_text())
    iv = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    worst = max(d["gate"], key=d["gate"].get)
    good = d["gate"][worst] <= B.TOL
    lines = [f"CHECKS {'PASS' if good else 'FAIL, nothing is read'}: {len(d['gate'])} recorded reads repeated, largest miss {d['gate'][worst]:.6f} ({worst})"]
    if good:
        c = d["cells"]
        for title, key, words in RULES:
            for n in ("average", "faint third"):
                x = d[key][n]
                lines.append(f"{title}, {n}: {iv(x)}: {word(x, *words).upper()}" + (f" (control {x[3]})" if key == "rule3" else ""))
        for m in ("R", "A", "R1", "A2", "A1", "E", "P", *[x for x in MAIN if x not in "RA"]):
            for n in ("average", "faint third", "own parts", "White-matter lesions", "UC Davis volume"):
                lines.append(f"Described, {m}, {n}: " + ", ".join(f"{w} {c[m][w][n][0]:.3f}" for w in (*WAYS, "best", *QUARTERS)))
        lines += [f"Described, {m} joined: " + ", ".join(f"{n} {c[m]['joined'][n][0]:.3f}" for n in ("average", "faint third", "own parts", "White-matter lesions", "UC Davis volume")) for m in JOINED]
        lines += [f"Runs, {m}, average: " + "; ".join(f"{w} " + " ".join(f"{v:.3f}" for v in d["runs"][m][w]["average"]) for w in (*WAYS, "best")) for m in ("R", "A", "R1", "A1")]
        lines += [f"Best way picked (folds and runs), {m}: {d['picks'][m]}" for m in d["picks"]]
        for m in "RA":
            x = d["useless numbers"][m]["average"]
            lines.append(f"EXPLANATION A, {m}: T1 beside another person's FLAIR minus T1 alone, average {iv(x)}; side by side minus T1 alone {iv(d['more'][m]['side - T1']['average'])}")
        for m in ("R", "A", "R1", "A2", "A1", "E", "P"):
            t = d["trained_on_people"][m]
            lines.append(f"EXPLANATION B, {m}: average on trained-on people " + ", ".join(f"{w} {t[w]:.3f}" for w in WAYS) + "; on new people " + ", ".join(f"{w} {c[m][w]['average'][0]:.3f}" for w in WAYS)
                         + f"; the two codes' match {np.median([x[0] for x in d['match'][m]]):.2f} trained-on, {np.median([x[1] for x in d['match'][m]]):.2f} new")
        for n in c["R"]["best"]:
            lines.append(f"By kind, {n}: best way " + ", ".join(f"{m} {c[m]['best'][n][0]:.3f}" for m in ("R", "A", "R1", "A2", "A1")) + f"; contrastive minus autoencoder {iv(d['rule2'][n])}; averaged minus side by side {iv(d['rule1'][n])}"
                         + f"; 1 mm and more people {iv(d['finer and more people']['A1'][n])}")
        for w, x in d["leads"].items():
            r = x["whole"]
            q = [sum(1 for e, lo, hi in zip(r["delta"], r["lo"], r["hi"]) if s * e >= C.MARGIN and (lo if s > 0 else -hi) > 0) for s in (1, -1)]
            lines.append(f"Described, {w} units, best way: clear leads {q[0]} to {q[1]} of {M}; average {iv(d['ahead by width'][w]['average'])}")
        lines.append(f"Strength: groups {({k: len(v) for k, v in d['sets'].items() if 'third' in k or 'mostly' in k})}; rank correlation of the read with strength {d['reading follows strength']}")
        lines += [f"Lesion bias left, {k}: {iv(x['bias'])}, not read {iv(x['unread'])}, nothing adjusted {iv(x['price'])}" for k, x in d["bias"].items()]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="")
    return good


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("out")
    r.add_argument("--procs", type=int, required=True)
    for flag in B.FLAGS:
        r.add_argument(flag, required=True)
    u = sub.add_parser("rule")
    u.add_argument("result")
    u.add_argument("--out")
    a = p.parse_args()
    read_cmd(a) if a.cmd == "read" else rule(a.result, a.out)


if __name__ == "__main__":
    main()
