"""Stage 354 (rules in causal/stage354/NOTES.md, written before this code): how much of the agreement between two training runs comes from what only one scan type shows? Each
run's components are split into the part its own code of the OTHER scan type predicts (S, shared) and the rest (R, left over). Nothing is trained. Group results only.

  python split354.py list
  python split354.py files --adni DIR
  python split354.py design OUT.npz --adni DIR --manifest CSV --anchors CSV --bank2 DIR      # per person: stays in the pod's own folder
  python split354.py split OUT.npz --kind K --variant plain|labels|images --adni DIR --design NPZ
  python split354.py read OUT.npz --kind K INPUT_FLAGS
  python split354.py join OUT.json --parts DIR
  python split354.py rule OUT.json --before STAGE348.json [--out TXT]
  python split354.py synthetic OUT.json                                                      # on the PC
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

import seed_stability as S  # stage 222's copy, the same file as stage 184's
import stable348 as O

TOP, OTHER, FIVE = 20, 50, 5
KINDS = ("Se", "Qe", "R1e", "P1e", "R6", "P6", "U2", "U1")
VARIANTS = ("plain", "labels", "images")
MODES = ("new", "inside new", "all")
READ = ("Se", "Qe", "R1e", "P1e")
SHUFFLED = ("Se", "Qe")
PAIRED = {"2 mm": ("Se", "Qe"), "1 mm": ("R1e", "P1e"), "1 mm, six runs": ("R6", "P6")}
RULED = ("2 mm", "1 mm")
LATE = {"R6": {3: "320d174c4008", 4: "ec19d4f05ccf", 5: "7bd477178b75"}, "P6": {3: "32d3770070e4", 4: "a91f1129fd87", 5: "4bf6eb8be61b"},
        "U2": {42: "d47a04b8a7ac", 1: "d7e4aebe0530", 2: "4a1309235248"}}
ACQUISITION = ("site", "t1_protocol", "flair_protocol", "adni4_protocol", "phase", "field_strength")  # stage 255's
CEILING, NOISE, SAME, BOOT_SEED = 0.2, 0.03, 1e-6, S.BOOT_SEED + 2  # stage 348's resamples of the new people
INPUTS = {"Y": ("Y",), "S": ("S",), "R": ("R",), "S and R": ("S", "R")}


def files_cmd(a):
    first = O.load(a.adni, "Se")[2]
    for kind in KINDS:
        for s in O.RUNS[kind]:
            f, step = O.path(a.adni, kind, s)
            want = LATE.get(kind, {}).get(s) or O.FILES[{"R6": "R1e", "P6": "P1e"}.get(kind, kind)][s]
            got = hashlib.sha256(f.read_bytes()).hexdigest()[:12]
            if got != want:
                raise SystemExit(f"{kind}, run {s}: {f.name} is {got}, not the checked {want}")
        assert all(np.array_equal(x, y) for x, y in zip(O.load(a.adni, kind)[2], first)), f"{kind}: other people, or another order"
        print(f"FILES {kind} runs {list(O.RUNS[kind])}", flush=True)


# --- readouts that never see the person they are scored on -----------------------------------------------------------


def folded(x, t, folds):
    """S.cross_fit for one block of targets: (target in each fold's scale, prediction in that scale, prediction in the target's own size)."""
    n, out = len(x), [np.zeros(t.shape) for _ in range(3)]
    for held in folds:
        fit = np.setdiff1d(np.arange(n), held)
        mean, sd = t[fit].mean(0), t[fit].std(0) + 1e-12
        p = S.predict(x[fit], x[held], (t[fit] - mean) / sd)["kernel"]
        out[0][held], out[1][held], out[2][held] = (t[held] - mean) / sd, p, p * sd + mean
    return out


def fresh(x, t, n_train):
    """New people from one readout fitted on all training people, in the target's own size."""
    mean, sd = t[:n_train].mean(0), t[:n_train].std(0) + 1e-12
    return S.predict(x[:n_train], x[n_train:], (t[:n_train] - mean) / sd)["kernel"] * sd + mean


def rows_of(mode, n, n_train):
    return np.arange(n) if mode == "all" else np.arange(n_train, n)


def shared_part(x, y, mode, n_train):
    """S for every person the mode needs (n rows; people the mode does not use are nan)."""
    out = np.full(y.shape, np.nan)
    if mode == "new":
        out[:n_train] = folded(x[:n_train], y[:n_train], S.fold_list(n_train))[2]
        out[n_train:] = fresh(x, y, n_train)
    else:
        out[n_train:] = folded(x[n_train:], y[n_train:], S.fold_list(len(x) - n_train))[2]
    return out


def second(x, t, mode, n_train):
    """(target, prediction) on the scored people."""
    if mode == "new":
        return t[n_train:], fresh(x, t, n_train)
    return t[n_train:], folded(x[n_train:], t[n_train:], S.fold_list(len(x) - n_train))[2]


# --- the scores ------------------------------------------------------------------------------------------------------


def total(y, w):
    """Weighted sum of squares about the weighted mean, summed over columns, for each row of weights."""
    return w @ (y**2).sum(1) - ((w @ y) ** 2).sum(1) / w.sum(1)


def product(p, y, w):
    return w @ (p * y).sum(1) - ((w @ p) * (w @ y)).sum(1) / w.sum(1)


def tables(y, p):
    c, e = y - y.mean(0), y - p
    return c.T @ c / len(y), e.T @ e / len(y)


def by_variance(cy, cr):
    return float(1 - np.trace(cr) / np.trace(cy))


def every_direction(cy, cr):
    w = S.inverse_root(cy, 1e-12 * np.trace(cy))
    return float(1 - np.trace(w @ cr @ w) / len(cy))


def equal_noise(cy, cr):
    """The share of the variance both scans hold, if each states it equally well: the root of each direction's predicted share, weighted by variance."""
    val, vec = np.linalg.eigh(cy)
    root = (vec * np.sqrt(np.maximum(val, 0))) @ vec.T
    w = S.inverse_root(cy, 1e-12 * np.trace(cy))
    e = np.eye(len(cy)) - w @ cr @ w
    val, vec = np.linalg.eigh((e + e.T) / 2)
    return float(np.trace(root @ ((vec * np.sqrt(np.clip(val, 0, 1))) @ vec.T) @ root) / np.trace(cy))


def canonical(ya, yb, fit):
    """Paired directions of two sets of components, fitted on the rows fit, most shared first: (ya's, yb's), unit variance there."""
    parts = []
    for y in (ya, yb):
        m = y[fit].mean(0)
        u, s, vt = np.linalg.svd(y[fit] - m, full_matrices=False)
        parts.append(((y - m) @ vt.T / s * np.sqrt(len(fit)), u))
    left, _, right = np.linalg.svd(parts[0][1].T @ parts[1][1], full_matrices=False)
    return parts[0][0] @ left, parts[1][0] @ right.T


def split(codes, n_train, modes=MODES, shuffle=False, tell=None):
    """Every (predicting run i, target run j, scan type v): the scores of Y, S, R and the canonical directions. Also the parts themselves, {(mode, j, v): (Y, S, R)}."""
    n, k = next(iter(codes.values())).shape[1], min(TOP, next(iter(codes.values())).shape[2])
    train = np.arange(n_train)
    wide = {j: S.reduce(c, train, min(OTHER, c.shape[2])) for j, c in codes.items()}
    out, held_parts, cv = {}, {}, {}
    for j in codes:
        for v in (0, 1):
            y, u = wide[j][v][:, :k], 1 - v
            cv[j, v] = canonical(y, wide[j][u], train)
            for mode in modes:
                rows = rows_of(mode, n, n_train)
                scaled = folded(codes[j][u], y, S.fold_list(n)) if mode == "all" else None  # shared_part's own steps for this mode
                s = scaled[2] if mode == "all" else shared_part(codes[j][u], y, mode, n_train)
                held_parts[mode, j, v] = (y, s, y - s)
                cy, cr = tables(y[rows], s[rows])
                key = f"{mode}|{j}|{v}|"
                out[key + "cross cy"], out[key + "cross cr"] = cy, cr
                out[key + "R share"] = float(np.trace(tables((y - s)[rows], 0 * s[rows])[0]) / np.trace(cy))
                a, b = cv[j, v][0][rows], cv[j, v][1][rows]
                out[key + "cv scans"] = np.array([np.corrcoef(a[:, q], b[:, q])[0, 1] ** 2 for q in range(k)])
                if mode == "all":  # the check against stage 348: its folds, its scaling
                    out[f"check|{j}|{j}|{v}"] = S.scores(*scaled[:2])["a"]
    r = np.random.default_rng(354)
    order = {j: np.concatenate([r.permutation(n_train), n_train + r.permutation(n - n_train)]) for j in codes}
    for i in codes:
        for v in (0, 1):
            x = codes[i][v]
            for mode in modes:
                rows, targets, names = rows_of(mode, n, n_train), [], []
                for j in codes:
                    for name, t in zip("YSR", held_parts[mode, j, v]):
                        names.append((j, name)), targets.append(t)
                    names.append((j, "C")), targets.append(cv[j, v][0])
                    if shuffle and mode == "new" and j != i:
                        for name, t in zip("YSR", held_parts[mode, j, v]):
                            names.append((j, "shuffled " + name)), targets.append(t[order[j]])
                targets = np.nan_to_num(np.hstack(targets))
                scaled = folded(x, targets, S.fold_list(n)) if mode == "all" else None
                truth, pred = (targets, scaled[2]) if mode == "all" else second(x, targets, mode, n_train)
                w = np.vstack([np.ones(len(rows)), S.counts_of(len(rows), seed=S.BOOT_SEED if mode == "all" else BOOT_SEED)])
                at = {name: slice(q * k, (q + 1) * k) for q, name in enumerate(names)}
                for j in codes:
                    key = f"{mode}|{i}|{j}|{v}|"
                    py = pred[:, at[j, "Y"]]
                    for name in "YSR":
                        y, p = truth[:, at[j, name]], pred[:, at[j, name]]
                        out[key + name + " cy"], out[key + name + " cr"] = tables(y, p)
                        out[key + name + " boot"] = 1 - (w @ ((y - p) ** 2).sum(1)) / total(y, w)
                    size = total(truth[:, at[j, "Y"]], w)
                    out[key + "pieces"] = np.array([product(py, truth[:, at[j, name]], w) / size for name in "SR"])
                    y, p = truth[:, at[j, "C"]], pred[:, at[j, "C"]]
                    out[key + "cv runs"] = 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
                    if mode == "all" and j != i:
                        out[f"check|{i}|{j}|{v}"] = S.scores(scaled[0][:, at[j, "Y"]], scaled[1][:, at[j, "Y"]])["a"]
                    if (j, "shuffled S") in at:
                        out[key + "shuffled"] = np.array([by_variance(*tables(truth[:, at[j, "shuffled " + name]], pred[:, at[j, "shuffled " + name]])) for name in "YSR"])
        if tell:
            print(f"{tell} run {i}", flush=True)
    return out, held_parts


# --- acquisition settings --------------------------------------------------------------------------------------------


def design_cmd(a):
    """One row per person: the labels' columns and the image statistics of both scans. It holds per-person values, so it stays in the pod."""
    from joblib import Parallel, delayed

    import adni_audit as AU
    import nuisance as N

    ids = np.concatenate(O.load(a.adni, "Se")[2]).astype(str)
    info, _ = AU.subjects(a.manifest, a.anchors)
    known = np.array([s in info for s in ids])
    lab = AU.label_codes({s: info.get(s, dict.fromkeys(AU.AUDITED)) for s in ids}, list(ids))
    labels = np.concatenate([AU.one_hot(*lab[k]) for k in ACQUISITION], 1)

    def some(part, view, rows):
        vol = np.load(Path(a.bank2) / f"{part}_{view}.npy", mmap_mode="r")
        return [N.scan_stats(vol[i]) for i in rows]

    stats = {}
    for part in ("train", "val", "test"):
        who = np.load(Path(a.bank2) / f"{part}_ids.npy", allow_pickle=True).astype(str)
        got = []
        for view in N.BANK_VIEWS:
            done = Parallel(n_jobs=a.jobs)(delayed(some)(part, view, rows) for rows in np.array_split(np.arange(len(who)), 24))
            got.append(np.array([x for chunk in done for x in chunk]))
        stats |= dict(zip(who, np.hstack(got)))
    image = np.array([stats.get(s, [np.nan] * 6) for s in ids])
    missing = ~np.isfinite(image).all(1)
    image = np.where(np.isfinite(image), image, np.nanmean(image, axis=0))
    np.savez(a.out, ids=ids, labels=labels, images=(image - image.mean(0)) / image.std(0))
    counts = {k: len(lab[k][1]) for k in ACQUISITION}
    print(f"DESIGN {len(ids)} people, {int((~known).sum())} without labels, {int(missing.sum())} without image statistics; classes {counts}; {labels.shape[1]} label columns", flush=True)


def cleaned(codes, d, n_train):
    """Codes minus what a ridge fit on d predicts (fitted on training people; training people by five folds), and the share of the new people's code variance it predicted."""
    from sklearn.linear_model import RidgeCV

    from adni_audit import ALPHAS

    train, out, share = np.arange(n_train), {}, []
    for j, c in codes.items():
        out[j] = np.empty_like(c)
        for v in (0, 1):
            m, sd = c[v][:n_train].mean(0), c[v][:n_train].std(0) + 1e-12
            z, p = (c[v] - m) / sd, np.zeros(c[v].shape)
            for held in S.fold_list(n_train):
                fit = np.setdiff1d(train, held)
                p[held] = RidgeCV(alphas=ALPHAS).fit(d[fit], z[fit]).predict(d[held])
            p[n_train:] = RidgeCV(alphas=ALPHAS).fit(d[:n_train], z[:n_train]).predict(d[n_train:])
            out[j][v] = z - p
            share.append(O.pooled(z[n_train:], p[n_train:]))
    return out, float(np.mean(share))


def split_cmd(a):
    t0 = time.time()
    codes, n_train, ids = O.load(a.adni, a.kind)
    share = 0.0
    if a.variant != "plain":
        with np.load(a.design) as d:
            assert np.array_equal(d["ids"], np.concatenate(ids).astype(str))
            x = d["labels"] if a.variant == "labels" else np.hstack([d["labels"], d["images"]])
        codes, share = cleaned(codes, x, n_train)
    out, _ = split(codes, n_train, MODES, a.kind in SHUFFLED and a.variant == "plain")
    n = next(iter(codes.values())).shape[1]
    np.savez(a.out, runs=list(codes), people=[n_train, n - n_train], removed=share, **out)
    print(f"PART split {a.kind} {a.variant}: {n_train} + {n - n_train} people, {time.time() - t0:.0f} s", flush=True)


# --- the brain measures ----------------------------------------------------------------------------------------------


def read_cmd(a):
    """Stage 344's 84 measures, reader, folds and new people, from each part of the split (the "new" way), one scan at a time."""
    import bias304 as F
    import both304 as B
    import code_to_code as T
    import core281 as C

    t0 = time.time()
    codes, n_train, ids = O.load(a.adni, a.kind)
    names, rows, y, _, _ = B.table("whole", ids, a)
    want, held = F.measures_of(a.measures), rows >= n_train
    m = y[:, [names.index(x) for x in want]]
    m = (m - m.mean(0)) / m.std(0)
    r2 = np.zeros((len(codes), 2, len(INPUTS), len(want)))
    for s, j in enumerate(codes):
        comps = S.reduce(codes[j], np.arange(n_train), TOP)
        for v in (0, 1):
            shared = shared_part(codes[j][1 - v], comps[v], "new", n_train)
            part = {"Y": comps[v], "S": shared, "R": comps[v] - shared}
            for q, use in enumerate(INPUTS.values()):
                p = C.cross_predict(np.hstack([part[x] for x in use])[rows], m, T.fold_list(len(m)), F.reader)[1]["kernel"][held]
                r2[s, v, q] = 1 - ((m[held] - p) ** 2).sum(0) / ((m[held] - m[held].mean(0)) ** 2).sum(0)
    np.savez(a.out, names=want, runs=list(codes), inputs=list(INPUTS), r2=r2, people=[len(rows), int(held.sum())])
    print(f"PART read {a.kind}: {len(want)} measures, {len(rows)} people, {int(held.sum())} new, {time.time() - t0:.0f} s", flush=True)


# --- the join and the rule -------------------------------------------------------------------------------------------


def summed(got, runs, modes=MODES):
    """One kind of code: every score, the two scan types averaged; median (lowest, highest) over pairs of runs, or over runs."""
    pairs, out, boots = [(i, j) for i in runs for j in runs if i != j], {}, {}
    spread, both = O.spread, lambda key: np.mean([got[key.format(v=v)] for v in (0, 1)], axis=0)
    for mode in modes:
        o = out[mode] = {}
        for name in "YSR":
            for how, f in (("by variance", by_variance), ("every direction", every_direction)):
                score = {(i, j): np.mean([f(got[f"{mode}|{i}|{j}|{v}|{name} cy"], got[f"{mode}|{i}|{j}|{v}|{name} cr"]) for v in (0, 1)]) for i in runs for j in runs}
                own = {j: score[j, j] for j in runs}
                o.setdefault(name, {})[how] = {"raw": spread([score[p] for p in pairs]), "ceiling": spread(list(own.values())), "ratio": spread([score[i, j] / own[j] for i, j in pairs]), "values": [score[i, j] / own[j] for i, j in pairs]}
        up, down = (np.array([both(f"{mode}|{i}|{j}|{{v}}|S boot") for i, j in who]) for who in (pairs, [(j, j) for _, j in pairs]))
        boots[mode] = np.median(up[:, 1:] / down[:, 1:], axis=0)
        o["S"]["by variance"]["interval"] = O.ends(o["S"]["by variance"]["ratio"][0], boots[mode])
        part = np.array([both(f"{mode}|{i}|{j}|{{v}}|pieces") for i, j in pairs])  # (pairs, S or R, everyone and the resamples)
        share = part[:, 1] / part.sum(1)
        o["pieces"] = {"shared": spread(part[:, 0, 0]), "left over": spread(part[:, 1, 0]), "sum": spread(part[:, :, 0].sum(1)), "left-over share": spread(share[:, 0]), "interval": O.ends(np.median(share[:, 0]), np.median(share[:, 1:], axis=0))}
        o["R share of Y"] = spread([both(f"{mode}|{j}|{{v}}|R share") for j in runs])
        o["other scan, same run"] = spread([np.mean([by_variance(got[f"{mode}|{j}|{v}|cross cy"], got[f"{mode}|{j}|{v}|cross cr"]) for v in (0, 1)]) for j in runs])
        o["scan-specific, equal noise"] = spread([1 - np.mean([equal_noise(got[f"{mode}|{j}|{v}|cross cy"], got[f"{mode}|{j}|{v}|cross cr"]) for v in (0, 1)]) for j in runs])
        scans, agree = np.array([both(f"{mode}|{j}|{{v}}|cv scans") for j in runs]), np.array([both(f"{mode}|{i}|{j}|{{v}}|cv runs") for i, j in pairs])
        o["canonical"] = [{"directions": f"{q + 1}-{q + FIVE}", "scans": spread(scans[:, q : q + FIVE].mean(1)), "runs": spread(agree[:, q : q + FIVE].mean(1))} for q in range(0, scans.shape[1] - FIVE + 1, FIVE)]
        shuffled = [both(f"{mode}|{i}|{j}|{{v}}|shuffled") for i, j in pairs if f"{mode}|{i}|{j}|0|shuffled" in got]
        if shuffled:
            o["shuffled"] = {name: spread([x[q] for x in shuffled]) for q, name in enumerate("YSR")}
    if "all" in modes:
        out["check"] = {"same scan, another run": [float(both(f"check|{i}|{j}|{{v}}")) for i, j in pairs], "other scan, same run": [float(both(f"check|{j}|{j}|{{v}}")) for j in runs]}
    return out, boots


def gap_of(c, x, bc, bx, mode):
    p, q = (d[mode]["S"]["by variance"] for d in (c, x))
    low = min(p["ceiling"][0], q["ceiling"][0])
    return {"gap": O.ends(p["ratio"][0] - q["ratio"][0], bc[mode] - bx[mode]), "apart": bool(p["ratio"][1] > q["ratio"][2] or q["ratio"][1] > p["ratio"][2]), "contrastive": p["ratio"], "autoencoder": q["ratio"], "lower ceiling": low}


def word(d):
    return "NOT READ (ceiling below .2)" if d["lower ceiling"] < CEILING else O.word(d).replace("agree more", "agree more on the shared part")


def join(a):
    out, boots = {"split": {}, "gaps": {}, "removed": {}, "read": {}}, {}
    for variant in VARIANTS:
        for kind in KINDS:
            with np.load(Path(a.parts) / f"split_{kind}_{variant}.npz") as d:
                got = {k: d[k] for k in d.files}
            assert [int(x) for x in got["runs"]] == list(O.RUNS[kind])
            out["people"], out["removed"][f"{kind} {variant}"] = got["people"].tolist(), float(got["removed"])
            out["split"].setdefault(variant, {})[kind], boots[variant, kind] = summed(got, O.RUNS[kind])
        out["gaps"][variant] = {w: {m: gap_of(out["split"][variant][c], out["split"][variant][x], boots[variant, c], boots[variant, x], m) for m in MODES} for w, (c, x) in PAIRED.items()}
    for kind in READ:
        with np.load(Path(a.parts) / f"read_{kind}.npz") as d:
            r2, names = d["r2"], d["names"].astype(str).tolist()
            out["read people"] = d["people"].tolist()
        at = names.index("ST128SV")
        out["read"][kind] = {x: {"both": O.spread(r2[:, :, q].mean((1, 2))), "T1": O.spread(r2[:, 0, q].mean(1)), "FLAIR": O.spread(r2[:, 1, q].mean(1)), "ST128SV on FLAIR": O.spread(r2[:, 1, q, at]), "each": r2[:, :, q].mean((0, 1)).round(4).tolist()} for q, x in enumerate(INPUTS)}
        out["measures"] = names
    Path(a.out).write_text(json.dumps(out))
    print("JOINED", flush=True)


T = lambda v: f"{v[0]:.3f} ({v[1]:.3f} to {v[2]:.3f})"
G3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"


def show(o, pad="    "):
    lines = []
    for mode, d in o.items():
        if mode == "check":
            continue
        s, r, y, c = d["S"], d["R"], d["Y"], d["pieces"]
        lines += [f"{pad}{mode}", f"{pad}  plain agreement, by variance {T(y['by variance']['raw'])}; every direction {T(y['every direction']['raw'])}"]
        for name, z in (("shared", s), ("left over", r)):
            for how in ("by variance", "every direction"):
                q = z[how]
                lines.append(f"{pad}  {name:9s} {how:15s}: raw {T(q['raw'])}, ceiling {T(q['ceiling'])}, ratio {T(q['ratio'])}")
        lines.append(f"{pad}  pieces of the plain agreement: shared {T(c['shared'])}, left over {T(c['left over'])}; left-over share {T(c['left-over share'])} [{c['interval'][1]:.3f}, {c['interval'][2]:.3f}]")
        lines.append(f"{pad}  of the components' variance: other scan predicts {T(d['other scan, same run'])}, left over {T(d['R share of Y'])}, scan-specific if equal noise {T(d['scan-specific, equal noise'])}")
        if d["canonical"]:
            lines.append(f"{pad}  canonical directions (two scans | two runs): " + "; ".join(f"{q['directions']}: {q['scans'][0]:.3f} | {T(q['runs'])}" for q in d["canonical"]))
        if "shuffled" in d:
            lines.append(f"{pad}  people shuffled: " + ", ".join(f"{k} {T(v)}" for k, v in d["shuffled"].items()))
    return lines


def gates(d, before):
    far, old = 0.0, json.loads(Path(before).read_text())["codes"]
    for kind in KINDS:
        c, o = d["split"]["plain"][kind]["check"], old[kind]
        far = max(far, *np.abs(np.array(c["same scan, another run"]) - o[O.MAIN]["values"]), *np.abs(np.array(O.spread(c["other scan, same run"])) - o["scans"]["other scan, same run"][O.MAIN]))
    noise = {k: d["split"]["plain"][k]["new"]["shuffled"]["S"] for k in SHUFFLED}
    return {f"repeats stage 348 within {max(far, 1e-12):.1e}": bool(far <= SAME), "people shuffled, shared part: " + ", ".join(f"{k} {T(v)}" for k, v in noise.items()) + "; not above +.03": all(v[2] <= NOISE for v in noise.values())}


def rule(path_, before, out=None):
    d = json.loads(Path(path_).read_text())
    ok = gates(d, before)
    lines = [f"People: {d['people'][0]} trained on, {d['people'][1]} new", "CHECKS"] + [f"  {k}: {'passes' if v else 'FAILS'}" for k, v in ok.items()]
    lines.append("\nTHE RULE: agreement on the shared part, raw / ceiling, by variance, new people, contrastive minus autoencoder" if all(ok.values()) else "A CHECK FAILS: NOTHING IS RULED. The words below are what it would have said")
    for w in RULED:
        g = d["gaps"]["plain"][w]["new"]
        lines.append(f"  {w}: {T(g['contrastive'])} against {T(g['autoencoder'])}; gap {G3(g['gap'])}; ranges {'apart' if g['apart'] else 'overlap'}; lower ceiling {g['lower ceiling']:.3f}: {word(g)}")
    lines.append("\nDESCRIBED FROM HERE ON. Median over pairs of runs or over runs (lowest to highest); [95% interval over people]\n\nThe same gap elsewhere")
    lines += [f"  {v}, {w}, {m}: {T(g['contrastive'])} against {T(g['autoencoder'])}; {G3(g['gap'])}, ranges {'apart' if g['apart'] else 'overlap'}: {word(g).lower()}" for v, x in d["gaps"].items() for w, y in x.items() for m, g in y.items()]
    for variant, x in d["split"].items():
        lines.append(f"\n{ {'plain': 'THE CODES AS THEY ARE', 'labels': 'ACQUISITION LABELS REMOVED', 'images': 'LABELS AND IMAGE STATISTICS REMOVED'}[variant]}")
        for kind, o in x.items():
            lines.append(f"  {kind} {O.NAMES[kind]}" + (f"; the settings predict {d['removed'][f'{kind} {variant}']:.3f} of the new people's code variance" if variant != "plain" else ""))
            lines += show(o)
    lines.append(f"\nTHE BRAIN MEASURES ({len(d['measures'])}, {d['read people'][1]} new people): R2 from the 20 components (Y), the shared part, the left-over part, and both parts")
    lines += [f"  {kind} {x:8s} {T(v['both'])}; T1 {v['T1'][0]:.3f}, FLAIR {v['FLAIR'][0]:.3f}; lesion volume (ST128SV) on FLAIR {v['ST128SV on FLAIR'][0]:.3f}" for kind, r in d["read"].items() for x, v in r.items()]
    text = "\n".join(lines) + "\n"
    if out:
        Path(out).write_text(text)
    print(text, end="", flush=True)


# --- the synthetic check (this PC) -----------------------------------------------------------------------------------


def synthetic_cmd(a):
    with np.load(S.SYN_STYLE if S.SYN_STYLE.exists() else Path(a.root) / "stage123/style_bank_causal_nofield_fixedpos_1000.npz") as d:
        style = [d["t1"].astype(np.float64), d["flair"].astype(np.float64)]
    out = {}
    for width in ("10", "16"):
        codes, z, _, _ = S.load_synthetic(width, a.root)
        n = len(z)
        folds = S.fold_list(n)
        predicts = lambda x, t: by_variance(*tables(t, folded(x, t, folds)[2]))
        o = out[width] = {}
        for side in "CA":
            mine = {j: c for j, c in codes.items() if S.side_of(j) == side}
            got, parts = split(mine, n, ("all",))
            o[side] = {"plain": summed(got, tuple(mine), ("all",))[0]}
            held = {p: {x: [] for x in ("content", "own style", "other style")} for p in "YSR"}
            for j in mine:
                per = {p: [] for p in "YSR"}
                for v in (0, 1):
                    for p, t in zip("YSR", parts["all", j, v]):
                        per[p].append([predicts(z, t), predicts(style[v], t), predicts(style[1 - v], t)])
                for p in "YSR":
                    for q, x in enumerate(held[p]):
                        held[p][x].append(np.mean(per[p], axis=0)[q])
            o[side]["holds"] = h = {p: {x: O.spread(v) for x, v in y.items()} for p, y in held.items()}
            judged = h["Y"]["own style"][0] >= 0.05
            o[side]["judged"], o[side]["passes"] = judged, bool(h["S"]["content"][0] >= 0.8 and h["S"]["own style"][0] <= 0.1 and (not judged or h["R"]["own style"][0] > h["R"]["content"][0]))
            bare = {j: np.stack([c[v] - folded(style[v], c[v], folds)[2] for v in (0, 1)]) for j, c in mine.items()}
            o[side]["style removed"] = summed(split(bare, n, ("all",))[0], tuple(bare), ("all",))[0]
            print(f"\nSYNTHETIC, {width} units, {'contrastive' if side == 'C' else 'autoencoder'}, {len(mine)} runs", flush=True)
            for p, name in (("Y", "the components"), ("S", "the shared part"), ("R", "the left-over part")):
                print(f"  {name}: true content predicts {T(h[p]['content'])}, the scan's own true style {T(h[p]['own style'])}, the other scan's {T(h[p]['other style'])}")
            print(f"  (a) {'PASSES' if o[side]['passes'] else 'FAILS'}" + ("" if judged else " (left-over part not judged: the code holds little style)"))
            for x in ("plain", "style removed"):
                print(f"  {x}", *show(o[side][x]), sep="\n")
    Path(a.out).write_text(json.dumps(out))
    print("SYNTHETIC DONE", flush=True)


def listed():
    return [("split", k, v) for v in VARIANTS for k in ("R6", "P6", *(k for k in KINDS if k not in ("R6", "P6")))] + [("read", k, "-") for k in READ]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    new = lambda name, *flags: [(q := sub.add_parser(name)), [q.add_argument(f, required=f.startswith("--") or None) if f.startswith("--") else q.add_argument(f) for f in flags]][0]
    new("list"), new("files", "--adni"), new("split", "out", "--kind", "--variant", "--adni", "--design"), new("join", "out", "--parts")
    new("design", "out", "--adni", "--manifest", "--anchors", "--bank2").add_argument("--jobs", type=int, default=12)
    new("read", "out", "--kind", "--measures", "--adni", "--bank2", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma", "--mmse", "--tables146", "--tables173", "--ashs")
    new("rule", "result", "--before").add_argument("--out")
    new("synthetic", "out").add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    a = p.parse_args()
    {"list": lambda a: print("\n".join(" ".join(x) for x in listed())), "files": files_cmd, "design": design_cmd, "split": split_cmd, "read": read_cmd, "join": join,
     "rule": lambda a: rule(a.result, a.before, a.out), "synthetic": synthetic_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
