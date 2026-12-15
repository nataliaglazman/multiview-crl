"""Stage 212 (rules in causal/stage212/NOTES.md, written 14 Dec 19:51 before any code or result): on ADNI, do parcels
learned from the T1 scans themselves (Ward clustering of the domain's voxels by how they rise and fall together across
the training subjects; no labels, no warps) read the medial temporal and deep grey own parts better than grid boxes
(k-means on coordinates) of the same number, and as well as the anatomical masks (R212)?

Each parcel's T1 voxels give 64 components (stage 156's pcs), read by stage 156's readout. The readout is computed for
all targets at once (fast_reads: the same folds, grid, kernels and Cholesky solves as crop_gate.kernel_r2, which the job
runs beside it as a check). A family's read takes, in each fold, the parcel that scores best on the training folds
alone (its inner grid search's best mean R2) and lets it predict the held-out fold.

Reused unchanged: stage 156's region_adni (load_work, column_groups, unique_parts, pcs, geometric, bank_index,
weighted) and crop_gate (GRID, standardized, kernel_r2), stage 179's score179 (subjects_156).

    python score212.py OUT.json --work WORK --bank BANK --crops CROPS_ANAT.npz --cached156 SCORE156.json
        --cached200 SCORE200.json [--exports156 ... --freesurfer ...] [--jobs 16] [--parcels-out NPZ]
        [--subjects-from-bank]
    python score212.py rules OUT.json [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

RULE_GROUPS = ("MTL", "DGM")
READ_GROUPS = ("VENT", "MTL", "DGM")  # the rule's groups and the check's
KINDS = ("raw", "unique")
ANAT = (("MT", "MTL"), ("DG", "DGM"))  # the mask bar: anatomical crop, its own group
FAST_CHECK = ("MT", "DG", "V")  # crops on which the fast readout is checked against kernel_r2, column by column
SIZES = (64, 128, 256)
FAMILIES = ("GEO", "WARD")
TISSUE = "TIS64"  # described: GEO64 split by the training mean's three intensity classes
GAIN = 0.02  # learned parcels beat boxes: at least this much more, paired interval above zero
REACH = 0.02  # they reach the mask: at least the mask's read minus this
FAST_TOL = 1e-3
PARITY_TOL = 0.005  # the masks' reads against stage 156's score.json
STAGE200_TOL = 0.002  # GEO64's reads against stage 200's score.json
VENT_RAW_CHECK = 0.50
MIN_VOXELS = 256
SEED = 212  # the null's shuffle, the tissue classes, the resamples
RESAMPLES = 1000
OUTER, INNER = 5, 3  # crop_gate.kernel_r2: KFold(5, shuffle, seed 0) around GridSearchCV(cv=3)
SPLITS = ("train", "val", "test")


def set_names():
    return [f"{fam}{k}" for fam in FAMILIES for k in SIZES] + [TISSUE]


def family_of(set_name):
    return next((fam for fam in FAMILIES if set_name.startswith(fam)), None)


# --- the readout ------------------------------------------------------------------------------------------------------


def solve_pos(k, y, alpha):
    """KernelRidge's _solve_cholesky_kernel for one alpha and several targets: (K + alpha I)^-1 y."""
    from scipy import linalg

    k = k.copy()
    k.flat[:: len(k) + 1] += alpha
    try:
        return linalg.solve(k, y, assume_a="pos", overwrite_a=False)
    except np.linalg.LinAlgError:
        return linalg.lstsq(k, y)[0]


def fast_reads(features, targets, seed=0):
    """crop_gate.kernel_r2 for every column of `targets` at once: (standardized targets, out-of-fold predictions,
    inner best mean R2 per outer fold and column). Each column keeps its own grid choice, as kernel_r2 run column by
    column; ties go to the first candidate in ParameterGrid's order (alpha outer, gamma inner), as GridSearchCV."""
    from sklearn.metrics.pairwise import rbf_kernel
    from sklearn.model_selection import KFold

    import crop_gate as G

    x = G.standardized(features)
    t = np.column_stack([G.standardized(targets[:, j].reshape(-1, 1))[:, 0] for j in range(targets.shape[1])])
    alphas, gammas = list(G.GRID["alpha"]), list(G.GRID["gamma"])
    m = t.shape[1]
    pred = np.zeros_like(t)
    inner = np.zeros((OUTER, m))
    for f, (tr, te) in enumerate(KFold(OUTER, shuffle=True, random_state=seed).split(x)):
        xt, tt = x[tr], t[tr]
        scores = np.zeros((INNER, len(alphas), len(gammas), m))
        for i, (itr, ite) in enumerate(KFold(INNER).split(xt)):
            y = tt[ite]
            total = ((y - y.mean(0)) ** 2).sum(0)
            for gi, g in enumerate(gammas):
                k = rbf_kernel(xt[itr], gamma=g)
                kte = rbf_kernel(xt[ite], xt[itr], gamma=g)
                for ai, a in enumerate(alphas):
                    p = kte @ solve_pos(k, tt[itr], a)
                    scores[i, ai, gi] = 1 - ((y - p) ** 2).sum(0) / total
        flat = scores.mean(0).reshape(len(alphas) * len(gammas), m)
        best = flat.argmax(0)
        inner[f] = flat[best, np.arange(m)]
        for b in np.unique(best):
            cols = np.flatnonzero(best == b)
            a, g = alphas[b // len(gammas)], gammas[b % len(gammas)]
            dual = solve_pos(rbf_kernel(xt, gamma=g), tt[:, cols], a)
            pred[np.ix_(te, cols)] = rbf_kernel(x[te], xt, gamma=g) @ dual
    return t, pred, inner


def r2(t, p, idx=None):
    if idx is not None:
        t, p = t[idx], p[idx]
    return float(1 - np.mean((t - p) ** 2) / t.var())


def read_of(t, p, ms, w, idx=None):
    """A group's read, as read_crop: per-column R2 of p[:, ms], weighted by the columns' variances w."""
    import region_adni as R

    vals = [r2(t[:, j], p[:, j], idx) for j in ms]
    return R.weighted(vals, w) if len(ms) > 1 else vals[0]


def reads_of(t, p, cols):
    return {kind: {g: read_of(t, p, *cols[(kind, g)]) for g in READ_GROUPS} for kind in KINDS}


def read_parcel(name, train, rows, targets, perm=None):
    """One parcel: its 64 components, every target read, and (with `perm`) the same with the subjects shuffled."""
    import region_adni as R

    f = R.pcs(train, rows)
    out = {"name": name, "finite": bool(np.isfinite(f).all())}
    if not out["finite"]:
        return out
    _, out["pred"], out["inner"] = fast_reads(f, targets)
    if perm is not None:
        _, out["null_pred"], out["null_inner"] = fast_reads(f[perm], targets)
    return out


def folds_of(n, seed=0):
    from sklearn.model_selection import KFold

    return [te for _, te in KFold(OUTER, shuffle=True, random_state=seed).split(np.zeros((n, 1)))]


def chosen(names, preds, inners, folds, ms, w):
    """In each fold, the parcel with the best training-fold score (its inner best mean R2, columns weighted as the
    read) predicts the held-out fold: (predictions, filled in columns ms; the parcel chosen in each fold)."""
    import region_adni as R

    n = len(preds[names[0]])
    p = np.zeros((n, preds[names[0]].shape[1]))
    picks = []
    for f, te in enumerate(folds):
        scores = [R.weighted(inners[c][f, ms], w) if len(ms) > 1 else inners[c][f, ms[0]] for c in names]
        c = names[int(np.argmax(scores))]
        picks.append(c)
        p[np.ix_(te, ms)] = preds[c][np.ix_(te, ms)]
    return p, picks


def interval(fn, n):
    rng = np.random.default_rng(SEED)
    draws = [fn(rng.integers(0, n, n)) for _ in range(RESAMPLES)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


# --- the parcels --------------------------------------------------------------------------------------------------------


def cut(children, n_leaves, k):
    """The k clusters left after the tree's first n_leaves - k merges (the same as scikit-learn's cut, which undoes
    the last k - 1), numbered by their first voxel."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    merges = n_leaves - k
    nodes = 2 * n_leaves - 1
    parent = n_leaves + np.repeat(np.arange(merges), 2)
    child = np.asarray(children[:merges]).ravel()
    graph = coo_matrix((np.ones(len(child)), (child, parent)), shape=(nodes, nodes))
    _, comp = connected_components(graph, directed=False)
    _, first = np.unique(comp[:n_leaves], return_index=True)
    order = np.argsort(first)
    relabel = np.empty(len(first), np.int64)
    relabel[order] = np.arange(len(first))
    _, inverse = np.unique(comp[:n_leaves], return_inverse=True)
    return relabel[inverse]


def ward_parcels(train_dom, domain, sizes=SIZES):
    """Ward clustering of the domain's voxels, each described by its T1 values over the training subjects (centred and
    scaled per voxel), joined only to neighbouring voxels (6-connectivity); one tree, cut at each size:
    {k: labels on the grid, -1 outside the domain}."""
    from sklearn.cluster import ward_tree
    from sklearn.feature_extraction.image import grid_to_graph

    x = np.array(np.asarray(train_dom).T, np.float64, order="C")
    x -= x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True)
    x /= np.where(sd > 0, sd, 1.0)
    children, components, n_leaves, _ = ward_tree(x, connectivity=grid_to_graph(*domain.shape, mask=domain))
    del x
    out = {}
    for k in sizes:
        lab = np.full(domain.shape, -1, np.int16)
        lab[domain] = cut(children, n_leaves, k)
        out[k] = lab
    return out, int(components)


def tissue_parcels(mean_dom, domain, boxes):
    """Each box split by the training mean's three intensity classes (k-means on its values in the domain; 0 dark,
    1 middle, 2 bright): labels box * 3 + class, -1 outside the domain."""
    from sklearn.cluster import KMeans

    km = KMeans(3, n_init=10, random_state=SEED).fit(mean_dom.reshape(-1, 1))
    rank = np.empty(3, np.int64)
    rank[np.argsort(km.cluster_centers_[:, 0])] = np.arange(3)
    cls = rank[km.labels_]
    lab = np.full(domain.shape, -1, np.int16)
    lab[domain] = boxes[domain].astype(np.int64) * 3 + cls
    return lab, [float(c) for c in np.sort(km.cluster_centers_[:, 0])]


def parcel_names(set_name, labels):
    if set_name == TISSUE:
        return {f"{set_name}_{v // 3:02d}{'dmb'[v % 3]}": v for v in np.unique(labels[labels >= 0])}
    return {f"{set_name}_{v:03d}" if labels.max() >= 100 else f"{set_name}_{v:02d}": v
            for v in np.unique(labels[labels >= 0])}


def overlap(mask, crops):
    """How much of each anatomical crop a parcel holds (share of the crop) and how much of the parcel it is."""
    v = int(mask.sum())
    return {c: {"of_crop": float((mask & m).sum() / m.sum()), "of_parcel": float((mask & m).sum() / v)}
            for c, m in crops.items()}


# --- the job ------------------------------------------------------------------------------------------------------------


def domain_voxels(bank, domain, chunk=64):
    """Per split, every subject's T1 values inside the domain (float32, voxels in C order, as crop_voxels takes them)."""
    out = {}
    for split in SPLITS:
        arr = np.load(Path(bank) / f"{split}_t1.npy", mmap_mode="r")
        out[split] = np.concatenate([np.asarray(arr[s:s + chunk], np.float32)[:, domain]
                                     for s in range(0, len(arr), chunk)])
    return out


def score(out, a):
    from joblib import Parallel, delayed

    import crop_gate as G
    import region_adni as R
    import score179 as S

    report = {"stage": 212, "part": "adni"}

    def save():
        Path(out).write_text(json.dumps(report, indent=1) + "\n")

    def stop(reason):
        report["stopped"] = reason
        save()
        raise SystemExit(f"stage 212 stops: {reason}")

    work = Path(a.work)
    z, _, ff, _ = R.load_work(work)
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only: every bank subject, in split order
        subjects = np.array(list(R.bank_index(a.bank)))
        z_re = z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    n = len(subjects)
    report["subjects"] = int(n)
    print(f"subjects: {n}, stage 156's targets rebuilt exactly", flush=True)
    unique = R.unique_parts(z, groups, a.jobs)

    targets, cols = [], {}
    for kind, src in (("raw", z), ("unique", unique)):
        for g in READ_GROUPS:
            ms = list(range(len(targets), len(targets) + len(groups[g])))
            targets += [src[:, j] for j in groups[g]]
            cols[(kind, g)] = (ms, src[:, groups[g]].var(0))
    targets = np.column_stack(targets)
    t = np.column_stack([G.standardized(targets[:, j].reshape(-1, 1))[:, 0] for j in range(targets.shape[1])])
    folds = folds_of(n)

    # check: the fast readout is kernel_r2, column by column, on stage 156's anatomical T1 components
    jobs = [(c, j) for c in FAST_CHECK for j in range(targets.shape[1])]
    slow = Parallel(n_jobs=a.jobs, backend="loky")(delayed(G.kernel_r2)(ff[f"{c}_T1"], targets[:, j]) for c, j in jobs)
    fast = {c: fast_reads(ff[f"{c}_T1"], targets) for c in FAST_CHECK}
    diffs = [abs(s - r2(fast[c][0][:, j], fast[c][1][:, j])) for (c, j), s in zip(jobs, slow)]
    worst = int(np.argmax(diffs))
    report["fast_check"] = {"columns": len(diffs), "max_diff": float(diffs[worst]),
                            "worst": f"{jobs[worst][0]} column {jobs[worst][1]}"}
    if diffs[worst] > FAST_TOL:
        stop(f"the fast readout differs from kernel_r2 by {diffs[worst]:.4f} ({report['fast_check']['worst']})")
    cached = json.loads(Path(a.cached156).read_text())["sets"]["ANAT"]["step_a"]["regions"]
    mask = {}
    for c, g in ANAT:
        now = read_of(t, fast[c][1], *cols[("unique", g)])
        then = cached[c]["T1"]["unique"][g]
        mask[g] = {"crop": c, "read": now, "stage156": then}
        if abs(now - then) > PARITY_TOL:
            stop(f"stage 156's {c}-{g} T1 read does not recompute: {now:.4f} against {then:.4f}")
    report["mask"] = mask
    save()
    print(f"the fast readout equals kernel_r2 on {len(diffs)} columns (largest difference {diffs[worst]:.1e}); the "
          "masks' reads recompute: " + ", ".join(f"{m['crop']}-{g} {m['read']:.4f}" for g, m in mask.items()),
          flush=True)

    parcels = dict(np.load(work / "parcels.npz"))
    domain = parcels["domain"].astype(bool)
    if not np.array_equal(R.geometric(domain, 16), parcels["GEO16"]):
        stop("geometric(domain, 16) does not reproduce stage 156's GEO16 parcels")
    dom = domain_voxels(a.bank, domain)
    where = R.bank_index(a.bank)
    rows = np.stack([dom[where[s][0]][where[s][1]] for s in subjects])
    train = dom["train"]
    del dom
    print(f"voxels: {domain.sum()} in the domain; {len(train)} training subjects; GEO16 reproduces stage 156's",
          flush=True)

    labels = {f"GEO{k}": R.geometric(domain, k) for k in SIZES}
    ward, components = ward_parcels(train, domain)
    for k in SIZES:
        if sorted(np.unique(ward[k][domain])) != list(range(k)) or (ward[k][~domain] != -1).any():
            stop(f"the Ward cut at {k} does not give {k} parcels covering the domain")
        labels[f"WARD{k}"] = ward[k]
    labels[TISSUE], centres = tissue_parcels(train.mean(0), domain, labels["GEO64"])
    report["ward"] = {"domain_components": components, "voxel_description": f"T1 of {len(train)} training subjects"}
    report["tissue_centres"] = centres
    if a.parcels_out:
        np.savez_compressed(a.parcels_out, domain=domain, **labels)
    print("parcels: GEO and WARD at " + ", ".join(map(str, SIZES)) + f"; {TISSUE}", flush=True)

    flat = {s: lab[domain] for s, lab in labels.items()}
    names, sizes, skipped = {}, {}, {}
    for s in set_names():
        named = parcel_names(s, labels[s])
        counts = {c: int((flat[s] == v).sum()) for c, v in named.items()}
        names[s] = [c for c in named if counts[c] >= MIN_VOXELS]
        skipped[s] = {c: v for c, v in counts.items() if v < MIN_VOXELS}
        sizes[s] = {c: counts[c] for c in names[s]}
    report["sizes"] = {s: {"parcels": len(v), "min": min(v.values()), "median": float(np.median(list(v.values()))),
                           "max": max(v.values())} for s, v in sizes.items()}
    report["skipped"] = skipped
    perm = np.random.default_rng(SEED).permutation(n)
    tasks = [(s, c, np.flatnonzero(flat[s] == v)) for s in set_names() for c, v in parcel_names(s, labels[s]).items()
             if c in sizes[s]]
    print(f"reading {len(tasks)} parcels", flush=True)
    res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(  # each task's voxels pickled, not memmapped
        delayed(read_parcel)(c, train[:, idx], rows[:, idx], targets, perm if family_of(s) == "WARD" else None)
        for s, c, idx in tasks)
    bad = [r["name"] for r in res if not r["finite"]]
    if bad:
        stop(f"a parcel's components are not finite: {bad[:5]}")
    preds = {r["name"]: r["pred"] for r in res}
    inners = {r["name"]: r["inner"] for r in res}
    null_preds = {r["name"]: r["null_pred"] for r in res if "null_pred" in r}
    null_inners = {r["name"]: r["null_inner"] for r in res if "null_pred" in r}
    del res
    print("every parcel read", flush=True)

    sets = {}
    for s in set_names():
        reads = {c: {"voxels": sizes[s][c], **reads_of(t, preds[c], cols)} for c in names[s]}
        best = {kind: {g: max(([c, reads[c][kind][g]] for c in names[s]), key=lambda x: x[1]) for g in READ_GROUPS}
                for kind in KINDS}
        ch = {}
        for kind in KINDS:
            ch[kind] = {}
            for g in READ_GROUPS:
                p, picks = chosen(names[s], preds, inners, folds, *cols[(kind, g)])
                ch[kind][g] = {"read": read_of(t, p, *cols[(kind, g)]), "picks": picks}
        sets[s] = {"reads": reads, "best": best, "chosen": ch}
    report["sets"] = sets

    stage200 = json.loads(Path(a.cached200).read_text())["t1"]["GEO64"]
    worst200 = max(((c, kind, g, abs(sets["GEO64"]["reads"][c][kind][g] - stage200[c][kind][g]))
                    for c in names["GEO64"] for kind in KINDS for g in READ_GROUPS), key=lambda x: x[3])
    report["stage200_check"] = {"parcels": len(names["GEO64"]), "max_diff": worst200[3],
                                "worst": f"{worst200[0]} {worst200[1]} {worst200[2]}"}
    if set(names["GEO64"]) != set(stage200) or worst200[3] > STAGE200_TOL:
        save()
        stop(f"GEO64 does not reproduce stage 200's T1 reads (largest difference {worst200[3]:.4f}, "
             f"{report['stage200_check']['worst']}; {len(names['GEO64'])} parcels against {len(stage200)})")
    print(f"GEO64 reproduces stage 200's T1 reads (largest difference {worst200[3]:.1e})", flush=True)

    crops = {c: m.astype(bool) for c, m in np.load(a.crops).items() if c in FAST_CHECK}
    family_names = {fam: [c for s in set_names() if family_of(s) == fam for c in names[s]] for fam in FAMILIES}
    fams, fam_preds = {}, {}
    for fam in FAMILIES:
        fams[fam] = {}
        for kind in KINDS:
            fams[fam][kind] = {}
            for g in READ_GROUPS:
                ms, w = cols[(kind, g)]
                p, picks = chosen(family_names[fam], preds, inners, folds, ms, w)
                fam_preds[(fam, kind, g)] = p
                entry = {"read": read_of(t, p, ms, w), "picks": picks}
                entry["picks_described"] = [
                    {"parcel": c, "voxels": sizes[c.rsplit("_", 1)[0]][c],
                     "overlap": overlap(labels[c.rsplit("_", 1)[0]] == parcel_names(c.rsplit("_", 1)[0],
                                        labels[c.rsplit("_", 1)[0]])[c], crops)} for c in picks]
                if kind == "unique" and g in RULE_GROUPS:
                    entry["interval"] = interval(lambda idx: read_of(t, p, ms, w, idx), n)
                fams[fam][kind][g] = entry
    report["families"] = fams
    null = {}
    for kind in KINDS:
        null[kind] = {}
        for g in READ_GROUPS:
            p, picks = chosen(family_names["WARD"], null_preds, null_inners, folds, *cols[(kind, g)])
            null[kind][g] = {"read": read_of(t, p, *cols[(kind, g)]), "picks": picks}
    report["null"] = null
    report["best_described"] = {
        s: {g: {"parcel": sets[s]["best"]["unique"][g][0],
                "overlap": overlap(labels[s] == parcel_names(s, labels[s])[sets[s]["best"]["unique"][g][0]], crops)}
            for g in RULE_GROUPS} for s in set_names()}

    vent = fams["WARD"]["raw"]["VENT"]["read"]
    report["vent_check"] = {"ward_raw_vent": vent, "need": VENT_RAW_CHECK}
    if vent < VENT_RAW_CHECK:
        stop(f"WARD's chosen parcels read VENT's raw measures at {vent:.3f}, under {VENT_RAW_CHECK}")

    diffs = {}
    for g in RULE_GROUPS:
        ms, w = cols[("unique", g)]
        pw, pg = fam_preds[("WARD", "unique", g)], fam_preds[("GEO", "unique", g)]
        pm = fast[mask[g]["crop"]][1]
        diffs[g] = {
            "ward_minus_geo": fams["WARD"]["unique"][g]["read"] - fams["GEO"]["unique"][g]["read"],
            "interval": interval(lambda idx: read_of(t, pw, ms, w, idx) - read_of(t, pg, ms, w, idx), n),
            "ward_minus_mask": fams["WARD"]["unique"][g]["read"] - mask[g]["read"],
            "interval_mask": interval(lambda idx: read_of(t, pw, ms, w, idx) - read_of(t, pm, ms, w, idx), n)}
    report["differences"] = diffs
    report["r212"] = verdicts({g: {"WARD": fams["WARD"]["unique"][g]["read"], "GEO": fams["GEO"]["unique"][g]["read"],
                                   "interval": diffs[g]["interval"]} for g in RULE_GROUPS},
                              {g: mask[g]["stage156"] for g in RULE_GROUPS})
    save()
    print(f"R212: {report['r212']['verdict']}", flush=True)


def verdicts(fam, bar):
    """R212 per group: learned parcels (WARD) against boxes (GEO), and against the mask's T1 read (stage 156's)."""
    out = {}
    for g in RULE_GROUPS:
        w, geo = fam[g]["WARD"], fam[g]["GEO"]
        lo, hi = fam[g]["interval"]
        need = bar[g] - REACH
        beats = w - geo >= GAIN and lo > 0
        worse = geo - w >= GAIN and hi < 0
        reach, geo_reach = w >= need, geo >= need
        if beats:
            v = "learned parcels beat boxes and reach the mask" if reach else "beat boxes, short of the mask"
        elif worse:
            v = "worse than boxes"
        else:
            v = "no better than boxes" + (" (both reach the mask)" if reach and geo_reach else "")
        out[g] = {"ward": w, "geo": geo, "gain": w - geo, "interval": [lo, hi], "need": need, "beats": bool(beats),
                  "reaches": bool(reach), "geo_reaches": bool(geo_reach), "verdict": v}
    return {"groups": out, "verdict": "; ".join(f"{g}: {out[g]['verdict']}" for g in RULE_GROUPS)}


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 212: stopped: {rep['stopped']}\n"
    else:
        sets, fams = rep["sets"], rep["families"]
        lines = [f"== Stage 212, ADNI: T1 intensities through learned parcels (Ward, by co-variation over training "
                 f"subjects) and grid boxes (k-means on coordinates); {rep['subjects']} subjects",
                 f"-- checks: subjects rebuilt; GEO16 reproduces stage 156's; fast readout = kernel_r2 on "
                 f"{rep['fast_check']['columns']} columns (largest difference {rep['fast_check']['max_diff']:.1e}); "
                 f"GEO64 = stage 200 (largest difference {rep['stage200_check']['max_diff']:.1e}); WARD's VENT raw "
                 f"{rep['vent_check']['ward_raw_vent']:.2f} (need {rep['vent_check']['need']:.2f})",
                 "-- parcel sizes (voxels): " + "; ".join(
                     f"{s} {v['parcels']} parcels, {v['min']}-{v['max']} (median {v['median']:.0f})"
                     for s, v in rep["sizes"].items())]
        skipped = {s: len(v) for s, v in rep["skipped"].items() if v}
        if skipped:
            lines.append("-- not read (under 256 voxels): " + ", ".join(f"{s} {k}" for s, k in skipped.items()))
        for kind in ("unique", "raw"):
            lines.append(f"-- {kind}: chosen on training folds | plain best parcel")
            lines.append(f"   {'set':10s}" + "".join(f"{g:>16s}" for g in READ_GROUPS))
            for s, v in sets.items():
                lines.append(f"   {s:10s}" + "".join(
                    f"{v['chosen'][kind][g]['read']:+8.3f}|{v['best'][kind][g][1]:+.3f}" for g in READ_GROUPS))
            for fam in FAMILIES:
                lines.append(f"   {fam + ' all':10s}" + "".join(
                    f"{fams[fam][kind][g]['read']:+8.3f}|{'':6s}" for g in READ_GROUPS))
            lines.append(f"   {'WARD null':10s}" + "".join(
                f"{rep['null'][kind][g]['read']:+8.3f}|{'':6s}" for g in READ_GROUPS))
        for g in RULE_GROUPS:
            m = rep["mask"][g]
            lines.append(f"-- mask {m['crop']}-{g}: {m['read']:+.3f} (stage 156 {m['stage156']:+.3f})")
            for fam in FAMILIES:
                f = fams[fam]["unique"][g]
                lo, hi = f["interval"]
                lines.append(f"   {fam} chose " + ", ".join(
                    f"{d['parcel']} ({d['voxels']} vox; MT {d['overlap']['MT']['of_crop']:.0%}, DG "
                    f"{d['overlap']['DG']['of_crop']:.0%}, V {d['overlap']['V']['of_crop']:.0%} of crop)"
                    for d in f["picks_described"]) + f"; read {f['read']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            d = rep["differences"][g]
            lines.append(f"   WARD - GEO {d['ward_minus_geo']:+.3f} [{d['interval'][0]:+.3f}, {d['interval'][1]:+.3f}]"
                         f"; WARD - mask {d['ward_minus_mask']:+.3f} [{d['interval_mask'][0]:+.3f}, "
                         f"{d['interval_mask'][1]:+.3f}]")
        for g, r in rep["r212"]["groups"].items():
            lines.append(f"rule R212 {g}: WARD {r['ward']:+.3f}, GEO {r['geo']:+.3f}, gain {r['gain']:+.3f} "
                         f"[{r['interval'][0]:+.3f}, {r['interval'][1]:+.3f}] (beats boxes: at least +{GAIN:.2f}, "
                         f"interval above zero); mask - {REACH:.2f} = {r['need']:.3f} -> {r['verdict']}")
        lines.append(f"rule R212: {rep['r212']['verdict']}")
        text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("out")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        rules(a.out, a.summary)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--work", required=True)
    p.add_argument("--bank", required=True)
    p.add_argument("--crops", required=True)
    p.add_argument("--cached156", required=True)
    p.add_argument("--cached200", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--parcels-out")
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
