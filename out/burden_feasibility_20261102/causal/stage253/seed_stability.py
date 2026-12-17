"""Stage 184 (rules in causal/stage184/NOTES.md, written before any of this stage's results): cross-seed stability,
autoencoder against contrastive. Does each objective learn the same code from every training seed?

    python seed_stability.py simulate OUT.json [--reps N]                       # PC: simulated codes only
    python seed_stability.py synthetic OUT.json                                 # PC: the synthetic bank's bundles
    python seed_stability.py adni OUT.json --adni DIR                           # cluster, CPU: aggregates only
    python seed_stability.py rules --sim SIM.json --synthetic SYN.json [--adni ADNI.json] [--summary TXT]   # PC

The agreement a(j | i): seed i's code (one view) predicts seed j's code (the same view) on subjects the readout was not
fitted on (five folds, cross-fitted over all subjects, as stage 181). The target's units are standardized on the
fitting rows; the score whitens the target on the scored rows, so every direction of seed j's code counts once and
the way a network scales or mixes its units does not matter:

    a = 1 - trace(C_y^-1 C_r) / k        (C_y: the target's covariance, C_r: the residuals' second moment, k units)

which is the mean of panel_check.explained's diagonal. Also kept: its spectrum (the last value is the least-reproduced
direction) and P, stage 141's share pooled over the standardized units (no whitening). Readouts: K', stage 177's
ridge-first kernel as stage 181 vectorized it (copied here; a test checks it against stage 181's), and its ridge
stage alone ("linear"). Views are read separately and averaged. Everything written is an aggregate over subjects.
"""

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VIEWS = ("T1", "FLAIR")
READOUTS = ("linear", "kernel")
GAMMAS = (0.25, 0.5, 1.0)  # pool_check's: the RBF's gamma times 1 / the code's width, on standardized codes
ALPHAS = (0.01, 0.1, 1.0)
RIDGE_ALPHAS = np.logspace(-3, 3, 13)  # adni_anchors'
FOLDS, FOLD_SEED = 5, 141  # stage 141's and 181's folds
BOOT, BOOT_SEED = 1000, 184
RIDGE_ONLY = ("linear",)


# --- the readout (stage 181's K', copied) --------------------------------------------------------------------------


def standardize(fit, other):
    mean, sd = fit.mean(0), fit.std(0) + 1e-12
    return (fit - mean) / sd, (other - mean) / sd


def rbf(a, b, gamma):
    sq = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
    return np.exp(-gamma * np.maximum(sq, 0.0))


def predict(x_fit, x_held, y_fit, readouts=READOUTS):
    """{readout: predictions of y on the held rows}. "linear": ridge (a penalty per target column by leave-one-out) on
    x standardized on the fitting rows; "kernel": K', that ridge, then RBF kernel ridge on its residual with each
    column's (gamma, alpha) chosen by leave-one-out (the first minimum wins), as stage 181's kprime_columns."""
    from sklearn.linear_model import RidgeCV

    xs_fit, xs_held = standardize(x_fit, x_held)
    first = RidgeCV(alphas=RIDGE_ALPHAS, alpha_per_target=True).fit(xs_fit, y_fit)
    lin = np.asarray(first.predict(xs_held)).reshape(len(x_held), y_fit.shape[1])
    out = {"linear": lin}
    if "kernel" not in readouts:
        return out
    resid = y_fit - np.asarray(first.predict(xs_fit)).reshape(y_fit.shape)
    width = xs_fit.shape[1]
    settings, errs, kernels = [], [], {}
    for g in GAMMAS:
        lam, vec = np.linalg.eigh(rbf(xs_fit, xs_fit, g / width))
        lam = np.maximum(lam, 0.0)
        kernels[g] = (lam, vec)
        proj, sq = vec.T @ resid, vec**2
        for a in ALPHAS:
            shrink = lam / (lam + a)
            loo = (resid - vec @ (shrink[:, None] * proj)) / (1 - sq @ shrink)[:, None]
            settings.append((g, a))
            errs.append((loo**2).sum(0))
    best = np.argmin(np.array(errs), axis=0)
    ker = lin.copy()
    for i in np.unique(best):
        cols = np.where(best == i)[0]
        g, a = settings[i]
        lam, vec = kernels[g]
        beta = vec @ ((vec.T @ resid[:, cols]) / (lam + a)[:, None])
        ker[:, cols] += rbf(xs_held, xs_fit, g / width) @ beta
    out["kernel"] = ker
    return out


def fold_list(n, k=FOLDS, seed=FOLD_SEED):
    return np.array_split(np.random.default_rng(seed).permutation(n), k)


def counts_of(n, boot=BOOT, seed=BOOT_SEED):
    idx = np.random.default_rng(seed).integers(0, n, (boot, n))
    return np.stack([np.bincount(row, minlength=n) for row in idx]).astype(np.float64)


def cross_fit(x, targets, folds, readouts=READOUTS):
    """Every row of every target predicted from x by readouts fitted on the other folds (x and each target standardized
    on the fitting rows; one kernel per fold serves every target): [(target as scored, {readout: predictions})]."""
    n = len(x)
    widths = [t.shape[1] for t in targets]
    edges = np.cumsum([0] + widths)
    ys = np.zeros((n, edges[-1]))
    pred = {ro: np.zeros((n, edges[-1])) for ro in readouts}
    for held in folds:
        fit = np.setdiff1d(np.arange(n), held)
        y_fit, y_held = zip(*(standardize(t[fit], t[held]) for t in targets))
        p = predict(x[fit], x[held], np.hstack(y_fit), readouts)
        ys[held] = np.hstack(y_held)
        for ro in readouts:
            pred[ro][held] = p[ro]
    return [(ys[:, a:b], {ro: pred[ro][:, a:b] for ro in readouts}) for a, b in zip(edges[:-1], edges[1:])]


# --- the statistics ------------------------------------------------------------------------------------------------


def inverse_root(m, floor=1e-9):
    w, v = np.linalg.eigh((m + m.T) / 2)
    return (v / np.sqrt(np.maximum(w, floor))) @ v.T


def scores(y, p):
    """a (every whitened direction of y once), the spectrum of panel_check.explained (best first) and P (pooled over
    y's standardized units, stage 141's)."""
    centred = y - y.mean(0)
    whiten = inverse_root(centred.T @ centred / len(y))
    resid = y - p
    e = np.eye(y.shape[1]) - whiten @ (resid.T @ resid / len(y)) @ whiten
    spectrum = np.sort(np.linalg.eigvalsh((e + e.T) / 2))[::-1]
    pooled = 1.0 - (resid**2).sum() / (centred**2).sum()
    return {"a": float(np.trace(e) / y.shape[1]), "spectrum": [float(s) for s in spectrum], "last": float(spectrum[-1]),
            "P": float(pooled)}


def boot_a(y, p, counts):
    """a on resampled rows (counts: (B, n) multiplicities): 1 - trace(C_y^-1 C_r) / k per resample."""
    n, k = y.shape
    m = counts.sum(1)[:, None, None]
    outer = (y[:, :, None] * y[:, None, :]).reshape(n, k * k)
    s1 = counts @ y
    cy = ((counts @ outer).reshape(-1, k, k) - s1[:, :, None] * s1[:, None, :] / m) / m
    r = y - p
    cr = (counts @ (r[:, :, None] * r[:, None, :]).reshape(n, k * k)).reshape(-1, k, k) / m
    cy = cy + 1e-9 * np.eye(k)
    return 1.0 - np.trace(np.linalg.solve(cy, cr), axis1=1, axis2=2) / k


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def reduce(code, fit_rows, k):
    """The top k principal components of each view's code (standardized and fitted on fit_rows), for every row."""
    out = []
    for v in range(code.shape[0]):
        z_fit, z_all = standardize(code[v][fit_rows], code[v])
        _, _, vt = np.linalg.svd(z_fit, full_matrices=False)
        out.append(z_all @ vt[:k].T)
    return np.stack(out)


def plan_pairs(codes, plan, folds, counts, readouts=READOUTS, extra=None, log=None):
    """For each predictor i in plan and each target j in plan[i]: per view and readout the scores, and per pair the
    kernel's (else the first readout's) resampled a, views averaged. codes: {label: (views, n, units)}. extra: {name:
    (n, q)} targets every predictor also predicts (each column's R2, and the whitened spectrum's last value). One kernel
    per predictor, view and fold serves all its targets."""
    extra = extra or {}
    pairs, boots, extras = {}, {}, {}
    main = "kernel" if "kernel" in readouts else readouts[0]
    t0 = time.time()
    for i, targets in plan.items():
        per_view = {}
        for v, view in enumerate(VIEWS[: codes[i].shape[0]]):
            ys = [codes[j][v] for j in targets] + list(extra.values())
            per_view[view] = cross_fit(codes[i][v], ys, folds, readouts)
        for t, j in enumerate(targets):
            rec, bs = {}, []
            for view, fitted in per_view.items():
                y, p = fitted[t]
                rec[view] = {ro: scores(y, p[ro]) for ro in readouts}
                if counts is not None:
                    bs.append(boot_a(y, p[main], counts))
            pairs[(i, j)] = rec
            if counts is not None:
                boots[(i, j)] = np.mean(bs, axis=0)
        for e, name in enumerate(extra):
            rec = {}
            for view, fitted in per_view.items():
                y, p = fitted[len(targets) + e]
                rec[view] = {ro: {"r2": [float(r) for r in 1 - ((y - p[ro]) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)],
                                  "last": scores(y, p[ro])["last"]} for ro in readouts}
            extras[(i, name)] = rec
        if log:
            print(f"{time.time() - t0:7.0f}s {i} -> {len(targets)} targets" + (f" + {list(extra)}" if extra else ""),
                  flush=True)
    return pairs, boots, extras


def group_pairs(codes, labels, folds, counts, readouts=READOUTS):
    """Every ordered pair (predictor i, target j), i != j, of labels (plan_pairs without extra targets)."""
    pairs, boots, _ = plan_pairs(codes, {i: [j for j in labels if j != i] for i in labels}, folds, counts, readouts)
    return pairs, boots


def view_mean(rec, readout, stat="a"):
    return float(np.mean([rec[v][readout][stat] for v in rec]))


def arm_summary(pairs, readout="kernel"):
    """Median and range over ordered pairs (views averaged) of a, last and P."""
    out = {}
    for stat in ("a", "last", "P"):
        vals = [view_mean(rec, readout, stat) for rec in pairs.values()]
        out[stat] = {"median": float(np.median(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
    return out


def compare(pairs_c, boots_c, pairs_a, boots_a, readout="kernel"):
    """D = median a over the contrastive pairs minus the autoencoder's (views averaged), with its interval from the
    shared resamples of subjects."""
    med_c = np.median([view_mean(r, readout) for r in pairs_c.values()])
    med_a = np.median([view_mean(r, readout) for r in pairs_a.values()])
    out = {"point": float(med_c - med_a)}
    if boots_c and boots_a:
        samples = np.median(np.stack(list(boots_c.values())), 0) - np.median(np.stack(list(boots_a.values())), 0)
        out = summary(med_c - med_a, samples)
    return out


def flatten(pairs):
    return {f"{i} -> {j}": rec for (i, j), rec in pairs.items()}


def side_of(label):
    return label.split("_s")[0]


def comparison(pairs, boots, side_c, side_a):
    """One cell: each side's summaries (both readouts) and D (the kernel's with its interval; the ridge's and P's
    points)."""
    pc = {k: v for k, v in pairs.items() if side_of(k[0]) == side_c and side_of(k[1]) == side_c}
    pa = {k: v for k, v in pairs.items() if side_of(k[0]) == side_a and side_of(k[1]) == side_a}
    bc, ba = {k: boots[k] for k in pc if k in boots}, {k: boots[k] for k in pa if k in boots}
    readouts = list(next(iter(pc.values()))["T1"])
    out = {"pairs": {"C": len(pc), "A": len(pa)},
           "C": {ro: arm_summary(pc, ro) for ro in readouts}, "A": {ro: arm_summary(pa, ro) for ro in readouts},
           "D": compare(pc, bc, pa, ba, "kernel")}
    for ro in readouts:
        for stat in ("a", "P", "last"):
            med = [np.median([view_mean(r, ro, stat) for r in p.values()]) for p in (pc, pa)]
            out.setdefault("D_points", {})[f"{ro} {stat}"] = float(med[0] - med[1])
    return out


# --- part A: the synthetic bank (PC) --------------------------------------------------------------------------------

SYN_AE = "ssl_ae_recon_restail_t104_causal_nofield_fixedpos"
SYN_C = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1"
SYN_WIDTHS = {  # width: the autoencoders (stages 123, 136), the contrastive codes (stages 76 B, 97, 99), the seeds
    "8": (f"{SYN_AE}_c8_20k_a100", f"{SYN_C}_c8_20k_a100", tuple(range(6, 16))),
    "10": (f"{SYN_AE}_c10_20k_a100", f"{SYN_C}_c10_20k_a100", tuple(range(66, 76))),
    "16": (f"{SYN_AE}_c16_20k_a100", f"{SYN_C}_c16_20k_a100", tuple(range(76, 81))),
}
SYN_STYLE = HERE.parent / "stage123" / "style_bank_causal_nofield_fixedpos_1000.npz"  # style_audit's: gain, bias, noise
SYN_HOLDS = {"8": ("stage123", "ae8", "c8"), "10": ("stage123", "ae10", "p10"), "16": ("stage136", "ae16", "c16")}
OWN_FLOOR = 0.40  # the hold rule's threshold (HANDOFF section 3)


def load_synthetic(width, root):
    """{C_sN / A_sN: (2, 1000, units)}, the content factors, their own parts and names, after checking that every
    bundle holds the same rows (factors, own parts and factor digest)."""
    ae, c, seeds = SYN_WIDTHS[width]
    codes, ref = {}, None
    for side, prefix in (("C", c), ("A", ae)):
        for s in seeds:
            path = Path(root) / f"{prefix}_s{s}.npz"
            with np.load(path, allow_pickle=False) as d:
                meta = json.loads(str(d["meta"]))
                this = (d["z_content"].astype(np.float64), d["z_own"].astype(np.float64), meta["factor_digest"])
                codes[f"{side}_s{s}"] = np.stack([d["emb_view1"], d["emb_view2"]]).astype(np.float64)
            if meta.get("untrained") or int(meta.get("step", 0)) != 20000:
                raise SystemExit(f"{path}: not a trained 20,000-step bundle")
            if ref is None:
                ref, names = this, list(meta["content_factor_names"])
            elif not (np.array_equal(this[0], ref[0]) and np.array_equal(this[1], ref[1]) and this[2] == ref[2]):
                raise SystemExit(f"{path}: its rows differ from the first bundle's")
    return codes, ref[0], ref[1], names


def holds_kernel(width):
    """Stage 96's kernel completeness per code (stage 123's and 136's a.json): {C_sN / A_sN: bool}."""
    stage, ae, c = SYN_HOLDS[width]
    a = json.loads((HERE.parent / stage / "a.json").read_text())
    out = {}
    for s in SYN_WIDTHS[width][2]:
        out[f"A_s{s}"] = bool(a[f"{ae}_s{s}"]["holds_kernel"])
        out[f"C_s{s}"] = bool(a[f"{c}_s{s}"]["holds_kernel"])
    return out


def own_summary(extras, labels, names):
    """Per side and factor: the median and smallest own-part R2 over seeds (K', views averaged), and the seeds below
    the hold threshold in either view; per seed, the factors below it."""
    out = {}
    for side in sorted({side_of(x) for x in labels}):
        mine = [x for x in labels if side_of(x) == side]
        per = {x: {v: extras[(x, "own")][v]["kernel"]["r2"] for v in VIEWS} for x in mine}
        out[side] = {"factors": {}, "lost": {x: [f for k, f in enumerate(names)
                                                 if min(per[x][v][k] for v in VIEWS) < OWN_FLOOR] for x in mine},
                     "last": {x: min(extras[(x, "own")][v]["kernel"]["last"] for v in VIEWS) for x in mine}}
        for k, f in enumerate(names):
            vals = [float(np.mean([per[x][v][k] for v in VIEWS])) for x in mine]
            out[side]["factors"][f] = {"median": float(np.median(vals)), "min": float(np.min(vals)),
                                       "sd": float(np.std(vals)),
                                       "seeds_below": int(sum(min(per[x][v][k] for v in VIEWS) < OWN_FLOOR
                                                              for x in mine))}
    return out


def truth_shares(codes, z, style, folds):
    """How much of each code (every direction once, K' and ridge) the true factors, both views' style, and both
    together predict: {label: {source: {view: {readout: a}}}}."""
    labels = list(codes)
    out = {x: {} for x in labels}
    for source, x_true in (("content", z), ("style", style), ("content+style", np.hstack([z, style]))):
        targets = [codes[x][v] for x in labels for v in range(2)]
        fitted = cross_fit(x_true, targets, folds)
        for t, (x, v) in enumerate((x, v) for x in labels for v in range(2)):
            y, p = fitted[t]
            out[x].setdefault(source, {})[VIEWS[v]] = {ro: scores(y, p[ro])["a"] for ro in READOUTS}
    return out


def synthetic(out_path, root):
    with np.load(SYN_STYLE) as s:
        style = np.hstack([s["t1"], s["flair"]]).astype(np.float64)
    report = {"settings": {"folds": FOLDS, "fold_seed": FOLD_SEED, "boot": BOOT, "boot_seed": BOOT_SEED,
                           "gammas": GAMMAS, "alphas": ALPHAS, "widths": {w: list(v[2]) for w, v in SYN_WIDTHS.items()}},
              "widths": {}}
    for width in SYN_WIDTHS:
        codes, z, own, names = load_synthetic(width, root)
        n = len(z)
        folds, counts = fold_list(n), counts_of(n)
        plan = {i: [j for j in codes if j != i and side_of(j) == side_of(i)] for i in codes}
        print(f"width {width}: {len(codes)} codes, {n} subjects", flush=True)
        pairs, boots, extras = plan_pairs(codes, plan, folds, counts, READOUTS, extra={"own": own}, log=True)
        holds = holds_kernel(width)
        report["widths"][width] = {
            "subjects": n, "factors": names,
            "cell": comparison(pairs, boots, "C", "A"),
            "own": own_summary(extras, list(codes), names),
            "complete_kernel_stage96": {side: int(sum(v for x, v in holds.items() if side_of(x) == side))
                                        for side in ("C", "A")},
            "truth": truth_shares(codes, z, style[:n], folds),
            "pairs": flatten(pairs),
        }
        Path(out_path).write_text(json.dumps(report, indent=1))
        d = report["widths"][width]["cell"]["D"]
        print(f"width {width}: D {d}", flush=True)
    print("SYNTHETIC", out_path, flush=True)


# --- part B: ADNI (cluster, CPU; aggregates only) -------------------------------------------------------------------

ADNI_SEEDS = (42, 1, 2)
SEEDS_1MM = (1, 2)  # never seed 42's 1 mm export, which stays unread until stage 157's confirmation
REDUCED = 20  # the 64-unit codes' targets: their top 20 principal components (stages 175 and 181's "@pc20")
WIDTH_3MM = 14  # the 3 mm autoencoders' units; the 3 mm contrastive codes are cut to this many components


def adni_paths(root):
    """group -> {seed: path}, relative to the cluster checkout's adni/ folder."""
    r = Path(root)
    return {
        "c20mm2": {s: r / f"stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{s}.npz" for s in ADNI_SEEDS},
        "ae20mm2": {s: r / f"stage157/ae96_u20_s{s}/trained.npz" for s in ADNI_SEEDS},
        "c64mm2": {s: r / f"stage150/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s{s}.npz" for s in ADNI_SEEDS},
        "ae64mm2": {s: r / f"stage175/ae96_u64_s{s}/trained.npz" for s in ADNI_SEEDS},
        "c20mm3": {s: r / f"stage131/exports/adni_codebatch_predict1_c20_20k_s{s}.npz" for s in ADNI_SEEDS},
        "ae14mm3": {42: r / "stage120/trained.npz", 1: r / "stage148/ae64_s1/trained.npz",
                    2: r / "stage148/ae64_s2/trained.npz"},
        "c20mm1": {s: r / f"stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s{s}.npz" for s in SEEDS_1MM},
        "ae20mm1": {s: r / f"stage157/ae192_u20_s{s}/trained.npz" for s in ADNI_SEEDS},
    }


def load_adni(root):
    """{group_sSEED: (2, n, units)} over all subjects (training, validation, test in the exports' order), and the
    number of training subjects, after checking that every export holds the same subjects in the same order."""
    codes, ids = {}, None
    for group, paths in adni_paths(root).items():
        for seed, path in paths.items():
            with np.load(path) as d:
                these = np.concatenate([d["ids_train"], d["ids_val"], d["ids_test"]]).astype(str)
                n_train = len(d["ids_train"])
                code = np.concatenate([d["code_train"], d["code_val"], d["code_test"]], axis=1).astype(np.float64)
            if ids is None:
                ids, n_tr = these, n_train
            elif not np.array_equal(ids, these) or n_train != n_tr:
                raise SystemExit(f"{path}: its subjects differ from the first export's")
            if code.shape[0] != 2 or code.shape[1] != len(ids) or not np.isfinite(code).all():
                raise SystemExit(f"{path}: expected two views of finite codes for every subject, got {code.shape}")
            codes[f"{group}_s{seed}"] = code
    return codes, n_tr


def adni(out_path, root):
    codes, n_train = load_adni(root)
    n = next(iter(codes.values())).shape[1]
    train = np.arange(n_train)
    units = {k: int(v.shape[2]) for k, v in codes.items()}
    for s in ADNI_SEEDS:  # the reduced targets: the 64-unit codes' top 20 components; the 3 mm contrastive's top 14
        for group in ("c64mm2", "ae64mm2"):
            codes[f"{group}pc{REDUCED}_s{s}"] = reduce(codes[f"{group}_s{s}"], train, REDUCED)
        codes[f"c14mm3_s{s}"] = reduce(codes[f"c20mm3_s{s}"], train, WIDTH_3MM)
    folds, counts = fold_list(n), counts_of(n)
    label = lambda g, s: f"{g}_s{s}"  # noqa: E731
    seeds_of = {g: (SEEDS_1MM if g == "c20mm1" else ADNI_SEEDS) for g in
                ("c20mm2", "ae20mm2", "c14mm3", "ae14mm3", "c20mm1", "ae20mm1")}
    plan = {}
    for g, seeds in seeds_of.items():  # within each 20- (or 14-) unit group: every ordered pair of seeds
        for i in seeds:
            plan.setdefault(label(g, i), []).extend(label(g, j) for j in seeds if j != i)
    for g in ("c64mm2", "ae64mm2"):  # each 64-unit seed predicts the other seeds' top 20 and every 20-unit 2 mm code
        for i in ADNI_SEEDS:
            plan[label(g, i)] = ([label(f"{g}pc{REDUCED}", j) for j in ADNI_SEEDS if j != i]
                                 + [label(h, j) for h in ("c20mm2", "ae20mm2") for j in ADNI_SEEDS])
    report = {"subjects": n, "train": n_train, "units": units, "settings": {
        "folds": FOLDS, "fold_seed": FOLD_SEED, "boot": BOOT, "boot_seed": BOOT_SEED, "reduced": REDUCED,
        "width_3mm": WIDTH_3MM, "seeds_1mm": list(SEEDS_1MM)}}
    pairs, boots, _ = plan_pairs(codes, plan, folds, counts, READOUTS, log=True)
    rel = pairs
    cells = {
        "2mm_20": ("c20mm2", "ae20mm2"),
        "3mm_14": ("c14mm3", "ae14mm3"),
        "1mm_20": ("c20mm1", "ae20mm1"),
    }
    report["cells"] = {}
    for name, (gc, ga) in cells.items():
        sub = {k: v for k, v in rel.items() if side_of(k[0]) in (gc, ga) and side_of(k[1]) == side_of(k[0])}
        report["cells"][name] = comparison(sub, boots, gc, ga)
    wide = {}
    for g in ("c64mm2", "ae64mm2"):
        for (i, j), rec in rel.items():
            if side_of(i) == g and side_of(j) == f"{g}pc{REDUCED}":
                wide[(i.replace(g, g + "w"), j.replace(f"{g}pc{REDUCED}", g + "w"))] = rec
    wboots = {}
    for g in ("c64mm2", "ae64mm2"):
        for (i, j), b in boots.items():
            if side_of(i) == g and side_of(j) == f"{g}pc{REDUCED}":
                wboots[(i.replace(g, g + "w"), j.replace(f"{g}pc{REDUCED}", g + "w"))] = b
    report["cells"]["2mm_64_top20"] = comparison(wide, wboots, "c64mm2w", "ae64mm2w")
    # narrow from wide: each 20-unit 2 mm code from the 64-unit codes of either objective, against its own
    # objective's other 20-unit seeds
    nw = {}
    for target in ("c20mm2", "ae20mm2"):
        own_pairs = [view_mean(rec, "kernel") for (i, j), rec in rel.items()
                     if side_of(i) == target and side_of(j) == target]
        row = {"from_own_20": {"median": float(np.median(own_pairs)), "pairs": len(own_pairs)}}
        for pred in ("c64mm2", "ae64mm2"):
            vals = [view_mean(rec, "kernel") for (i, j), rec in rel.items()
                    if side_of(i) == pred and side_of(j) == target]
            lin = [view_mean(rec, "linear") for (i, j), rec in rel.items()
                   if side_of(i) == pred and side_of(j) == target]
            row[f"from_{pred}"] = {"median": float(np.median(vals)), "min": float(np.min(vals)),
                                   "max": float(np.max(vals)), "linear_median": float(np.median(lin)),
                                   "pairs": len(vals)}
        nw[target] = row
    report["narrow_from_wide"] = nw
    report["pairs"] = flatten(rel)
    Path(out_path).write_text(json.dumps(report, indent=1))
    print("ADNI", out_path, flush=True)


# --- the simulation (PC, simulated codes only) ---------------------------------------------------------------------


def curves(z, rng, count=6):
    """Squares and products of the content's coordinates, standardized (item 33's harmonics)."""
    cols = []
    for _ in range(count):
        a, b = rng.choice(z.shape[1], 2)
        c = z[:, a] * z[:, b]
        cols.append((c - c.mean()) / c.std())
    return np.column_stack(cols)


def orthogonal(k, rng):
    q, r = np.linalg.qr(rng.standard_normal((k, k)))
    return q * np.sign(np.diag(r))


def sim_group(rng, n, seeds, units, own, curve, noise, scales=None, views=2):
    """label -> (views, n, units). The content z (units - own dimensions) is shared by every seed. Each seed has `own`
    sources of its own, shared by its views. Each view of each seed maps [z, own sources] by its own random orthogonal
    matrix after scaling each source (default: drawn from .6-1.4; `scales` fixes them, content first), then adds `curve`
    times a random mix of the content's squares and products and `noise` times independent unit noise."""
    z = rng.standard_normal((n, units - own))
    h = curves(z, rng)
    out = {}
    for s in range(seeds):
        e = rng.standard_normal((n, own))
        src = np.hstack([z, e])
        per = []
        for _ in range(views):
            sc = np.asarray(scales) if scales is not None else rng.uniform(0.6, 1.4, units)
            code = (src * sc) @ orthogonal(units, rng).T
            code = code + curve * h @ rng.standard_normal((h.shape[1], units)) / np.sqrt(h.shape[1])
            code = code + noise * rng.standard_normal((n, units))
            per.append(code)
        out[f"s{s}"] = np.stack(per)
    return out


SIM_N = {"adni": 1552, "synthetic": 1000}
SIM_BOOT = 300  # resamples inside the simulation (only the intervals' coverage uses them)
SIM_LEVELS = {  # own sources, curve weight, unit noise: about the 2 mm contrastive and autoencoder agreements
    "low": (4, 0.3, 0.3),
    "high": (1, 0.1, 0.1),
}


def sim_cell(rng, n, seeds, units, own, curve, noise, readouts, counts, scales_c=None, scales_a=None):
    """Two arms drawn the same way unless scales differ: each arm's summary, D and its interval."""
    folds = fold_list(n)
    arms = {}
    for name, sc in (("C", scales_c), ("A", scales_a)):
        codes = sim_group(rng, n, seeds, units, own, curve, noise, sc)
        pairs, boots = group_pairs(codes, list(codes), folds, counts, readouts)
        arms[name] = (pairs, boots)
    main = "kernel" if "kernel" in readouts else readouts[0]
    out = {"D": compare(*arms["C"], *arms["A"], readout=main)}
    for name, (pairs, _) in arms.items():
        out[name] = {ro: arm_summary(pairs, ro) for ro in readouts}
    return out


def simulate(out_path, reps, seed=184, kernel_reps=1):
    rng = np.random.default_rng(seed)
    report = {"settings": {"levels": SIM_LEVELS, "n": SIM_N, "reps": reps, "kernel_reps": kernel_reps, "seed": seed},
              "cells": {}}
    t0 = time.time()

    def save():
        Path(out_path).write_text(json.dumps(report, indent=1))

    def run(name, count, **kw):
        cell = report["cells"].setdefault(name, {"setting": {k: v for k, v in kw.items() if k != "counts"}, "reps": []})
        for r in range(count):
            cell["reps"].append(sim_cell(rng, **kw))
            print(f"{time.time() - t0:7.0f}s {name} rep {r + 1}/{count}: D {cell['reps'][-1]['D']}", flush=True)
            save()

    n = SIM_N["adni"]
    counts = counts_of(n, boot=SIM_BOOT)
    # Q3 first (fast), the null of D: both arms drawn the same way, three seeds each, with ridge for many repeats
    for level, (own, curve, noise) in SIM_LEVELS.items():
        run(f"adni_null_{level}_linear", reps, n=n, seeds=3, units=20, own=own, curve=curve, noise=noise,
            readouts=RIDGE_ONLY, counts=counts)
    # Q3 at the synthetic bank's n and seed counts (near-ceiling agreement)
    n_syn = SIM_N["synthetic"]
    counts_syn = counts_of(n_syn, boot=SIM_BOOT)
    for units, seeds in ((10, 10), (16, 5)):
        run(f"synthetic_null_u{units}_linear", max(2, reps // 4), n=n_syn, seeds=seeds, units=units, own=0, curve=0.3,
            noise=0.1, readouts=RIDGE_ONLY, counts=counts_syn)
    # Q4, weighting: the same seed-specific share (4 of 20), one arm with its variance on a few content directions and
    # its own sources among the weak ones, the other isotropic. P (pooled over units) should differ, a should not.
    # The maps are linear, so ridge reads them exactly.
    aniso = [2.0] * 10 + [0.3] * 6 + [0.3] * 4
    run("adni_weighting", 2, n=n, seeds=3, units=20, own=4, curve=0.0, noise=0.0, readouts=RIDGE_ONLY,
        counts=counts, scales_c=[1.0] * 20, scales_a=aniso)
    # Q2, sensitivity: a against the seed-specific share (own of 20 directions); linear maps, so ridge
    for own in (2, 4, 8):
        run(f"adni_own{own}", 2, n=n, seeds=3, units=20, own=own, curve=0.0, noise=0.0, readouts=RIDGE_ONLY,
            counts=counts)
    # Q1, what stable reads with K': no seed-specific part (own 0), linear maps, then curves, then curves and noise
    for name, (own, curve, noise) in {"ceiling_linear": (0, 0.0, 0.0), "ceiling_curves": (0, 0.3, 0.0),
                                      "ceiling_curves_noise": (0, 0.3, 0.1)}.items():
        run(f"adni_{name}", kernel_reps, n=n, seeds=3, units=20, own=own, curve=curve, noise=noise,
            readouts=READOUTS, counts=counts)
    # Q3 with K' for a few repeats
    for level, (own, curve, noise) in SIM_LEVELS.items():
        run(f"adni_null_{level}_kernel", kernel_reps, n=n, seeds=3, units=20, own=own, curve=curve, noise=noise,
            readouts=READOUTS, counts=counts)
    report["seconds"] = time.time() - t0
    save()
    print("SIM", out_path, flush=True)


def null_margin(sim, floor=0.03):
    """The rule's margin: the larger of the floor and the 95th percentile of |D| over every null repeat at each n."""
    out = {}
    for prefix in ("adni", "synthetic"):
        ds = [abs(rep["D"]["point"]) for name, cell in sim["cells"].items()
              if name.startswith(f"{prefix}_null") for rep in cell["reps"]]
        q = float(np.percentile(ds, 95)) if ds else None
        cover = [rep["D"]["lo"] <= 0 <= rep["D"]["hi"] for name, cell in sim["cells"].items()
                 if name.startswith(f"{prefix}_null") for rep in cell["reps"] if "lo" in rep["D"]]
        out[prefix] = {"q95_abs_D": q, "margin": max(floor, q) if q is not None else floor, "repeats": len(ds),
                       "interval_covers_0": float(np.mean(cover)) if cover else None}
    return out


# --- the rules (PC) ------------------------------------------------------------------------------------------------

RULE_CELLS = {"synthetic": ("8", "10", "16"), "adni": ("2mm_20",)}
DESCRIBED_ADNI = ("2mm_64_top20", "3mm_14", "1mm_20")
STAGE141 = {"8": {"C": (0.988, 0.961), "A": (0.970, 0.933)}, "10": {"C": (0.986, 0.917), "A": (0.969, 0.936)},
            "16": {"C": (0.968, 0.851), "A": (0.962, 0.935)}}  # P with partners: (old kernel, linear) medians
STAGE182 = {"C": 0.74, "A": 0.93}  # 2 mm, 20 units: least squares, training -> held-out, mean over units


def verdict_s(d, margin):
    if abs(d["point"]) < margin:
        return "no difference beyond seed noise"
    if d["point"] >= margin and d["lo"] > 0:
        return "contrastive more stable"
    if d["point"] <= -margin and d["hi"] < 0:
        return "autoencoder more stable"
    return "unresolved"


def fmt_d(d):
    return f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" if "lo" in d else f"{d['point']:+.3f}"


def fmt_arm(s):
    return f"{s['median']:.3f} ({s['min']:.3f}–{s['max']:.3f})"


def cell_lines(cell, margin, ruled):
    v = verdict_s(cell["D"], margin)
    lines = [f"     D (K′ a, contrastive − autoencoder) {fmt_d(cell['D'])}; margin {margin:.3f}: "
             + (v.upper() if ruled else f"{v} (described)")]
    for side in ("C", "A"):
        k, li = cell[side]["kernel"], cell[side]["linear"]
        lines.append(f"     {'contrastive' if side == 'C' else 'autoencoder':<11} ({cell['pairs'][side]} pairs): a K′ "
                     f"{fmt_arm(k['a'])}, ridge {fmt_arm(li['a'])}; last K′ {fmt_arm(k['last'])}; "
                     f"P K′ {fmt_arm(k['P'])}, ridge {fmt_arm(li['P'])}")
    dp = cell["D_points"]
    lines.append(f"     other differences (points): a ridge {dp['linear a']:+.3f}; P K′ {dp['kernel P']:+.3f}, "
                 f"ridge {dp['linear P']:+.3f}; last K′ {dp['kernel last']:+.3f}")
    return lines, v


def sim_lines(sim, margins):
    lines = ["== The simulation (simulated codes; sim.json)"]
    for prefix, m in margins.items():
        cover = m["interval_covers_0"]
        lines.append(f"   null of D at the {prefix} n: 95th percentile of |D| {m['q95_abs_D']:.3f} over "
                     f"{m['repeats']} repeats; the resampling interval covers 0 in "
                     f"{cover:.0%} of them; margin {m['margin']:.3f}")
    for name, cell in sim["cells"].items():
        reps = cell["reps"]
        ros = list(reps[0]["C"])
        parts = []
        for ro in ros:
            a_c = np.median([r["C"][ro]["a"]["median"] for r in reps])
            a_a = np.median([r["A"][ro]["a"]["median"] for r in reps])
            p_c = np.median([r["C"][ro]["P"]["median"] for r in reps])
            p_a = np.median([r["A"][ro]["P"]["median"] for r in reps])
            parts.append(f"{ro}: a {a_c:.3f} / {a_a:.3f}, P {p_c:.3f} / {p_a:.3f}")
        ds = [r["D"]["point"] for r in reps]
        lines.append(f"   {name:<28} ({len(reps)} rep): " + "; ".join(parts)
                     + f"; D median {np.median(ds):+.3f} (|D| max {np.max(np.abs(ds)):.3f})")
    return lines


def rules(sim_path, synthetic_path, adni_path=None, summary_path=None):
    sim = json.loads(Path(sim_path).read_text())
    margins = null_margin(sim)
    verdicts = {"margins": {k: v["margin"] for k, v in margins.items()}}
    lines = sim_lines(sim, margins)
    syn = json.loads(Path(synthetic_path).read_text())
    lines.append("== Part A: the synthetic main bank (1,000 test subjects; same encoder and seeds for both objectives)")
    for w in RULE_CELLS["synthetic"]:
        if w not in syn["widths"]:
            lines.append(f"   {w} units: missing")
            continue
        blk = syn["widths"][w]
        cl, v = cell_lines(blk["cell"], margins["synthetic"]["margin"], True)
        verdicts[f"S_synthetic_{w}"] = v
        comp = blk["complete_kernel_stage96"]
        lines.append(f"   {w} units (complete by stage 96's kernel readout: contrastive {comp['C']}, autoencoder "
                     f"{comp['A']}):")
        lines += cl
        ref = STAGE141[w]
        lines.append(f"     stage 141 (P, partners, old kernel / linear): contrastive {ref['C'][0]:.3f} / "
                     f"{ref['C'][1]:.3f}, autoencoder {ref['A'][0]:.3f} / {ref['A'][1]:.3f}")
        for side in ("C", "A"):
            o = blk["own"][side]
            facs = "; ".join(f"{f} {s['median']:.2f} (min {s['min']:.2f}, {s['seeds_below']} below)"
                             for f, s in o["factors"].items())
            lost = sorted({f for fs in o["lost"].values() for f in fs})
            lines.append(f"     own parts, {'contrastive' if side == 'C' else 'autoencoder'} (K′, views averaged; seeds "
                         f"below .40 in a view): {facs}; factors lost by some seed: {', '.join(lost) or 'none'}")
            tr = {src: np.median([np.mean([blk['truth'][x][src][v]['kernel'] for v in VIEWS])
                                  for x in blk["truth"] if side_of(x) == side]) for src in ("content", "style",
                                                                                            "content+style")}
            lines.append(f"     what the codes hold ({'contrastive' if side == 'C' else 'autoencoder'}, K′ a, median "
                         f"over seeds): content {tr['content']:.3f}, style {tr['style']:.3f}, both "
                         f"{tr['content+style']:.3f}")
    if adni_path:
        rep = json.loads(Path(adni_path).read_text())
        lines.append(f"== Part B: ADNI ({rep['subjects']} subjects, cross-fitted over all, five folds)")
        for name in RULE_CELLS["adni"] + DESCRIBED_ADNI:
            ruled = name in RULE_CELLS["adni"]
            cl, v = cell_lines(rep["cells"][name], margins["adni"]["margin"], ruled)
            verdicts[("S_adni_" if ruled else "described_adni_") + name] = v
            lines.append(f"   {name}{'' if ruled else ' (described)'}:")
            lines += cl
        lines.append(f"     stage 182 (2 mm, 20 units, least squares training → held-out, mean over units): contrastive "
                     f"{STAGE182['C']:.2f}, autoencoder {STAGE182['A']:.2f}")
        lines.append("   narrow from wide (2 mm; K′ a, median over pairs; each 20-unit code from the 64-unit codes):")
        for target, row in rep["narrow_from_wide"].items():
            lines.append(f"     {target}: from its own objective's other 20-unit seeds {row['from_own_20']['median']:.3f}; "
                         + "; ".join(f"from {k[5:]} {r['median']:.3f} ({r['min']:.3f}–{r['max']:.3f}, ridge "
                                     f"{r['linear_median']:.3f})" for k, r in row.items() if k.startswith("from_")
                                     and k != "from_own_20"))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(verdicts, indent=1))
    return verdicts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("out", type=Path)
    s.add_argument("--reps", type=int, default=24)
    s.add_argument("--seed", type=int, default=184)
    s.add_argument("--kernel-reps", type=int, default=1)
    y = sub.add_parser("synthetic")
    y.add_argument("out", type=Path)
    y.add_argument("--root", default=str(HERE.parent), help="where the bundles are (default: causal/)")
    b = sub.add_parser("adni")
    b.add_argument("out", type=Path)
    b.add_argument("--adni", required=True, help="the cluster checkout's out/burden_feasibility_20261102/adni")
    r = sub.add_parser("rules")
    r.add_argument("--sim", required=True)
    r.add_argument("--synthetic", required=True)
    r.add_argument("--adni")
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "simulate":
        simulate(a.out, a.reps, a.seed, a.kernel_reps)
    elif a.cmd == "synthetic":
        synthetic(a.out, a.root)
    elif a.cmd == "adni":
        adni(a.out, a.adni)
    else:
        rules(a.sim, a.synthetic, a.adni, a.summary)


if __name__ == "__main__":
    main()
