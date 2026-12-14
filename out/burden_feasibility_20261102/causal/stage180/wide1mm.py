"""Stage 180 (rules in causal/stage180/NOTES.md, written 11 Dec about 08:10, before this code and before any result):
at 1 mm, stage 157's autoencoder trained at 64 units against stage 157's 20-unit 1 mm codes, every code read at 64
columns (20-unit codes padded with noise columns) with the ridge-first kernel K'; stage 175's 2 mm codes read the
same way, described.

    python wide1mm.py score OUT.json --exports1 DIR --ae1 DIR --ae1-wide DIR --exports20 DIR --exports150 DIR
        --ae20 DIR --ae-wide DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV --v3 JSON   # cluster, CPU
    python wide1mm.py rules SCORE.json --training DIR [--summary TXT]                                 # PC

Readouts. K is stage 105's kernel (adni_anchors.predict's "kernel": unpenalized least squares on the standardized
code, then RBF kernel ridge on its residual, its setting per target by leave-one-out). K' is the same with ridge first
(RidgeCV over adni_anchors.RIDGE_ALPHAS, penalty per target by leave-one-out): TwoStage below, whose "ols" first stage
is stage 105's own. Everything written is an aggregate over subjects (R2 per measure, or means over measures). Run
from the repo root with
PYTHONPATH=<stage180>:<stage90>:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A

VIEWS = ("T1", "FLAIR")
SEEDS = (42, 1, 2)
C1_SEEDS = (1, 2)  # seed 42's 1 mm contrastive export is not read: stage 157's confirmation stays blind
COLUMNS = 64
DRAWS = (0, 1, 2)
PAD_SEED = 180_000
KEYS = {"whole": (0, 100), "own": (5, 105)}  # k (the table's top components removed), stage 139's resample seed
READABLE = 0.10
READABLE_COUNTS = {"whole": 190, "own": 38}  # stage 175's
LESION = "ST128SV"  # FreeSurfer's T1 white-matter hypointensity
REPLICA_TOL = 0.001
HOLDS, CLOSE, CLOSE_INTERVAL = 0.10, 0.03, 0.10  # rule L
HELPS, LEVEL, LEVEL_INTERVAL = 0.03, 0.01, 0.03  # rule W1 and the described D labels (stage 175's W and M)
GAMMAS = (0.25, 0.5, 1.0)  # pool_check's: the RBF's gamma times 1 / the code's width, on standardized codes
ALPHAS = (0.01, 0.1, 1.0)  # pool_check's kernel penalties

GROUPS = {
    ("1mm", "c", 20): C1_SEEDS,
    ("1mm", "ae", 20): SEEDS,
    ("1mm", "ae", 64): SEEDS,
    ("2mm", "c", 20): SEEDS,
    ("2mm", "c", 64): SEEDS,
    ("2mm", "ae", 20): SEEDS,
    ("2mm", "ae", 64): SEEDS,
}


def label(res, model, units, seed):
    return f"{res}_{model}{units}_s{seed}"


def labels(res, model, units):
    return [label(res, model, units, s) for s in GROUPS[(res, model, units)]]


V3_NAMES = {
    **{label("1mm", "c", 20, s): f"1mm_s{s}" for s in C1_SEEDS},
    **{label("1mm", "ae", 20, s): f"ae192u20_s{s}" for s in SEEDS},
}


def reading(lab, readout, padded=False):
    """One reading's name: a code read by K or K', padded to COLUMNS (averaged over the draws) or not."""
    return f"{lab}|{readout}" + ("|pad" if padded else "")


def group(res, model, units, readout, padded=False, reduced=False):
    return [reading(x + ("@pc20" if reduced else ""), readout, padded) for x in labels(res, model, units)]


def plan():
    """(reading, code label, readout, draw or None) for every readout the stage makes."""
    jobs = [("image|K", "image", "K", None)]
    for x in labels("1mm", "c", 20) + labels("1mm", "ae", 20):
        jobs += [(reading(x, "K"), x, "K", None), (reading(x, "K'"), x, "K'", None)]
        jobs += [(reading(x, "K'") + f"|pad{d}", x, "K'", d) for d in DRAWS]
    for x in labels("1mm", "ae", 64):
        jobs += [(reading(x, "K"), x, "K", None), (reading(x, "K'"), x, "K'", None),
                 (reading(x + "@pc20", "K"), x + "@pc20", "K", None)]
    for x in labels("2mm", "c", 20) + labels("2mm", "ae", 20):
        jobs += [(reading(x, "K'") + f"|pad{d}", x, "K'", d) for d in DRAWS]
    for x in labels("2mm", "c", 64) + labels("2mm", "ae", 64):
        jobs.append((reading(x, "K'"), x, "K'", None))
    return jobs


def sets():
    """The groups each block of statistics compares. The first is rules L and W1's; the others are described."""
    return {
        "1mm_Kprime_64cols": {"c20": group("1mm", "c", 20, "K'", padded=True),
                              "a20": group("1mm", "ae", 20, "K'", padded=True),
                              "a64": group("1mm", "ae", 64, "K'")},
        "1mm_K_full_width": {"c20": group("1mm", "c", 20, "K"), "a20": group("1mm", "ae", 20, "K"),
                             "a64": group("1mm", "ae", 64, "K")},
        "1mm_K_top20": {"c20": group("1mm", "c", 20, "K"), "a20": group("1mm", "ae", 20, "K"),
                        "a64": group("1mm", "ae", 64, "K", reduced=True)},
        "2mm_Kprime_64cols": {"c20": group("2mm", "c", 20, "K'", padded=True),
                              "a20": group("2mm", "ae", 20, "K'", padded=True),
                              "c64": group("2mm", "c", 64, "K'"), "a64": group("2mm", "ae", 64, "K'")},
    }


def code_paths(a):
    p = {}
    for s in C1_SEEDS:
        p[label("1mm", "c", 20, s)] = f"{a.exports1}/adni_n4_192_codebatch_predict1_c20_20k_j6_s{s}.npz"
    for s in SEEDS:
        p[label("1mm", "ae", 20, s)] = f"{a.ae1}/ae192_u20_s{s}/trained.npz"
        p[label("1mm", "ae", 64, s)] = f"{a.ae1_wide}/ae192_u64_s{s}/trained.npz"
        p[label("2mm", "c", 20, s)] = f"{a.exports20}/adni_n4_96_codebatch_predict1_c20_20k_j3_s{s}.npz"
        p[label("2mm", "c", 64, s)] = f"{a.exports150}/c64/exports/adni_n4_96_codebatch_predict1_c64_20k_j3_s{s}.npz"
        p[label("2mm", "ae", 20, s)] = f"{a.ae20}/ae96_u20_s{s}/trained.npz"
        p[label("2mm", "ae", 64, s)] = f"{a.ae_wide}/ae96_u64_s{s}/trained.npz"
    return p


# --- the readouts ----------------------------------------------------------------------------------------------------


def standardized(train, test):
    mean, sd = train.mean(0), train.std(0) + 1e-12
    return (train - mean) / sd, (test - mean) / sd


def rbf(a, b, gamma):
    sq = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
    return np.exp(-gamma * np.maximum(sq, 0.0))


class TwoStage:
    """panel_check.LooKernel with its first stage chosen: "ols" is stage 105's own (unpenalized least squares with an
    intercept), "ridge" is K' (RidgeCV over adni_anchors.RIDGE_ALPHAS, penalty per target by leave-one-out). The RBF
    kernel ridge on the first stage's residual is LooKernel's: (gamma, alpha) per target by leave-one-out error on the
    training rows, a tie going to the first setting in (gamma, alpha) order. All targets at once."""

    def __init__(self, x_train, x_test, first="ridge", gammas=GAMMAS, alphas=ALPHAS):
        if first not in ("ols", "ridge"):
            raise ValueError(f"first stage {first!r}")
        self.x_train, self.x_test = standardized(np.asarray(x_train, float), np.asarray(x_test, float))
        self.first, self.alphas = first, tuple(alphas)
        width = self.x_train.shape[1]
        self.kernels = []
        for g in gammas:
            lam, vec = np.linalg.eigh(rbf(self.x_train, self.x_train, g / width))
            self.kernels.append((g, np.maximum(lam, 0.0), vec, rbf(self.x_test, self.x_train, g / width)))

    def first_stage(self, y):
        if self.first == "ols":
            d_tr = np.column_stack([np.ones(len(self.x_train)), self.x_train])
            d_te = np.column_stack([np.ones(len(self.x_test)), self.x_test])
            coef = np.linalg.lstsq(d_tr, y, rcond=None)[0]
            return d_tr @ coef, d_te @ coef
        from sklearn.linear_model import RidgeCV

        ridge = RidgeCV(alphas=A.RIDGE_ALPHAS, alpha_per_target=True).fit(self.x_train, y)
        return (np.asarray(ridge.predict(self.x_train)).reshape(y.shape),
                np.asarray(ridge.predict(self.x_test)).reshape(len(self.x_test), y.shape[1]))

    def predict(self, y):
        """Held-out predictions (test rows, targets) of y (training rows, targets), and each target's setting."""
        y = np.asarray(y, dtype=np.float64)
        fit_tr, fit_te = self.first_stage(y)
        resid = y - fit_tr
        errors, settings = [], []
        for g, lam, vec, _ in self.kernels:
            proj, sq = vec.T @ resid, vec**2
            for a in self.alphas:
                shrink = lam / (lam + a)
                loo = (resid - vec @ (shrink[:, None] * proj)) / (1 - sq @ shrink)[:, None]
                errors.append((loo**2).sum(0))
                settings.append((g, a))
        best = np.argmin(np.stack(errors), axis=0)
        out = np.array(fit_te, dtype=np.float64)
        for i, (_, a) in enumerate(settings):
            cols = np.flatnonzero(best == i)
            if cols.size:
                _, lam, vec, k_test = self.kernels[i // len(self.alphas)]
                out[:, cols] += k_test @ (vec @ ((vec.T @ resid[:, cols]) / (lam + a)[:, None]))
        return out, [settings[i] for i in best]


def pad(train, held, draw, columns=COLUMNS):
    """A code's (views, subjects, units) arrays with columns - units standard normal columns appended. One matrix per
    draw, the same for every code and view (every code has the same subjects in the same rows)."""
    extra = columns - train.shape[2]
    if extra <= 0:
        raise ValueError(f"a {train.shape[2]}-unit code is not padded to {columns} columns")
    noise = np.random.default_rng(PAD_SEED + draw).standard_normal((train.shape[1] + held.shape[1], extra))

    def appended(x, z):
        return np.concatenate([np.asarray(x, dtype=np.float64), np.broadcast_to(z, (x.shape[0],) + z.shape)], axis=2)

    return appended(train, noise[: train.shape[1]]), appended(held, noise[train.shape[1]:])


def averaged_draws(r2, boot):
    """Adds each padded reading's mean over the draws (R2 and resamples) as reading(..., padded=True)."""
    for key in r2:
        bases = sorted({name.rsplit("|pad", 1)[0] for name in r2[key] if name[-1].isdigit() and "|pad" in name})
        for base in bases:
            parts = [f"{base}|pad{d}" for d in DRAWS]
            r2[key][f"{base}|pad"] = {v: np.mean([r2[key][p][v] for p in parts], axis=0) for v in VIEWS}
            for v in VIEWS:
                boot[key][(f"{base}|pad", v)] = np.mean([boot[key][(p, v)] for p in parts], axis=0)
    return r2, boot


# --- the statistics --------------------------------------------------------------------------------------------------


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def seed_median(rk, bk, readings, view=None):
    """Per measure: the median over seeds of one view's R2 (or the two views' mean), and the same per resample."""

    def point(x):
        return rk[x][view] if view else np.mean([rk[x][v] for v in VIEWS], axis=0)

    def samples(x):
        return bk[(x, view)] if view else np.mean([bk[(x, v)] for v in VIEWS], axis=0)

    return np.median([point(x) for x in readings], axis=0), np.median([samples(x) for x in readings], axis=0)


def gap(rk, bk, a, b, j, view):
    """Measure j in one view: group a's seed median minus group b's, with its paired interval."""
    pa, sa = seed_median(rk, bk, a, view)
    pb, sb = seed_median(rk, bk, b, view)
    return summary(pa[j] - pb[j], sa[:, j] - sb[:, j])


def mean_gap(rk, bk, a, b, readable):
    """The mean over readable measures of group a's seed median (views averaged) minus group b's."""
    pa, sa = seed_median(rk, bk, a)
    pb, sb = seed_median(rk, bk, b)
    return summary((pa - pb)[readable].mean(), (sa - sb)[:, readable].mean(1))


def mean_of(rk, bk, a, readable):
    pa, sa = seed_median(rk, bk, a)
    return summary(pa[readable].mean(), sa[:, readable].mean(1))


def share_closed(rk, bk, s, j, view):
    """(G20 - G) / G20: the share of the gap to the 20-unit autoencoders that the 64-unit ones close."""
    pc, sc = seed_median(rk, bk, s["c20"], view)
    p20, s20 = seed_median(rk, bk, s["a20"], view)
    p64, s64 = seed_median(rk, bk, s["a64"], view)
    g20, g64 = pc[j] - p20[j], pc[j] - p64[j]
    sg20, sg64 = sc[:, j] - s20[:, j], sc[:, j] - s64[:, j]
    return summary((g20 - g64) / g20, (sg20 - sg64) / sg20)


def block(r2, boot, readable, j, s):
    """Per key: M per group, width gains, the model differences, and the lesion measure's gaps per view."""
    out = {}
    for key in KEYS:
        rk, bk, rd = r2[key], boot[key], readable[key]
        b = {"M": {g: mean_of(rk, bk, s[g], rd) for g in s}, "dW": {}, "D": {}, "lesion": {}}
        if "a64" in s:
            b["dW"]["ae"] = mean_gap(rk, bk, s["a64"], s["a20"], rd)
            b["D"]["a64-c20"] = mean_gap(rk, bk, s["a64"], s["c20"], rd)
        if "c64" in s:
            b["dW"]["c"] = mean_gap(rk, bk, s["c64"], s["c20"], rd)
            b["D"]["a64-c64"] = mean_gap(rk, bk, s["a64"], s["c64"], rd)
        b["D"]["a20-c20"] = mean_gap(rk, bk, s["a20"], s["c20"], rd)
        for view in VIEWS:
            g = {"c20-a20": gap(rk, bk, s["c20"], s["a20"], j, view)}
            if "a64" in s:
                g["c20-a64"] = gap(rk, bk, s["c20"], s["a64"], j, view)
                g["share_closed"] = share_closed(rk, bk, s, j, view)
            if "c64" in s:
                g["c64-a64"] = gap(rk, bk, s["c64"], s["a64"], j, view)
            b["lesion"][view] = g
        b["lesion_values"] = {g: {v: [float(rk[x][v][j]) for x in s[g]] for v in VIEWS} for g in s}
        out[key] = b
    return out


def replica(r2, j, v3):
    """Stage 105's kernel, unpadded, against stage 177's V3: ST128SV per view, whole and own part."""
    rows, worst = {}, 0.0
    for lab, v3_name in V3_NAMES.items():
        for key in KEYS:
            for view in VIEWS:
                mine, theirs = float(r2[key][reading(lab, "K")][view][j]), float(v3[key][v3_name][view])
                rows[f"{key} {lab} {view}"] = [mine, theirs]
                worst = max(worst, abs(mine - theirs))
    return {"max_abs": worst, "rows": rows}


def report_from(r2, boot, names, v3):
    j = names.index(LESION)
    readable = {key: np.maximum(r2[key]["image|K"]["T1"], r2[key]["image|K"]["FLAIR"]) >= READABLE for key in KEYS}
    rep = {"measures": len(names),
           "gates": {"readable": {key: int(readable[key].sum()) for key in KEYS}, "replica": replica(r2, j, v3)},
           "blocks": {name: block(r2, boot, readable, j, s) for name, s in sets().items()},
           "lesion_image": {key: {v: float(r2[key]["image|K"][v][j]) for v in VIEWS} for key in KEYS}}
    k_prime_minus_k = {}
    for model in ("c", "ae"):
        a, b = group("1mm", model, 20, "K'"), group("1mm", model, 20, "K")
        k_prime_minus_k[f"{model}20"] = {
            key: {"mean": mean_gap(r2[key], boot[key], a, b, readable[key]),
                  "lesion": {v: gap(r2[key], boot[key], a, b, j, v) for v in VIEWS}} for key in KEYS}
    rep["kprime_minus_k_unpadded_1mm"] = k_prime_minus_k
    kept = ["image|K"] + [x for s in (sets()["1mm_Kprime_64cols"], sets()["2mm_Kprime_64cols"]) for g in s.values()
                          for x in g]
    rep["per_measure"] = {"names": list(names), **{key: {x: {v: np.round(r2[key][x][v], 5).tolist() for v in VIEWS}
                                                         for x in kept} for key in KEYS}}
    return rep


def score(out, a):
    import code_to_code as T
    import own_parts as O
    import panel_check
    import shared_measures as SM

    if (tuple(panel_check.GAMMAS), tuple(panel_check.ALPHAS)) != (GAMMAS, ALPHAS):
        raise SystemExit("panel_check's kernel grid is not this stage's copy")
    reps, ids = A.representations(code_paths(a), {}, [], a.bank2)
    reps = T.with_reduced(dict(reps), labels("1mm", "ae", 64), k=20)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    y_tr, y_he, idx = [], {}, {}
    for key, (k, seed) in KEYS.items():
        t_tr, t_he, _, _ = O.own(x_tr, x_he, k)
        y_tr.append(t_tr)
        y_he[key] = t_he
        idx[key] = A.boot_indices(len(rows_he), seed=seed)
    y_tr, n = np.hstack(y_tr), len(names)
    print(f"{len(rows_tr)} training and {len(rows_he)} held-out subjects, {n} measures", flush=True)
    r2, boot = {key: {} for key in KEYS}, {key: {} for key in KEYS}
    for name, lab, readout, draw in plan():
        _, _, _, tr, he = reps[lab]
        if draw is not None:
            tr, he = pad(tr, he, draw)
        for v, view in enumerate(VIEWS):
            x_train = np.asarray(tr[v][rows_tr], dtype=np.float64)
            x_held = np.asarray(he[v][rows_he], dtype=np.float64)
            if readout == "K":
                pred = A.predict(x_train, x_held, y_tr)["kernel"]
            else:
                pred = TwoStage(x_train, x_held, "ridge").predict(y_tr)[0]
            for i, key in enumerate(KEYS):
                p = pred[:, i * n : (i + 1) * n]
                r2[key].setdefault(name, {})[view] = A.r2(y_he[key], p)
                boot[key][(name, view)] = A.boot_r2(y_he[key], p, idx[key])
        print(f"read {name} ({x_train.shape[1]} columns)", flush=True)
    r2, boot = averaged_draws(r2, boot)
    report = report_from(r2, boot, names, json.loads(Path(a.v3).read_text()))
    report["subjects"] = {"train": len(rows_tr), "heldout": len(rows_he)}
    report["units"] = {k: int(v[1]) for k, v in reps.items()}
    Path(out).write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


# --- the rules (PC) --------------------------------------------------------------------------------------------------


def verdict_l(d):
    if d["point"] >= HOLDS and d["lo"] > 0:
        return "holds"
    if d["point"] <= -CLOSE and d["hi"] < 0:
        return "reverses"
    if abs(d["point"]) <= CLOSE and d["lo"] >= -CLOSE_INTERVAL and d["hi"] <= CLOSE_INTERVAL:
        return "closes"
    if CLOSE < d["point"] < HOLDS and d["lo"] > 0:
        return "partly"
    return "unresolved"


def verdict_w(d):
    if d["point"] >= HELPS and d["lo"] > 0:
        return "helps"
    if d["point"] <= -HELPS and d["hi"] < 0:
        return "hurts"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "no gain"
    return "unresolved"


def verdict_m(d):
    if d["point"] <= -HELPS and d["hi"] < 0:
        return "reconstruction falls behind"
    if d["point"] >= HELPS and d["lo"] > 0:
        return "better"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "no difference"
    return "partly"


def precondition_c(training_dir):
    """Every view of every 64-unit 1 mm autoencoder stopped on patience (and the records are those runs)."""
    for s in SEEDS:
        p = Path(training_dir) / f"training_ae192_u64_s{s}.json"
        if not p.exists():
            return False
        t = json.loads(p.read_text())
        if (t.get("units"), t.get("edge")) != (64, 192):
            return False
        if not all(t["views"][v]["stopped"] == "patience" for v in ("t1", "flair")):
            return False
    return True


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def values_line(b, key, view):
    lv = b[key]["lesion_values"]
    return "; ".join(f"{g} " + "/".join(f"{x:.2f}" for x in lv[g][view]) for g in lv)


def rules(path, training_dir, summary_path=None):
    rep = json.loads(Path(path).read_text())
    c = precondition_c(training_dir)
    rp = rep["gates"]["replica"]["max_abs"] <= REPLICA_TOL
    rd = rep["gates"]["readable"] == READABLE_COUNTS
    ok = c and rp and rd
    prim = rep["blocks"]["1mm_Kprime_64cols"]
    les = prim["own"]["lesion"]
    v = {"C": c, "replica": rp, "readable": rd, "L": verdict_l(les["FLAIR"]["c20-a64"]) if ok else "not read"}
    for key in KEYS:
        v[f"W1_{key}"] = verdict_w(prim[key]["dW"]["ae"]) if ok else "not read"

    def holds(x):
        return "holds" if x else "FAILS"

    lines = [
        "== Stage 180: at 1 mm, 64-unit autoencoders against the 20-unit codes (K′ at 64 columns, 20-unit codes padded)",
        f"   gates: precondition C {holds(c)}; replica of stage 177's V3 (ST128SV, stage 105's kernel, unpadded) max "
        f"|Δ| {rep['gates']['replica']['max_abs']:.4f} {holds(rp)}; readable whole/own "
        f"{rep['gates']['readable']['whole']}/{rep['gates']['readable']['own']} {holds(rd)}",
        f"   rule L, ST128SV's own part, FLAIR: G = contrastive − 64-unit autoencoders {fmt(les['FLAIR']['c20-a64'])}"
        f" -> {v['L']}",
        f"     G20 (against the 20-unit autoencoders) {fmt(les['FLAIR']['c20-a20'])}; share of it closed by width "
        f"{fmt(les['FLAIR']['share_closed'])}",
        f"     per seed, FLAIR: {values_line(prim, 'own', 'FLAIR')}; the 1 mm image .30 (stage 157)",
        f"     described: T1 G {fmt(les['T1']['c20-a64'])}, G20 {fmt(les['T1']['c20-a20'])} ({values_line(prim, 'own', 'T1')});"
        f" whole measure, FLAIR G {fmt(prim['whole']['lesion']['FLAIR']['c20-a64'])},"
        f" G20 {fmt(prim['whole']['lesion']['FLAIR']['c20-a20'])}",
    ]
    for key in KEYS:
        b = prim[key]
        lines.append(f"   rule W1, {key} ({rep['gates']['readable'][key]} readable): 64 − 20 units (padded) "
                     f"{fmt(b['dW']['ae'])} -> {v[f'W1_{key}']}; described: M contrastive 20 "
                     f"{b['M']['c20']['point']:.3f}, autoencoder 20 {b['M']['a20']['point']:.3f}, 64 "
                     f"{b['M']['a64']['point']:.3f}; D 64-unit autoencoder − contrastive {fmt(b['D']['a64-c20'])} "
                     f"({verdict_m(b['D']['a64-c20'])}), at 20 {fmt(b['D']['a20-c20'])}")
    for name, title in (("1mm_K_full_width", "stage 105's kernel at full width"),
                        ("1mm_K_top20", "stage 105's kernel, the 64-unit autoencoders through their top 20 components")):
        b = rep["blocks"][name]
        lines.append(f"   described, {title}: G {fmt(b['own']['lesion']['FLAIR']['c20-a64'])}, G20 "
                     f"{fmt(b['own']['lesion']['FLAIR']['c20-a20'])}; ΔW whole {fmt(b['whole']['dW']['ae'])}, own "
                     f"{fmt(b['own']['dW']['ae'])}")
    b = rep["blocks"]["2mm_Kprime_64cols"]
    lines.append("   described, 2 mm on stage 175's codes, K′ at 64 columns:")
    for key in KEYS:
        lines.append(f"     {key}: ΔW autoencoder {fmt(b[key]['dW']['ae'])}, contrastive {fmt(b[key]['dW']['c'])}; "
                     f"D at 64 {fmt(b[key]['D']['a64-c64'])}, at 20 {fmt(b[key]['D']['a20-c20'])}")
    fl = b["own"]["lesion"]["FLAIR"]
    lines.append(f"     ST128SV own part, FLAIR: c20 − a20 {fmt(fl['c20-a20'])}; c20 − a64 {fmt(fl['c20-a64'])}; "
                 f"c64 − a64 {fmt(fl['c64-a64'])} ({values_line(b, 'own', 'FLAIR')})")
    km = rep["kprime_minus_k_unpadded_1mm"]
    lines.append("   described, K′ − stage 105's kernel on the unpadded 1 mm 20-unit codes: " + "; ".join(
        f"{m} {key} {fmt(km[m][key]['mean'])}" for m in km for key in KEYS))
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    for name in ("exports1", "ae1", "ae1_wide", "exports20", "exports150", "ae20", "ae_wide", "bank2", "anchors",
                 "freesurfer", "manifest", "v3"):
        s.add_argument(f"--{name.replace('_', '-')}", dest=name, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--training", required=True)
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.training, a.summary)


if __name__ == "__main__":
    main()
