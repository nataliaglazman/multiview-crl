"""Stage 208 (rules in causal/stage208/NOTES.md, written 14 Dec about 13:00, before this code, its simulation or any
result): do the codes read the hippocampal subfields beyond FreeSurfer's table, and is stage 207's 1 mm-only content
that finer anatomy?

Rule F: Delta_F = M(C1) - M(C2), the 1 mm against the 2 mm contrastive codes on the subfields' parts beyond
FreeSurfer's table (and acquisition). Rule P: P_s = M(J_s) - M(J'_s), the three 2 mm codes with 1 mm seed s added
against the same with that code's subjects shuffled; P the median over s. Stage 187's readout (retrain.read).

  python subfields208.py simulate OUT --null N --power N [--jobs J]                                    # PC
  python subfields208.py score OUT --adni DIR --tables DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster
  python subfields208.py rules SCORE --sim SIM [--summary TXT]                                          # PC

Run with PYTHONPATH=<stage208>:<stage187>:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
Everything written is an aggregate over subjects.
"""

import argparse
import csv
import json
import math
import time
from datetime import date
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
VIEWS = ("T1", "FLAIR")
CORE = ("CA1", "DG", "SUB", "ERC", "BA35", "BA36", "PHC")
SIDES = ("LEFT", "RIGHT")
SUBFIELDS = tuple(f"{s}_{c}" for s in SIDES for c in CORE)
TAU = ("CTX_ENTORHINAL_SUVR", "META_TEMPORAL_SUVR")
ASHS_FILE, TAU_FILE = "ADNI_PICSLASHS_14Dec2026.csv", "ADSP_PHC_PET_Tau_Detailed_14Dec2026.csv"
ASHS_DAYS, TAU_DAYS, QC_MIN, TRACER = 30, 90, 2, "FTP"
ACQUISITION = ("site", "t1_protocol", "flair_protocol", "adni4_protocol", "phase", "field_strength")  # stage 143's
GROUPS = {"C2": "stage131/exports/adni_n4_96_codebatch_predict1_c20_20k_j3_s{}.npz",
          "C1": "stage157/exports/adni_n4_192_codebatch_predict1_c20_20k_j6_s{}.npz",
          "A2": "stage157/ae96_u20_s{}/trained.npz",
          "A1": "stage157/ae192_u20_s{}/trained.npz"}
ALPHAS = np.logspace(-3, 5, 17)
RESAMPLE_SEED, SHUFFLE_SEED = 181, 208
MIN_SUBJECTS, MIN_NULL, MIN_POWER, QUANTILE = 500, 60, 20, 95
FORMS = ("beyond", "whole", "beyond_k")  # the rules read "beyond"; the others are described


# --- the statistic -----------------------------------------------------------------------------------------------------


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def joint(reps, s, shuffle=False, seed=SHUFFLE_SEED):
    """J_s: the three 2 mm contrastive codes with 1 mm seed s added, per view; J'_s with that code's subjects shuffled
    (one permutation over all subjects)."""
    parts = [reps[f"C2_s{t}"] for t in SEEDS] + [reps[f"C1_s{s}"]]
    tr = [np.asarray(p[3], dtype=np.float64) for p in parts]
    he = [np.asarray(p[4], dtype=np.float64) for p in parts]
    if shuffle:
        n = tr[-1].shape[1]
        rows = np.concatenate([tr[-1], he[-1]], axis=1)
        rows = rows[:, np.random.default_rng(seed).permutation(rows.shape[1])]
        tr[-1], he[-1] = rows[:, :n], rows[:, n:]
    tr, he = np.concatenate(tr, axis=2), np.concatenate(he, axis=2)
    return ("joint", tr.shape[2], None, tr, he)


def add_joints(reps):
    for s in SEEDS:
        reps[f"J_s{s}"] = joint(reps, s)
        reps[f"Jx_s{s}"] = joint(reps, s, shuffle=True)
    return reps


def view_mean(r2, lab):
    return np.mean([r2[lab][v]["kernel"] for v in VIEWS], axis=0)


def boot_view_mean(boot, lab):
    return np.mean([boot[(lab, v)] for v in VIEWS], axis=0)


def statistics(r2, boot, cols, groups=("C2", "C1", "A2", "A1")):
    """For the target columns cols: M per group (with its interval) and per seed; Delta_F; P with each P_s; D per
    resolution."""
    import width as W

    out = {"M": {}, "M_seed": {}, "D": {}}
    per = {}
    for g in groups:
        labs = [f"{g}_s{s}" for s in SEEDS if f"{g}_s{s}" in r2]
        if not labs:
            continue
        p, smp = W.per_measure(r2, boot, labs)
        per[g] = (p[cols], smp[:, cols])
        out["M"][g] = summary(p[cols].mean(), smp[:, cols].mean(1))
        out["M_seed"][g] = {lab: float(view_mean(r2, lab)[cols].mean()) for lab in labs}
    if "C1" in per and "C2" in per:
        d, ds = per["C1"][0] - per["C2"][0], per["C1"][1] - per["C2"][1]
        out["delta_F"] = summary(d.mean(), ds.mean(1))
    for a, b, name in (("C2", "A2", "2mm"), ("C1", "A1", "1mm")):
        if a in per and b in per:
            out["D"][name] = summary((per[a][0] - per[b][0]).mean(), (per[a][1] - per[b][1]).mean(1))
    if all(f"J_s{s}" in r2 for s in SEEDS):
        ps = [view_mean(r2, f"J_s{s}")[cols].mean() - view_mean(r2, f"Jx_s{s}")[cols].mean() for s in SEEDS]
        pb = [boot_view_mean(boot, f"J_s{s}")[:, cols].mean(1) - boot_view_mean(boot, f"Jx_s{s}")[:, cols].mean(1)
              for s in SEEDS]
        out["P"] = summary(np.median(ps), np.median(pb, axis=0))
        out["P_seed"] = {str(s): float(p) for s, p in zip(SEEDS, ps)}
    return out


def verdict_f(delta, seeds1, seeds2, m):
    if delta["point"] >= m and delta["lo"] > 0 and min(seeds1) > max(seeds2):
        return "1 mm reads more"
    if delta["point"] <= -m and delta["hi"] < 0 and max(seeds1) < min(seeds2):
        return "1 mm reads less"
    if abs(delta["point"]) < m:
        return "no difference beyond noise"
    return "unresolved"


def verdict_p(p, m):
    if p["point"] >= m and p["lo"] > 0:
        return "carries"
    if p["point"] < m:
        return "does not"
    return "unresolved"


def reading(f, p):
    if f == "1 mm reads more" and p == "carries":
        return "the 1 mm-only content is finer MTL anatomy"
    if p == "carries" and f != "1 mm reads more":
        return "1 mm-only content reads the subfields, but 1 mm as a whole reads them no better"
    if f == "1 mm reads more" and p == "does not":
        return "1 mm reads the subfields better, but not through its own content"
    if f in ("no difference beyond noise", "1 mm reads less") and p == "does not":
        return "not this anatomy"
    return "described as it comes"


# --- targets -----------------------------------------------------------------------------------------------------------


def days(a, b):
    return (date.fromisoformat(str(a)[:10]) - date.fromisoformat(str(b)[:10])).days


def bank_scans(anchors):
    """subject -> (T1 date, T1 image number or None) from stage 105's anchors.csv."""
    out = {}
    with open(anchors, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("t1_date"):
                iid = (r.get("t1_image_id") or "").lstrip("I")
                out[r["subject"]] = (r["t1_date"], int(iid) if iid.isdigit() else None)
    return out


def number(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def match_ashs(path, scans, qc_min=QC_MIN, window=ASHS_DAYS):
    """subject -> {"y": 14 log volumes, "icv": log ASHS ICV, "qc": (left, right), "exact": the row is on the bank's
    T1 image}, for the row nearest the bank T1 date within the window with all core volumes and both sides' QC at least
    qc_min; and the counts at each step."""
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["PTID"] in scans:
                rows.setdefault(r["PTID"], []).append(r)
    counts = {"bank subjects with an ASHS row": len(rows)}
    out, qc_levels = {}, {}
    for s, rs in rows.items():
        t1_date, t1_id = scans[s]
        near = [r for r in rs if r.get("EXAMDATE") and abs(days(r["EXAMDATE"], t1_date)) <= window]
        if not near:
            continue
        r = min(near, key=lambda r: abs(days(r["EXAMDATE"], t1_date)))
        counts["within the window"] = counts.get("within the window", 0) + 1
        y = np.array([number(r[f"{c}_VOL"]) for c in SUBFIELDS])
        icv = number(r.get("ICV"))
        if not (np.all(y > 0) and icv > 0):
            continue
        counts["with all core volumes"] = counts.get("with all core volumes", 0) + 1
        qc = (number(r.get("T2_QC_L")), number(r.get("T2_QC_R")))
        key = f"{min(qc):.0f}" if all(math.isfinite(q) for q in qc) else "unrated"
        qc_levels[key] = qc_levels.get(key, 0) + 1
        if not all(math.isfinite(q) and q >= qc_min for q in qc):
            continue
        exact = t1_id is not None and str(r.get("IMAGEUID_T1", "")).split(".")[0] == str(t1_id)
        out[s] = {"y": np.log(y), "icv": math.log(icv), "qc": qc, "exact": bool(exact)}
    counts["QC at least 2 on both sides"] = len(out)
    counts["of them on the bank's own T1 image"] = sum(v["exact"] for v in out.values())
    return out, counts, qc_levels


def match_tau(path, scans, window=TAU_DAYS):
    """subject -> log SUVR of TAU, from the flortaucipir scan nearest the bank T1 date within the window (image QC 1)."""
    rows = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["PTID"] in scans and r.get("PHC_TRACER") == TRACER and str(r.get("PHC_QC_IMAGE")).strip() == "1":
                rows.setdefault(r["PTID"], []).append(r)
    out = {}
    for s, rs in rows.items():
        near = [r for r in rs if r.get("PHC_SCANDATE") and abs(days(r["PHC_SCANDATE"], scans[s][0])) <= window]
        if not near:
            continue
        r = min(near, key=lambda r: abs(days(r["PHC_SCANDATE"], scans[s][0])))
        y = np.array([number(r[c]) for c in TAU])
        if np.all(y > 0):
            out[s] = np.log(y)
    return out, {"bank subjects with a flortaucipir scan (image QC 1)": len(rows), "within the window": len(out)}


def covariates(all_ids, n_train, anchors, freesurfer, manifest):
    """subject -> FreeSurfer's whole table (stage 138's measures) with log icv; subject -> the acquisition one-hot."""
    import adni_anchors as A
    import adni_audit as AU
    import own_parts as O
    import shared_measures as SM

    values, near, _ = A.load_anchors(anchors, manifest=manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(anchors, freesurfer)
    _, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, list(all_ids[:n_train]), list(all_ids[n_train:]), main)
    table = {}
    for rows, x, offset in ((rows_tr, x_tr, 0), (rows_he, x_he, n_train)):
        for r, row in zip(rows.tolist(), x):
            s = all_ids[offset + r]
            table[s] = np.concatenate([row, [np.log(raw[s][0])]])
    info, _ = AU.subjects(manifest, anchors)
    present = [s for s in all_ids if s in info]
    lab = AU.label_codes(info, present)
    acquisition = dict(zip(present, np.concatenate([AU.one_hot(*lab[k]) for k in ACQUISITION], 1)))
    return table, acquisition


def residualize(y, x, folds):
    """y minus its cross-fitted ridge prediction from x (x standardized on the fitting folds, penalty per column by
    leave-one-out)."""
    from sklearn.linear_model import RidgeCV

    pred = np.zeros_like(y)
    for held in folds:
        fit = np.setdiff1d(np.arange(len(y)), held)
        mean, sd = x[fit].mean(0), x[fit].std(0)
        sd[sd < 1e-8] = 1.0
        model = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit((x[fit] - mean) / sd, y[fit])
        pred[held] = np.asarray(model.predict((x[held] - mean) / sd)).reshape(len(held), y.shape[1])
    return y - pred


def residualize_k(y, x, folds):
    """y minus its cross-fitted K' prediction from x (the nonlinear check)."""
    import recross as RC

    _, pred = RC.cross_predict(x, y, folds, standardize_y=False)
    return y - pred["kernel"]


def rows_of(subjects, ids_train, ids_held):
    """(rows into the training IDs, rows into the held-out IDs, the subjects in that order)."""
    at_tr = {s: i for i, s in enumerate(ids_train)}
    at_he = {s: i for i, s in enumerate(ids_held)}
    tr = sorted(at_tr[s] for s in subjects if s in at_tr)
    he = sorted(at_he[s] for s in subjects if s in at_he)
    return np.array(tr, dtype=int), np.array(he, dtype=int), [ids_train[i] for i in tr] + [ids_held[i] for i in he]


def lr_agreement(y):
    """Per core subfield, the correlation between the left and right columns of y (14 columns, left then right)."""
    k = len(CORE)
    return {c: float(np.corrcoef(y[:, i], y[:, k + i])[0, 1]) for i, c in enumerate(CORE)}


def read_block(reps, rows_tr, rows_he, y, n_cols, names):
    """retrain.read on y (subjects in rows order, targets as columns); the statistics per form (n_cols columns each)."""
    import adni_anchors as A
    import code_to_code as T
    import retrain as RT

    n = len(y)
    folds, idx, idx_he = T.fold_list(n), A.boot_indices(n, seed=RESAMPLE_SEED), \
        A.boot_indices(len(rows_he), seed=RESAMPLE_SEED)
    r2, boot, r2h, _ = RT.read(reps, rows_tr, rows_he, y, folds, idx, idx_he)
    out = {}
    for i, name in enumerate(names):
        cols = np.arange(i * n_cols, (i + 1) * n_cols)
        out[name] = statistics(r2, boot, cols)
        present = [g for g in ("C2", "C1", "A2", "A1") if all(f"{g}_s{s}" in r2 for s in SEEDS)]
        out[name]["per_target"] = {g: [float(x) for x in np.median(
            [view_mean(r2, f"{g}_s{s}")[cols] for s in SEEDS], axis=0)] for g in present}
        out[name]["heldout_M"] = {g: float(np.median([np.mean([np.asarray(r2h[f"{g}_s{s}"][v]["kernel"])[cols].mean()
                                                               for v in VIEWS]) for s in SEEDS])) for g in present}
    return out


def score(out, a):
    import adni_anchors as A
    import code_to_code as T

    t0 = time.time()
    found = {f"{g}_s{s}": str(Path(a.adni) / p.format(s)) for g, p in GROUPS.items() for s in SEEDS}
    reps, (ids_train, ids_held) = A.representations(found, {}, [], None)
    ids_train, ids_held = [str(s) for s in ids_train], [str(s) for s in ids_held]
    print(f"gate I passes: {len(reps)} codes, {len(ids_train)} training and {len(ids_held)} held-out subjects", flush=True)
    add_joints(reps)
    all_ids = ids_train + ids_held
    scans = bank_scans(a.anchors)
    table, acquisition = covariates(np.array(all_ids), len(ids_train), a.anchors, a.freesurfer, a.manifest)
    ashs, counts, qc_levels = match_ashs(Path(a.tables) / ASHS_FILE, scans)
    tau, tau_counts = match_tau(Path(a.tables) / TAU_FILE, scans)
    result = {"subjects": {"bank": len(all_ids), "ashs": counts, "ashs_qc_levels": qc_levels, "tau": tau_counts,
                           "with FreeSurfer's table": len(table), "with acquisition labels": len(acquisition)}}
    keep = [s for s in ashs if s in table and s in acquisition]
    rows_tr, rows_he, order = rows_of(keep, ids_train, ids_held)
    result["subjects"]["subfields (ASHS, table, acquisition)"] = len(order)
    result["subjects"]["subfields: training / held out"] = [len(rows_tr), len(rows_he)]
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"subfields: {len(order)} subjects ({counts}; QC {qc_levels})", flush=True)
    if len(order) < MIN_SUBJECTS:
        result["gate_S"] = False
        Path(out).write_text(json.dumps(result, indent=1))
        raise SystemExit(f"gate S fails: {len(order)} subjects with subfields")
    result["gate_S"] = True
    folds = T.fold_list(len(order))
    y = np.array([ashs[s]["y"] for s in order])
    icv = np.array([[ashs[s]["icv"]] for s in order])
    x = np.hstack([np.array([table[s] for s in order]), icv, np.array([acquisition[s] for s in order])])
    targets = {"beyond": residualize(y, x, folds), "whole": residualize(y, icv, folds),
               "beyond_k": residualize_k(y, x, folds)}
    result["left_right"] = {k: lr_agreement(v) for k, v in targets.items()}
    result["subfields"] = read_block(reps, rows_tr, rows_he, np.hstack([targets[k] for k in FORMS]), len(SUBFIELDS),
                                     FORMS)
    result["seconds"] = {"subfields": time.time() - t0}
    Path(out).write_text(json.dumps(result, indent=1))
    b = result["subfields"]["beyond"]
    print(f"subfields beyond FreeSurfer: M {json.dumps({g: round(m['point'], 4) for g, m in b['M'].items()})}; "
          f"delta_F {b['delta_F']['point']:+.4f}; P {b['P']['point']:+.4f}", flush=True)
    t1 = time.time()
    keep_t = [s for s in tau if s in table and s in acquisition]
    rows_tr, rows_he, order = rows_of(keep_t, ids_train, ids_held)
    result["subjects"]["tau (tau, table, acquisition)"] = len(order)
    if len(order) >= 100:
        folds = T.fold_list(len(order))
        y = np.array([tau[s] for s in order])
        x = np.hstack([np.array([table[s] for s in order]), np.array([acquisition[s] for s in order])])
        result["tau"] = read_block(reps, rows_tr, rows_he, np.hstack([y, residualize(y, x, folds)]), len(TAU),
                                   ("whole", "beyond"))
    result["seconds"]["tau"] = time.time() - t1
    Path(out).write_text(json.dumps(result, indent=1))
    print(f"SCORE {out}", flush=True)


# --- the simulation (PC) -----------------------------------------------------------------------------------------------

SIM_N, SIM_TRAIN = 900, 650
SIM_SPREAD, SIM_ADDED, SIM_EXTRA = 0.6, 0.12, 4  # stage 207's generator: W .86; the 1 mm-only share, its latents
SIM_SPREAD_1MM = 0.7  # the 1 mm seeds' spread, set so their W and X are near stage 207's (.814, .712)
SIM_SIGNAL = 0.115  # the targets' share from the shared content: the 2 mm M about .047 (calibrated about 13:05)
SIGNALS = (0.075, 0.115, 0.17)  # amendment A1: 2 mm M about .017, .047 and .09; the margins come from the level
#                                  whose null M(C2) is nearest the real one
POWER = (0.02, 0.05)
PAIRS = ((0, 0), (0, 1), (1, 1), (2, 3), (4, 4), (5, 6))  # stage 188's curves


def mixing(rng, latent, units):
    q, _ = np.linalg.qr(rng.standard_normal((units, latent)))
    return (q * rng.uniform(0.6, 1.4, latent)).T


def harmonics(c):
    h = np.stack([c[:, i] * c[:, j] for i, j in PAIRS], 1)
    return (h - h.mean(0)) / h.std(0)


def ss(r):
    return float(((r - r.mean(0)) ** 2).sum())


def standardized_cols(z):
    return (z - z.mean(0)) / z.std(0)


def sim_data(rng, signal=SIM_SIGNAL, power=0.0, n=SIM_N, units=20, content=12, own=6, spread1=None, added=None):
    """reps (C2_s*, C1_s*) as retrain.read takes them, and 14 targets: a nonlinear function of the shared content
    (share `signal`), of the 1 mm-only latents (share `power`), and noise."""
    c = rng.standard_normal((n, content))
    seen = [c + 0.3 * rng.standard_normal((n, content)) for _ in range(2)]
    x = rng.standard_normal((n, SIM_EXTRA))
    x_seen = [x + 0.3 * rng.standard_normal((n, SIM_EXTRA)) for _ in range(2)]
    reps = {}
    for res in ("C2", "C1"):
        for s in SEEDS:
            w, h, b, wx = mixing(rng, content, units), mixing(rng, len(PAIRS), units), mixing(rng, own, units), \
                mixing(rng, SIM_EXTRA, units)
            u = rng.standard_normal((n, own))
            sp = (SIM_SPREAD_1MM if spread1 is None else spread1) if res == "C1" else SIM_SPREAD
            views = []
            for v in range(2):
                z = (seen[v] @ w + 0.3 * harmonics(seen[v]) @ h + sp * 0.6 * u @ b
                     + sp * 0.3 * rng.standard_normal((n, units)))
                if res == "C1":
                    t = x_seen[v] @ wx
                    ad = SIM_ADDED if added is None else added
                    z = z + np.sqrt(ad / (1 - ad) * ss(z) / ss(t)) * t
                views.append(z)
            zz = np.stack(views)
            reps[f"{res}_s{s}"] = ("code", units, None, zz[:, :SIM_TRAIN], zz[:, SIM_TRAIN:])
    k = len(SUBFIELDS)
    f = standardized_cols(np.tanh(c @ rng.standard_normal((content, k)) / np.sqrt(content) * 1.5))
    g = standardized_cols(np.tanh(x @ rng.standard_normal((SIM_EXTRA, k)) / np.sqrt(SIM_EXTRA) * 1.5))
    y = np.sqrt(signal) * f + np.sqrt(power) * g + np.sqrt(1 - signal - power) * rng.standard_normal((n, k))
    return add_joints(reps), y


def sim_run(seed, power=0.0, signal=SIM_SIGNAL):
    rng = np.random.default_rng(seed)
    reps, y = sim_data(rng, signal, power, n=SIM_N)
    rows_tr, rows_he = np.arange(SIM_TRAIN), np.arange(SIM_N - SIM_TRAIN)
    st = read_block(reps, rows_tr, rows_he, y, len(SUBFIELDS), ("beyond",))["beyond"]
    return {"seed": seed, "power": power, "M": {g: m["point"] for g, m in st["M"].items()}, "M_seed": st["M_seed"],
            "delta_F": st["delta_F"], "P": st["P"]}


def margins(null):
    return {"m_F": float(np.percentile([abs(r["delta_F"]["point"]) for r in null], QUANTILE)),
            "m_P": float(np.percentile([r["P"]["point"] for r in null], QUANTILE))}


def sim_verdicts(r, m):
    seeds = lambda g: list(r["M_seed"][g].values())  # noqa: E731
    return (verdict_f(r["delta_F"], seeds("C1"), seeds("C2"), m["m_F"]), verdict_p(r["P"], m["m_P"]))


def simulate(out, n_null, n_power, jobs, seed=208):
    """Per signal level: the null runs (the margins) and the power runs; written to OUT as {"levels": [...]}."""
    from joblib import Parallel, delayed, parallel_config

    t = time.time()
    plan = []
    for j, sig in enumerate(SIGNALS):
        plan += [(seed + 100000 * j + i, 0.0, sig) for i in range(n_null)]
        plan += [(seed + 100000 * j + 10000 * (k + 1) + i, p, sig) for k, p in enumerate(POWER) for i in range(n_power)]
    with parallel_config(backend="loky", inner_max_num_threads=2):
        runs = Parallel(n_jobs=jobs)(delayed(sim_run)(s, p, sig) for s, p, sig in plan)
    levels = []
    for j, sig in enumerate(SIGNALS):
        mine = [r for r, (_, _, g) in zip(runs, plan) if g == sig]
        null = [r for r in mine if r["power"] == 0.0]
        lv = {"signal": sig, "null": null, "power": [r for r in mine if r["power"] > 0]}
        lv["null_M"] = {g: float(np.mean([r["M"][g] for r in null])) for g in ("C2", "C1")}
        lv["margins"] = m = margins(null)
        lv["power_summary"] = power_summary(lv)
        levels.append(lv)
        print(f"signal {sig}: null M C2 {lv['null_M']['C2']:.3f} C1 {lv['null_M']['C1']:.3f}; m_F {m['m_F']:.4f}, "
              f"m_P {m['m_P']:.4f}; null delta_F median {np.median([r['delta_F']['point'] for r in null]):+.4f}, "
              f"P median {np.median([r['P']['point'] for r in null]):+.4f}; {lv['power_summary']}", flush=True)
    result = {"n": SIM_N, "spread": SIM_SPREAD, "spread_1mm": SIM_SPREAD_1MM, "added": SIM_ADDED, "levels": levels,
              "seconds": time.time() - t}
    Path(out).write_text(json.dumps(result, indent=1))
    return result


def level_for(sim, m_c2):
    """The simulated level whose null M(C2) is nearest the real M(C2)."""
    return min(sim["levels"], key=lambda lv: abs(lv["null_M"]["C2"] - m_c2))


def power_summary(sim):
    m = sim["margins"]
    out = {"null": {}}
    for r in sim["null"]:
        key = " / ".join(sim_verdicts(r, m))
        out["null"][key] = out["null"].get(key, 0) + 1
    for p in POWER:
        rows = [r for r in sim["power"] if r["power"] == p]
        vs = [sim_verdicts(r, m) for r in rows]
        out[str(p)] = {"runs": len(rows), "F more": float(np.mean([v[0] == "1 mm reads more" for v in vs])) if rows else None,
                       "P carries": float(np.mean([v[1] == "carries" for v in vs])) if rows else None}
    return out


# --- the rules (PC) ----------------------------------------------------------------------------------------------------


def fmt(s):
    return f"{s['point']:+.4f} [{s['lo']:+.4f}, {s['hi']:+.4f}]"


def rules(score_path, sim_path, summary_path=None):
    sc, sim = json.loads(Path(score_path).read_text()), json.loads(Path(sim_path).read_text())
    lines = ["Stage 208 (rules in causal/stage208/NOTES.md)", f"subjects: {json.dumps(sc['subjects'])}"]
    result = {"verdict_F": None, "verdict_P": None, "reading": None}
    small = [(lv["signal"], len(lv["null"]), [lv["power_summary"][str(p)]["runs"] for p in POWER]) for lv in sim["levels"]
             if len(lv["null"]) < MIN_NULL or min(lv["power_summary"][str(p)]["runs"] for p in POWER) < MIN_POWER]
    if small:
        lines.append(f"GATE T FAILS (signal, null runs, power runs: {small}): nothing is read")
        return finish(lines, result, summary_path)
    if not sc.get("gate_S"):
        lines.append("GATE S FAILS: fewer than 500 subjects with subfields; nothing is read")
        return finish(lines, result, summary_path)
    b = sc["subfields"]["beyond"]
    for lv in sim["levels"]:
        lines.append(f"simulation level {lv['signal']} (n {sim['n']}): null M C2 {lv['null_M']['C2']:.3f}; m_F "
                     f"{lv['margins']['m_F']:.4f}, m_P {lv['margins']['m_P']:.4f}; null verdicts {lv['power_summary']['null']}")
        for p in POWER:
            s = lv["power_summary"][str(p)]
            lines.append(f"  power at {p:.2f}: F 'more' {s['F more']:.2f}, P 'carries' {s['P carries']:.2f} ({s['runs']} runs)")
    lv = level_for(sim, b["M"]["C2"]["point"])
    m = lv["margins"]
    lines.append(f"margins from level {lv['signal']} (null M C2 {lv['null_M']['C2']:.3f}, the real "
                 f"{b['M']['C2']['point']:.3f}): m_F {m['m_F']:.4f}, m_P {m['m_P']:.4f}")
    seeds = lambda g: list(b["M_seed"][g].values())  # noqa: E731
    vf = verdict_f(b["delta_F"], seeds("C1"), seeds("C2"), m["m_F"])
    vp = verdict_p(b["P"], m["m_P"])
    result.update({"verdict_F": vf, "verdict_P": vp, "reading": reading(vf, vp), "margins": m,
                   "delta_F": b["delta_F"], "P": b["P"], "M": b["M"]})
    lines.append(f"gates I, S and T pass; subfields: {sc['subjects']['subfields (ASHS, table, acquisition)']} subjects")
    lines.append("subfields beyond FreeSurfer (the rules' form):")
    lines.append("  M " + ", ".join(f"{g} {fmt(v)}" for g, v in b["M"].items()))
    lines.append("  M per seed " + json.dumps({g: [round(x, 4) for x in v.values()] for g, v in b["M_seed"].items()}))
    lines.append(f"  delta_F (C1 - C2) {fmt(b['delta_F'])}")
    lines.append(f"  P {fmt(b['P'])}; per 1 mm seed {json.dumps({k: round(v, 4) for k, v in b['P_seed'].items()})}")
    lines.append(f"RULE F: {vf.upper()}")
    lines.append(f"RULE P: {vp.upper()}")
    lines.append(f"READING: {reading(vf, vp).upper()}")
    lines.append("described:")
    for form in FORMS:
        blk = sc["subfields"][form]
        lines.append(f"  subfields, {form}: M " + ", ".join(f"{g} {v['point']:.4f}" for g, v in blk["M"].items())
                     + f"; delta_F {fmt(blk['delta_F'])}; P {fmt(blk['P'])}; D 2mm {fmt(blk['D']['2mm'])}, "
                       f"1mm {fmt(blk['D']['1mm'])}; held-out M "
                     + json.dumps({g: round(v, 4) for g, v in blk["heldout_M"].items()}))
        lines.append(f"    per target ({', '.join(SUBFIELDS)}):")
        for g, v in blk["per_target"].items():
            lines.append(f"      {g}: " + " ".join(f"{x:+.3f}" for x in v))
        lines.append(f"    left-right agreement of the targets: "
                     + json.dumps({k: round(x, 2) for k, x in sc["left_right"][form].items()}))
    if "tau" in sc:
        for form, blk in sc["tau"].items():
            lines.append(f"  tau, {form} ({sc['subjects']['tau (tau, table, acquisition)']} subjects): M "
                         + ", ".join(f"{g} {v['point']:.4f}" for g, v in blk["M"].items())
                         + f"; delta_F {fmt(blk['delta_F'])}; P {fmt(blk['P'])}; per target "
                         + json.dumps({g: [round(x, 3) for x in v] for g, v in blk["per_target"].items()}))
    lines.append(f"  time: {json.dumps({k: round(v) for k, v in sc.get('seconds', {}).items()})} s")
    return finish(lines, result, summary_path)


def finish(lines, result, summary_path):
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
        Path(summary_path).with_suffix(".json").write_text(json.dumps(result, indent=1))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("out")
    s.add_argument("--null", type=int, default=MIN_NULL)
    s.add_argument("--power", type=int, default=MIN_POWER)
    s.add_argument("--jobs", type=int, default=4)
    sc = sub.add_parser("score")
    sc.add_argument("out")
    for k in ("--adni", "--tables", "--anchors", "--freesurfer", "--manifest"):
        sc.add_argument(k, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--sim", required=True)
    r.add_argument("--summary")
    a = p.parse_args()
    if a.cmd == "simulate":
        simulate(a.out, a.null, a.power, a.jobs)
    elif a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.sim, a.summary)


if __name__ == "__main__":
    main()
