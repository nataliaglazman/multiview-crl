"""Stage 142 (rules in HANDOFF section 6, written 7 Dec about 09:00, before this code ran and before any result): does
one code predict what the other code's prediction of a target leaves?

    python added_value.py synthetic OUT.json [--jobs 16]                    # PC: stage 141's bundles, five folds
    python added_value.py adni OUT.json --codes LABEL=EXPORT... --charts DIR --scans CSV --manifest CSV
        --demographics CSV --apoe CSV --plasma CSV --mmse CSV               # cluster, CPU: aggregates only
    python added_value.py rules SYNTHETIC.json [--adni ADNI.json] [--summary TXT]         # PC

For target t, base code B and added code X (one view): t_B is B's kernel prediction of t (out of fold on the training
subjects, from all of them on the held-out ones); X's kernel readout is fitted to the residual t - t_B and predicts r on
the held-out subjects; dR2(X | B) = R2(t, t_B + r) - R2(t, t_B). Stage 105's readout (adni_anchors.predict, stage
139's pinned copy); the clinical targets through stage 117's committed biomarker_graph.py (pinned copy). Run from the
repo root with PYTHONPATH=<stage142>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import adni_anchors as A

HERE = Path(__file__).resolve().parent
VIEWS = ("T1", "FLAIR")
READOUTS = A.READOUTS
FOLDS, FOLD_SEED, INNER_SEED, BOOT_SEED = 5, 141, 142, 142  # stage 141's outer folds
AE = "ssl_ae_recon_restail_t104_causal_nofield_fixedpos"
C = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1"
WIDTHS = (  # stage 141's 10- and 16-unit groups
    ("10", "ae10", f"{AE}_c10_20k_a100", "p10", f"{C}_c10_20k_a100", tuple(range(66, 76))),
    ("16", "ae16", f"{AE}_c16_20k_a100", "c16", f"{C}_c16_20k_a100", tuple(range(76, 81))),
)
BURDEN = "burden"
SEES, BLIND = 0.05, 0.02  # rule Q
ADDS, NOTHING, NOTHING_INTERVAL = 0.02, 0.01, 0.02  # rule J
AES = ("ae64", "ae16")
CHART = "adni_codebatch_predict1_c20_20k_s42_u14"
PICK = "adni_codebatch_predict1_c20_20k_s42"
RULE_TARGETS = ("mmse", "ptau217", "ab42_40", "nfl", "gfap", "diagnosis", "age")
DESCRIBED_TARGETS = ("apoe4", "male", "education")
DIAGNOSIS = {"CN": 0.0, "MCI": 1.0, "AD": 2.0}


def standardize(fit, other):
    mean, sd = fit.mean(0), fit.std(0) + 1e-12
    return (fit - mean) / sd, (other - mean) / sd


def fold_list(n, k=FOLDS, seed=FOLD_SEED):
    return np.array_split(np.random.default_rng(seed).permutation(n), k)


def r2_cols(t, p):
    return 1.0 - ((t - p) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)


def base_and_added(b_tr, b_he, x_tr, x_he, t_tr):
    """Held-out predictions of t (subjects x targets) from B, and from B then X on B's residual, per readout: B's
    training residuals are out of fold (five inner folds), so X never sees a residual B was fitted on."""
    n = len(t_tr)
    oof = {ro: np.zeros(t_tr.shape) for ro in READOUTS}
    for held in fold_list(n, seed=INNER_SEED):
        fit = np.setdiff1d(np.arange(n), held)
        p = A.predict(b_tr[fit], b_tr[held], t_tr[fit])
        for ro in READOUTS:
            oof[ro][held] = p[ro]
    pb = A.predict(b_tr, b_he, t_tr)
    k = t_tr.shape[1]
    resid = np.column_stack([t_tr - oof["kernel"], t_tr - oof["linear"]])  # one call reads both residuals
    px = A.predict(x_tr, x_he, resid)
    return {"kernel": (pb["kernel"], pb["kernel"] + px["kernel"][:, :k]),
            "linear": (pb["linear"], pb["linear"] + px["linear"][:, k:])}


# --- part A: synthetic -------------------------------------------------------------------------------------------


def synthetic_task(b_by_view, x_by_view, z, folds):
    """dR2 per view, readout and factor over all rows (each predicted from its outer fold's training rows)."""
    out = {}
    for v in VIEWS:
        b, x = b_by_view[v], x_by_view[v]
        pred = {ro: [np.zeros(z.shape), np.zeros(z.shape)] for ro in READOUTS}
        zs = np.zeros(z.shape)
        for held in folds:
            fit = np.setdiff1d(np.arange(len(z)), held)
            b_tr, b_he = standardize(b[fit], b[held])
            x_tr, x_he = standardize(x[fit], x[held])
            t_tr, t_he = standardize(z[fit], z[held])
            res = base_and_added(b_tr, b_he, x_tr, x_he, t_tr)
            for ro in READOUTS:
                pred[ro][0][held], pred[ro][1][held] = res[ro]
            zs[held] = t_he
        out[v] = {ro: {"base": r2_cols(zs, pred[ro][0]).tolist(),
                       "delta": (r2_cols(zs, pred[ro][1]) - r2_cols(zs, pred[ro][0])).tolist()} for ro in READOUTS}
    return out


def synthetic_run(loaded, jobs=1):
    """loaded: {width: (codes, names, z)} -> per width, direction and seed: each factor's dR2 (views averaged)."""
    from joblib import Parallel, delayed, parallel_backend

    report = {"settings": {"folds": FOLDS, "fold_seed": FOLD_SEED, "inner_seed": INNER_SEED, "sees": SEES,
                           "blind": BLIND}, "widths": {}}
    for w, ae_label, _, c_label, _, seeds in WIDTHS:
        if w not in loaded:
            continue
        codes, names, z = loaded[w]
        folds = fold_list(len(z))
        tasks = [(direction, s) for s in seeds for direction in ("C|A", "A|C")]
        pairs = {"C|A": lambda s: (f"{ae_label}_s{s}", f"{c_label}_s{s}"),  # contrastive added to autoencoder
                 "A|C": lambda s: (f"{c_label}_s{s}", f"{ae_label}_s{s}")}
        with parallel_backend("loky", inner_max_num_threads=1):
            res = Parallel(n_jobs=jobs)(delayed(synthetic_task)(codes[pairs[d](s)[0]], codes[pairs[d](s)[1]], z, folds)
                                        for d, s in tasks)
        block = {"factors": names, "C|A": {}, "A|C": {}}
        for (d, s), r in zip(tasks, res):
            block[d][str(s)] = {ro: {key: np.mean([r[v][ro][key] for v in VIEWS], axis=0).tolist()
                                     for key in ("base", "delta")} for ro in READOUTS}
            block[d][str(s)]["by_view"] = r
        b = names.index(BURDEN)
        burden = [block["C|A"][str(s)]["kernel"]["delta"][b] for s in seeds]
        block["burden"] = {"median": float(np.median(burden)), "all_above_zero": bool(min(burden) > 0),
                           "seeds": burden}
        report["widths"][w] = block
        print(f"width {w}: the contrastive code adds {block['burden']['median']:+.3f} to the autoencoder on burden",
              flush=True)
    return report


def verdict_q(report):
    blocks = [report["widths"][w]["burden"] for w in ("10", "16")]
    if all(b["median"] >= SEES and b["all_above_zero"] for b in blocks):
        return "sees it"
    if all(b["median"] < BLIND for b in blocks):
        return "blind"
    return "partly"


# --- part B: ADNI ------------------------------------------------------------------------------------------------


def clinical(scans, manifest, demographics, apoe, plasma, mmse):
    """subject -> {target: value} on the bank's main same-visit subjects (stage 117's loaders, pinned), with counts.
    Diagnosis from the manifest's group column (CN 0, MCI 1, AD 2, as stage 106)."""
    import adni_confounding as K
    import biomarker_graph as G

    main = G.main_subjects(scans, manifest)
    t1 = {s: d for s, (d, _) in main.items()}
    cov = K.covariates_tables(demographics, apoe, scans)
    pl = G.nearest(plasma, t1, G._date("EXAMDATE"), G._plasma_values)
    mm = G.nearest(mmse, t1, G._date("VISDATE", "USERDATE"), G._mmse_value)
    groups = {}
    with open(manifest, newline="") as f:
        for m in csv.DictReader(f):
            g = (m.get("group") or "").strip()
            if m["subject"] in main and g in DIAGNOSIS:
                groups[m["subject"]] = DIAGNOSIS[g]
    values = {}
    for s in main:
        row = {}
        if s in cov:
            row.update(zip(("age", "male", "education", "apoe4"), (float(x) for x in cov[s])))
        if s in pl:
            row.update(zip(("ptau217", "ab42_40", "nfl", "gfap"), pl[s]))
        if s in mm:
            row["mmse"] = mm[s][0]
        if s in groups:
            row["diagnosis"] = groups[s]
        values[s] = {k: v for k, v in row.items() if np.isfinite(v)}
    counts = {t: sum(t in v for v in values.values()) for t in RULE_TARGETS + DESCRIBED_TARGETS}
    return values, {"main": len(main), **counts}


def weighted_delta(t, base, added, counts):
    """dR2 per resample (counts: (B, n) multiplicities): the drop in squared error over the resample's variance."""
    n = counts.sum(1)
    s1, s2 = counts @ t, counts @ (t**2)
    sst = s2 - s1**2 / n
    return (counts @ ((t - base) ** 2) - counts @ ((t - added) ** 2)) / sst


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def adni_run(reps, ids, values, boot_n=None):
    """Every (target, base, added) the rules and the description read."""
    ids_tr, ids_he = (np.asarray(i).astype(str) for i in ids)
    idx = A.boot_indices(len(ids_he), seed=BOOT_SEED)
    if boot_n is not None:
        idx = idx[:boot_n]
    all_counts = np.stack([np.bincount(row, minlength=len(ids_he)) for row in idx]).astype(np.float64)
    adders = [x for x in (CHART, PICK) if x in reps]
    combos = [(ae, x) for ae in AES for x in adders] + [(x, ae) for ae in AES for x in adders]
    report = {"settings": {"boot": int(len(idx)), "adds": ADDS, "nothing": NOTHING,
                           "nothing_interval": NOTHING_INTERVAL, "same_visit_days": 30, "window_days": 180},
              "targets": {}, "subjects": {}}
    samples = {}
    for target in RULE_TARGETS + DESCRIBED_TARGETS:
        rows_tr = np.array([i for i, s in enumerate(ids_tr) if target in values.get(s, {})], dtype=int)
        rows_he = np.array([i for i, s in enumerate(ids_he) if target in values.get(s, {})], dtype=int)
        report["subjects"][target] = {"train": len(rows_tr), "heldout": len(rows_he)}
        if len(rows_tr) < 50 or len(rows_he) < 20:
            continue
        t_tr = np.array([[values[ids_tr[i]][target]] for i in rows_tr])
        t_he = np.array([[values[ids_he[i]][target]] for i in rows_he])
        t_tr, t_he = standardize(t_tr, t_he)
        counts = all_counts[:, rows_he]
        block = {}
        for base, added in combos:
            cell = {}
            for v, view in enumerate(VIEWS):
                b_tr, b_he = (np.asarray(a[v], dtype=np.float64) for a in reps[base][3:5])
                x_tr, x_he = (np.asarray(a[v], dtype=np.float64) for a in reps[added][3:5])
                res = base_and_added(b_tr[rows_tr], b_he[rows_he], x_tr[rows_tr], x_he[rows_he], t_tr)
                cell[view] = {ro: {"base": float(r2_cols(t_he, res[ro][0])[0]),
                                   "delta": float(r2_cols(t_he, res[ro][1])[0] - r2_cols(t_he, res[ro][0])[0])}
                              for ro in READOUTS}
                samples[(target, base, added, view)] = weighted_delta(t_he[:, 0], res["kernel"][0][:, 0],
                                                                      res["kernel"][1][:, 0], counts)
            point = float(np.mean([cell[v]["kernel"]["delta"] for v in VIEWS]))
            boot = np.mean([samples[(target, base, added, v)] for v in VIEWS], axis=0)
            cell["delta"] = summary(point, boot)
            cell["delta_linear"] = float(np.mean([cell[v]["linear"]["delta"] for v in VIEWS]))
            block[f"{added} | {base}"] = cell
        report["targets"][target] = block
        print(f"{target}: {len(rows_tr)} + {len(rows_he)} subjects; " + "; ".join(
            f"{k} {c['delta']['point']:+.3f}" for k, c in block.items() if k.startswith(CHART)), flush=True)
    report["J"] = {}
    for base, added in combos:
        key = f"{added} | {base}"
        have = [t for t in RULE_TARGETS if t in report["targets"]]
        point = float(np.mean([report["targets"][t][key]["delta"]["point"] for t in have]))
        boot = np.mean([np.mean([samples[(t, base, added, v)] for v in VIEWS], axis=0) for t in have], axis=0)
        report["J"][key] = {**summary(point, boot), "targets": have}
    return report


def adni(out, codes, chart_dirs, tables, boot_n=None):
    reps, ids = A.representations(codes, {}, chart_dirs, None)
    values, counts = clinical(*tables)
    print(f"{len(reps)} representations; clinical counts {counts}", flush=True)
    report = adni_run(reps, ids, values, boot_n)
    report["counts"] = counts
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


def verdict_j(report):
    js = [report["J"][f"{CHART} | {ae}"] for ae in AES]
    if all(j["point"] >= ADDS and j["lo"] > 0 for j in js):
        return "the chart adds"
    if all(abs(j["point"]) <= NOTHING and j["lo"] >= -NOTHING_INTERVAL and j["hi"] <= NOTHING_INTERVAL for j in js):
        return "adds nothing"
    return "partly"


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def short(label):
    return label.replace("adni_codebatch_predict1_", "")


def rules(synthetic_path, adni_path=None, summary_path=None):
    syn = json.loads(Path(synthetic_path).read_text())
    q = verdict_q(syn)
    lines = ["== Stage 142: does one code predict what the other's prediction leaves? (kernel readout; dR2)",
             "   A, synthetic (five folds over 1,000 subjects; views averaged): median over seeds of each factor's dR2"]
    for w, b in syn["widths"].items():
        seeds = list(b["C|A"])
        for d, words in (("C|A", "contrastive added to the autoencoder"), ("A|C", "autoencoder added to contrastive")):
            med = np.median([b[d][s]["kernel"]["delta"] for s in seeds], axis=0)
            base = np.median([b[d][s]["kernel"]["base"] for s in seeds], axis=0)
            lines.append(f"     {w:>2} units, {words}: " + "; ".join(
                f"{n} {m:+.3f} (base {x:.2f})" for n, m, x in zip(b["factors"], med, base)))
        lines.append(f"        burden, contrastive added, per seed: " + ", ".join(f"{x:+.3f}" for x in b["burden"]["seeds"]))
    lines.append(f"   Q: {q}")
    v = {"Q": q}
    if adni_path:
        rep = json.loads(Path(adni_path).read_text())
        j = verdict_j(rep)
        lines.append(f"   B, ADNI: mean dR2 over {len(rep['J'][f'{CHART} | {AES[0]}']['targets'])} targets (views "
                     "averaged), with the subjects per target")
        lines.append("     subjects: " + "; ".join(f"{t} {c['train']}+{c['heldout']}" for t, c in rep["subjects"].items()))
        for key, s in rep["J"].items():
            lines.append(f"     {short(key)}: {fmt(s)}")
        verdict = j if q in ("sees it", "partly") else "not read (Q is blind)"
        if q == "partly":
            verdict += " (with a caveat: Q is partly)"
        lines.append(f"   J: {verdict}")
        lines.append("   described, per target: dR2 (chart | autoencoder) and (autoencoder | chart), each code's own R2")
        for t, block in rep["targets"].items():
            cells = []
            for ae in AES:
                fwd, rev = block[f"{CHART} | {ae}"], block[f"{ae} | {CHART}"]
                base_ae = np.mean([fwd[vw]["kernel"]["base"] for vw in VIEWS])
                base_c = np.mean([rev[vw]["kernel"]["base"] for vw in VIEWS])
                cells.append(f"{ae} R2 {base_ae:.2f}, chart R2 {base_c:.2f}, chart adds {fmt(fwd['delta'])}, "
                             f"{ae} adds {fmt(rev['delta'])}")
            lines.append(f"     {t}: " + " | ".join(cells))
        v["J"] = verdict
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    return v


def load_width(width, root):
    import eval.causal.tabular_benchmark as TB

    _, ae_label, ae_prefix, c_label, c_prefix, seeds = width
    paths = {}
    for s in seeds:
        paths[f"{ae_label}_s{s}"] = str(Path(root) / f"{ae_prefix}_s{s}.npz")
        paths[f"{c_label}_s{s}"] = str(Path(root) / f"{c_prefix}_s{s}.npz")
    z, names, _, arms, _, _ = TB.load_arms(paths, {}, "each", True)
    codes = {}
    for arm in arms.values():
        codes.setdefault(arm["label"], {})[TB.VIEW_NAMES[arm["view"]]] = np.asarray(arm["X"], dtype=np.float64)
    return codes, list(names), np.asarray(z, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("out", type=Path)
    s.add_argument("--root", default=str(HERE.parent))
    s.add_argument("--jobs", type=int, default=16)
    b = sub.add_parser("adni")
    b.add_argument("out", type=Path)
    b.add_argument("--codes", nargs="+", required=True, metavar="LABEL=EXPORT")
    b.add_argument("--charts", nargs="*", default=[])
    for name in ("scans", "manifest", "demographics", "apoe", "plasma", "mmse"):
        b.add_argument(f"--{name}", required=True)
    r = sub.add_parser("rules")
    r.add_argument("synthetic", type=Path)
    r.add_argument("--adni", type=Path)
    r.add_argument("--summary", type=Path)
    a = ap.parse_args()
    if a.cmd == "synthetic":
        report = synthetic_run({w[0]: load_width(w, a.root) for w in WIDTHS}, a.jobs)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1))
        print("SCORE", a.out, flush=True)
    elif a.cmd == "adni":
        codes = dict(i.split("=", 1) for i in a.codes)
        adni(a.out, codes, a.charts, (a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse))
    else:
        rules(a.synthetic, a.adni, a.summary)


if __name__ == "__main__":
    main()
