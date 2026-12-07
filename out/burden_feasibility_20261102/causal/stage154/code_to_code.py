"""Stage 141 (rules in HANDOFF section 6, written 7 Dec about 09:00, before this code ran and before any result): what
each code predicts of the other, against what another seed of its own recipe predicts. No label enters the test.

    python code_to_code.py synthetic OUT.json [--jobs 16]                    # PC: stage 123's bundles, five folds
    python code_to_code.py adni OUT.json --codes LABEL=EXPORT... --floors LABEL=EXPORT... --charts DIR --bank DIR
                                                                             # cluster, CPU: aggregates only
    python code_to_code.py rules SYNTHETIC.json [--adni ADNI.json] [--summary TXT]           # PC

P(Y | X) is the share of target code Y's variance (one view; Y's units standardized on the fitting subjects; pooled
over units) that stage 105's readout (adni_anchors.predict, stage 139's pinned copy beside this file) predicts from X
on subjects it was not fitted on. The ceiling c(Y) is the median of P(Y | Y') over other seeds Y' of Y's recipe, and
the gap is g = c(Y) - P(Y | X). Views are read separately and averaged. Run from the repo root with
PYTHONPATH=<stage141>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A

HERE = Path(__file__).resolve().parent
VIEWS = ("T1", "FLAIR")
READOUTS = A.READOUTS
FOLDS, FOLD_SEED, BOOT_SEED = 5, 141, 141
PARTNERS = 3  # a code's partners: the next three seeds of its recipe (cyclic)
PREDICTORS = 3  # its predictors: the other objective's code of its own seed and the next two
AE = "ssl_ae_recon_restail_t104_causal_nofield_fixedpos"
C = "ssl_uni_jitter_nopatch_restail_t104_causal_nofield_fixedpos_abl_codebatch_predict1"
WIDTHS = (  # width, autoencoder label and prefix, contrastive label and prefix, seeds (stages 123, 99 and 136)
    ("8", "ae8", f"{AE}_c8_20k_a100", "c8", f"{C}_c8_20k_a100", tuple(range(6, 16))),
    ("10", "ae10", f"{AE}_c10_20k_a100", "p10", f"{C}_c10_20k_a100", tuple(range(66, 76))),
    ("16", "ae16", f"{AE}_c16_20k_a100", "c16", f"{C}_c16_20k_a100", tuple(range(76, 81))),
)
RULE_WIDTHS = ("10", "16")
BURDEN = "burden"
KINDS = ("other", "other+own", "other+burden")  # the other objective's code, alone or with true own parts added
SEES, BLIND, CLOSE = 0.05, 0.02, 0.5  # rule P
MISSES, HOLDS, HOLDS_HI = 0.05, 0.02, 0.05  # rule M
P3 = "adni_codebatch_predict1_c20_20k"
SEEDS_ADNI = (42, 1, 2)
TARGETS = tuple(f"{P3}_s{s}" for s in SEEDS_ADNI)  # stage 90 C's 20-unit codes
AES = ("ae64", "ae16")
WIDTH = 14  # the autoencoders' units; the partners are cut to this many principal components
DESCRIBED_TARGETS = ("adni_codebatch_predict1_c16_20k_s2", "adni_codebatch_predict1_c32_20k_s1",
                     "adni_codebatch_predict1_c16_20k_s2_u11", "adni_codebatch_predict1_c20_20k_s42_u14",
                     "adni_codebatch_predict1_c32_20k_s1_u24")


# --- shared ------------------------------------------------------------------------------------------------------


def standardize(fit, other):
    mean, sd = fit.mean(0), fit.std(0) + 1e-12
    return (fit - mean) / sd, (other - mean) / sd


def pooled(y, p):
    """The share of y's variance predicted, pooled over its columns (about y's own mean)."""
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum())


def boot_pooled(y, p, counts):
    """pooled() on resampled rows: counts is (B, n), each row's multiplicity in each resample."""
    n = counts.sum(1)
    sse = counts @ ((y - p) ** 2).sum(1)
    s1, s2 = counts @ y, counts @ (y**2)
    sst = (s2 - s1**2 / n[:, None]).sum(1)
    return 1.0 - sse / sst


def counts_of(n, boot_n=None, seed=BOOT_SEED):
    idx = A.boot_indices(n, seed=seed)
    if boot_n is not None:
        idx = idx[:boot_n]
    return np.stack([np.bincount(row, minlength=n) for row in idx]).astype(np.float64)


def augment(x, extra):
    """Stage 135's augment, copied unchanged: the code with extra columns, each standardized and scaled to the
    root-mean-square standard deviation of the code's units."""
    x = np.asarray(x)
    extra = np.asarray(extra, dtype=np.float64).reshape(len(x), -1)
    unit = float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64).std(0) ** 2)))
    sd = extra.std(0)
    if np.any(sd == 0) or unit == 0:
        raise ValueError("an added column or the code does not vary")
    return np.column_stack((x, (extra - extra.mean(0)) / sd * unit))


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


# --- part A: synthetic -------------------------------------------------------------------------------------------


def fold_list(n, k=FOLDS, seed=FOLD_SEED):
    return np.array_split(np.random.default_rng(seed).permutation(n), k)


def cross_fit(x, y, folds):
    """P(y | x) per readout, every row predicted by readouts fitted on the other folds (x and y standardized on the
    fitting rows)."""
    n = len(y)
    pred = {ro: np.zeros(y.shape) for ro in READOUTS}
    ys = np.zeros(y.shape)
    for held in folds:
        fit = np.setdiff1d(np.arange(n), held)
        x_fit, x_held = standardize(x[fit], x[held])
        y_fit, y_held = standardize(y[fit], y[held])
        p = A.predict(x_fit, x_held, y_fit)
        for ro in READOUTS:
            pred[ro][held] = p[ro]
        ys[held] = y_held
    return {ro: pooled(ys, pred[ro]) for ro in READOUTS}


def load_width(width, root):
    """One width's codes ({label_seed: {view: array}}), factor names and own parts, through tabular_benchmark's
    loader (it checks that every bundle holds the same rows)."""
    import eval.causal.tabular_benchmark as TB

    _, ae_label, ae_prefix, c_label, c_prefix, seeds = width
    paths = {}
    for s in seeds:
        paths[f"{ae_label}_s{s}"] = str(Path(root) / f"{ae_prefix}_s{s}.npz")
        paths[f"{c_label}_s{s}"] = str(Path(root) / f"{c_prefix}_s{s}.npz")
    _, names, _, arms, identity, own = TB.load_arms(paths, {}, "each", True)
    codes = {}
    for arm in arms.values():
        codes.setdefault(arm["label"], {})[TB.VIEW_NAMES[arm["view"]]] = np.asarray(arm["X"], dtype=np.float64)
    return codes, list(names), own, identity


def tasks_of(width):
    """(side, seed, kind, target, predictor, extra): side C reads a contrastive code, side A an autoencoder."""
    _, ae_label, _, c_label, _, seeds = width
    n, out = len(seeds), []
    for i, s in enumerate(seeds):
        for p in (seeds[(i + j) % n] for j in range(1, PARTNERS + 1)):
            out.append(("C", s, "partner", f"{c_label}_s{s}", f"{c_label}_s{p}", None))
            out.append(("A", s, "partner", f"{ae_label}_s{s}", f"{ae_label}_s{p}", None))
        for t in (seeds[(i + j) % n] for j in range(PREDICTORS)):
            out.append(("C", s, "other", f"{c_label}_s{s}", f"{ae_label}_s{t}", None))
            out.append(("C", s, "other+own", f"{c_label}_s{s}", f"{ae_label}_s{t}", "own"))
            out.append(("C", s, "other+burden", f"{c_label}_s{s}", f"{ae_label}_s{t}", "burden"))
            out.append(("A", s, "other", f"{ae_label}_s{s}", f"{c_label}_s{t}", None))
    return out


def one_task(y_by_view, x_by_view, extra, folds):
    out = {}
    for v in VIEWS:
        x = x_by_view[v] if extra is None else augment(x_by_view[v], extra)
        out[v] = cross_fit(x, y_by_view[v], folds)
    return out


def width_statistics(results):
    """results: [(task, {view: {readout: P}})] for one width. Per side and seed: the medians over partners and over
    predictors (views averaged), the gaps, and their medians over seeds; for side C, the share of the median gap the
    own parts close."""
    per = {}
    for (side, s, kind, *_), by_view in results:
        p = {ro: float(np.mean([by_view[v][ro] for v in VIEWS])) for ro in READOUTS}
        per.setdefault((side, s, kind), []).append(p)
    out = {}
    for side in ("C", "A"):
        seeds = sorted({s for (sd, s, _) in per if sd == side})
        rows = {}
        for s in seeds:
            med = {kind: {ro: float(np.median([p[ro] for p in per[(side, s, kind)]])) for ro in READOUTS}
                   for kind in ("partner",) + KINDS if (side, s, kind) in per}
            rows[str(s)] = {"P": med, "gap": {kind: {ro: med["partner"][ro] - med[kind][ro] for ro in READOUTS}
                                              for kind in KINDS if kind in med}}
        gaps = [rows[str(s)]["gap"]["other"]["kernel"] for s in seeds]
        block = {"seeds": rows, "median_gap": float(np.median(gaps)), "all_above_zero": bool(min(gaps) > 0),
                 "median_gap_linear": float(np.median([rows[str(s)]["gap"]["other"]["linear"] for s in seeds])),
                 "median_partner": float(np.median([rows[str(s)]["P"]["partner"]["kernel"] for s in seeds])),
                 "median_other": float(np.median([rows[str(s)]["P"]["other"]["kernel"] for s in seeds]))}
        for kind in KINDS[1:]:
            if all(kind in rows[str(s)]["gap"] for s in seeds):
                g = float(np.median([rows[str(s)]["gap"][kind]["kernel"] for s in seeds]))
                block[f"median_gap_{kind}"] = g
                block[f"closed_{kind}"] = (block["median_gap"] - g) / block["median_gap"] if block["median_gap"] else None
        out[side] = block
    return out


def synthetic_run(loaded, jobs=1):
    """loaded: {width: (codes, names, own, identity)} -> the report (every P, and each width's statistics)."""
    from joblib import Parallel, delayed, parallel_backend

    report = {"settings": {"folds": FOLDS, "fold_seed": FOLD_SEED, "partners": PARTNERS, "predictors": PREDICTORS,
                           "sees": SEES, "blind": BLIND, "close": CLOSE}, "widths": {}}
    for width in WIDTHS:
        w = width[0]
        if w not in loaded:
            continue
        codes, names, own, identity = loaded[w]
        n = len(next(iter(codes.values()))["T1"])
        folds = fold_list(n)
        extras = {None: None, "own": own, "burden": own[:, [names.index(BURDEN)]]}
        tasks = tasks_of(width)
        with parallel_backend("loky", inner_max_num_threads=1):
            res = Parallel(n_jobs=jobs)(delayed(one_task)(codes[t[3]], codes[t[4]], extras[t[5]], folds) for t in tasks)
        results = list(zip(tasks, res))
        report["widths"][w] = {**width_statistics(results), "subjects": n, "factors": names,
                               "identity": json.loads(json.dumps(identity, default=str)),
                               "P": [{"task": list(map(str, t)), "P": r} for t, r in results]}
        c = report["widths"][w]["C"]
        print(f"width {w}: contrastive from autoencoder, median gap {c['median_gap']:+.3f} (partner "
              f"{c['median_partner']:.3f}, autoencoder {c['median_other']:.3f}); own parts close "
              f"{c.get('closed_other+own')}", flush=True)
    return report


def verdict_p(report):
    blocks = [report["widths"][w]["C"] for w in RULE_WIDTHS]
    if all(b["median_gap"] >= SEES and b["all_above_zero"] and (b.get("closed_other+own") or 0) >= CLOSE
           for b in blocks):
        return "sees it"
    if all(b["median_gap"] < BLIND for b in blocks):
        return "blind"
    return "partly"


# --- part B: ADNI ------------------------------------------------------------------------------------------------


def reduce(train, held, k=WIDTH):
    """The top k principal components of a code (standardized on the training subjects)."""
    z_tr, z_he = standardize(train, held)
    _, _, vt = np.linalg.svd(z_tr, full_matrices=False)
    v = vt[:k].T
    return z_tr @ v, z_he @ v


def read_pair(reps, target, predictor, counts):
    """P(target | predictor) per view and readout on the held-out subjects, and the kernel's resampled values."""
    _, _, _, y_tr, y_he = reps[target]
    _, _, _, x_tr, x_he = reps[predictor]
    point, boot = {}, {}
    for v, view in enumerate(VIEWS):
        yt, yh = standardize(np.asarray(y_tr[v], dtype=np.float64), np.asarray(y_he[v], dtype=np.float64))
        p = A.predict(np.asarray(x_tr[v], dtype=np.float64), np.asarray(x_he[v], dtype=np.float64), yt)
        point[view] = {ro: pooled(yh, p[ro]) for ro in READOUTS}
        boot[view] = boot_pooled(yh, p["kernel"], counts)
    return point, boot


def with_reduced(reps, labels, k=WIDTH):
    """Adds each label's top k components as label@pc{k}."""
    for label in labels:
        kind, _, parent, tr, he = reps[label]
        pairs = [reduce(np.asarray(tr[v], dtype=np.float64), np.asarray(he[v], dtype=np.float64), k)
                 for v in range(len(VIEWS))]
        reps[f"{label}@pc{k}"] = ("reduced", k, label, np.stack([a for a, _ in pairs]), np.stack([b for _, b in pairs]))
    return reps


def gap_block(pairs, boots, target_list, partners_of, predictor):
    """Each target's gap (the median over its partners minus the predictor's P, views averaged) and G, the median
    over targets, with its interval."""
    def mean_views(label_t, label_p, readout="kernel"):
        return float(np.mean([pairs[(label_t, label_p)][v][readout] for v in VIEWS]))

    def mean_boot(label_t, label_p):
        return np.mean([boots[(label_t, label_p)][v] for v in VIEWS], axis=0)

    per, per_boot, lin = {}, [], []
    for t in target_list:
        c = np.median([mean_views(t, p) for p in partners_of[t]])
        c_lin = np.median([mean_views(t, p, "linear") for p in partners_of[t]])
        c_b = np.median([mean_boot(t, p) for p in partners_of[t]], axis=0)
        a, a_b = mean_views(t, predictor), mean_boot(t, predictor)
        per[t] = {"ceiling": float(c), "P": a, "gap": float(c - a)}
        per_boot.append(c_b - a_b)
        lin.append(c_lin - mean_views(t, predictor, "linear"))
    g = float(np.median([per[t]["gap"] for t in target_list]))
    return {"targets": per, "G": summary(g, np.median(per_boot, axis=0)), "G_linear": float(np.median(lin))}


def adni_run(reps, boot_n=None):
    """Every pair the rules and the description read, from representations already loaded."""
    labels = set(reps)
    for t in TARGETS:
        if t not in labels:
            raise SystemExit(f"missing {t}")
    reps = with_reduced(dict(reps), TARGETS)
    n_held = reps[TARGETS[0]][4].shape[1]
    counts = counts_of(n_held, boot_n)
    partners14 = {t: [f"{p}@pc{WIDTH}" for p in TARGETS if p != t] for t in TARGETS}
    partners20 = {t: [p for p in TARGETS if p != t] for t in TARGETS}
    predictors = [x for x in AES + tuple(a + A.UNTRAINED for a in AES) + (f"{P3}_s42{A.UNTRAINED}", "image")
                  if x in reps]
    wanted = set()
    for t in TARGETS:
        wanted |= {(t, p) for p in partners14[t] + partners20[t] + predictors}
    for ae in AES:  # the reverse
        wanted |= {(ae, other) for other in AES if other != ae}
        wanted |= {(ae, t) for t in TARGETS + ("adni_codebatch_predict1_c20_20k_s42_u14",) if t in reps}
    described = [t for t in DESCRIBED_TARGETS if t in reps]
    for t in described:
        wanted |= {(t, x) for x in AES + tuple(f"{p}@pc{WIDTH}" for p in TARGETS)}
    pairs, boots = {}, {}
    for (t, x) in sorted(wanted):
        pairs[(t, x)], boots[(t, x)] = read_pair(reps, t, x, counts)
    report = {"settings": {"width": WIDTH, "boot": int(len(counts)), "misses": MISSES, "holds": HOLDS,
                           "holds_hi": HOLDS_HI},
              "subjects": {"train": int(reps[TARGETS[0]][3].shape[1]), "heldout": int(n_held)},
              "representations": sorted(labels),
              "P": {f"{t} <- {x}": pairs[(t, x)] for (t, x) in sorted(pairs)}}
    report["M"] = {ae: gap_block(pairs, boots, TARGETS, partners14, ae) for ae in AES}
    report["described"] = {
        "full_width_partners": {ae: gap_block(pairs, boots, TARGETS, partners20, ae) for ae in AES},
        "other_predictors": {x: gap_block(pairs, boots, TARGETS, partners14, x) for x in predictors if x not in AES},
        "reverse": {ae: {"partner": [other for other in AES if other != ae][0],
                         **gap_block(pairs, boots, [ae], {ae: [o for o in AES if o != ae]}, TARGETS[0]),
                         "from_each": {t: float(np.mean([pairs[(ae, t)][v]["kernel"] for v in VIEWS]))
                                       for t in TARGETS + ("adni_codebatch_predict1_c20_20k_s42_u14",)
                                       if (ae, t) in pairs}} for ae in AES},
        "other_targets": {},
    }
    for t in described:
        yard = [f"{p}@pc{WIDTH}" for p in TARGETS if not (t.endswith("_u14") and p.endswith("_s42"))]
        report["described"]["other_targets"][t] = {ae: gap_block(pairs, boots, [t], {t: yard}, ae) for ae in AES}
    for ae in AES:
        g = report["M"][ae]["G"]
        print(f"M, {ae}: G {g['point']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]", flush=True)
    return report


def adni(out, codes, floors, chart_dirs, bank, boot_n=None):
    reps, ids = A.representations(codes, floors, chart_dirs, bank)
    print(f"{len(reps)} representations; {len(ids[0])} training and {len(ids[1])} held-out subjects", flush=True)
    report = adni_run(reps, boot_n)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


def verdict_m(report):
    gs = [report["M"][ae]["G"] for ae in AES]
    if all(g["point"] >= MISSES and g["lo"] > 0 for g in gs):
        return "misses some"
    if all(g["point"] <= HOLDS and g["hi"] <= HOLDS_HI for g in gs):
        return "holds it all"
    return "partly"


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def short(label):
    return label.replace("adni_codebatch_predict1_", "").replace(A.UNTRAINED, "@0")


def rules(synthetic_path, adni_path=None, summary_path=None):
    syn = json.loads(Path(synthetic_path).read_text())
    p = verdict_p(syn)
    lines = ["== Stage 141: what each code predicts of the other, against another seed of its recipe (kernel readout)",
             "   A, synthetic (five folds over 1,000 subjects; views averaged): P(contrastive | partner seeds), "
             "P(contrastive | autoencoders), median gap; own parts' closing"]
    for w, b in syn["widths"].items():
        c, a = b["C"], b["A"]
        lines.append(f"     {w:>2} units: partner {c['median_partner']:.3f}, autoencoder {c['median_other']:.3f}, gap "
                     f"{c['median_gap']:+.3f} (every seed above 0: {c['all_above_zero']}); with own parts "
                     f"{c.get('median_gap_other+own', float('nan')):+.3f} (closes {c.get('closed_other+own') or 0:.2f}); "
                     f"burden's alone {c.get('median_gap_other+burden', float('nan')):+.3f}; ridge gap "
                     f"{c['median_gap_linear']:+.3f}")
        lines.append(f"        reverse (autoencoder from contrastive): partner {a['median_partner']:.3f}, contrastive "
                     f"{a['median_other']:.3f}, gap {a['median_gap']:+.3f}")
        lines.append("        gaps per seed: " + ", ".join(f"{s} {r['gap']['other']['kernel']:+.3f}"
                                                         for s, r in c["seeds"].items()))
    lines.append(f"   P: {p}")
    v = {"P": p}
    if adni_path:
        rep = json.loads(Path(adni_path).read_text())
        m = verdict_m(rep)
        read = p == "sees it" or p == "partly"
        sub = rep["subjects"]
        lines.append(f"   B, ADNI ({sub['train']} training and {sub['heldout']} held-out subjects): the 20-unit seeds "
                     f"from each autoencoder, against the other seeds cut to {WIDTH} components")
        for ae in AES:
            blk = rep["M"][ae]
            lines.append(f"     {ae}: G {fmt(blk['G'])}; per seed " + "; ".join(
                f"{short(t)} ceiling {r['ceiling']:.3f}, P {r['P']:.3f}, gap {r['gap']:+.3f}"
                for t, r in blk["targets"].items()) + f"; ridge G {blk['G_linear']:+.3f}")
        verdict = m if read else "not read (P is blind)"
        if p == "partly":
            verdict += " (with a caveat: P is partly)"
        lines.append(f"   M: {verdict}")
        d = rep["described"]
        lines.append("   described, G against the full 20-unit partners: " + "; ".join(
            f"{ae} {fmt(d['full_width_partners'][ae]['G'])}" for ae in AES))
        lines.append("   described, G for other predictors: " + "; ".join(
            f"{short(x)} {fmt(b['G'])}" for x, b in d["other_predictors"].items()))
        for ae in AES:
            r = d["reverse"][ae]
            lines.append(f"   described, the reverse, {ae} from the other autoencoder ({r['partner']}) "
                         f"{r['targets'][ae]['ceiling']:.3f}; from the contrastive codes " + ", ".join(
                             f"{short(t)} {x:.3f}" for t, x in r["from_each"].items()))
        for t, by_ae in d["other_targets"].items():
            lines.append(f"   described, {short(t)} as the target: " + "; ".join(
                f"{ae} gap {fmt(b['G'])} (yardstick {b['targets'][t]['ceiling']:.3f}, {ae} {b['targets'][t]['P']:.3f})"
                for ae, b in by_ae.items()))
        v["M"] = verdict
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("out", type=Path)
    s.add_argument("--root", default=str(HERE.parent), help="where the bundles are (default: causal/)")
    s.add_argument("--jobs", type=int, default=16)
    b = sub.add_parser("adni")
    b.add_argument("out", type=Path)
    b.add_argument("--codes", nargs="+", required=True, metavar="LABEL=EXPORT")
    b.add_argument("--floors", nargs="*", default=[], metavar="LABEL=EXPORT")
    b.add_argument("--charts", nargs="*", default=[])
    b.add_argument("--bank", required=True)
    r = sub.add_parser("rules")
    r.add_argument("synthetic", type=Path)
    r.add_argument("--adni", type=Path)
    r.add_argument("--summary", type=Path)
    a = ap.parse_args()
    if a.cmd == "synthetic":
        loaded = {w[0]: load_width(w, a.root) for w in WIDTHS}
        report = synthetic_run(loaded, a.jobs)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1))
        print("SCORE", a.out, flush=True)
    elif a.cmd == "adni":
        pairs = lambda items: dict(i.split("=", 1) for i in items)  # noqa: E731
        adni(a.out, pairs(a.codes), pairs(a.floors), a.charts, a.bank)
    else:
        rules(a.synthetic, a.adni, a.summary)


if __name__ == "__main__":
    main()
