"""Stage 181 (rules in causal/stage181/NOTES.md, written 11 Dec about 08:56, before this code ran and before any of its
results): stage 154's V, stage 157's both-scan gap (part A) and stage 175's width comparison (part B), re-read with
stage 177's ridge-first readout K', cross-fitted over all subjects.

    python recross.py score OUT.json --exports DIR --exports1 DIR --ae-dir157 DIR --ae64 NPZ --ae64s1 NPZ
        --ae64s2 NPZ --ae16 NPZ --bank3 DIR --bank2 DIR --exports20 DIR --exports150 DIR --ae-wide DIR
        --anchors CSV --freesurfer CSV --manifest CSV                                            # cluster, CPU
    python recross.py rules SCORE.json --training DIR [--summary TXT]                           # PC

Pinned beside this file: stage 177's verify.py (K') and its modules, stage 175's width.py. Everything written is an
aggregate over subjects. Run from the repo root with
PYTHONPATH=<stage181>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import both_views as BV
import code_to_code as T
import verify as VF
import width as W

VIEWS = ("T1", "FLAIR")
MODES = ("same", "both")
SEED = 181
S_MARGIN = 0.02
SURVIVES, HALF, PER_SCAN, PER_SCAN_HI = BV.SURVIVES, BV.HALF, BV.PER_SCAN, BV.PER_SCAN_HI


def kprime_columns(kern, y):
    """VF.kernel_ridge_first for every column of y at once: ridge with a penalty per column (leave-one-out), then each
    column's kernel setting by leave-one-out over the same settings in the same order (the first minimum wins)."""
    from sklearn.linear_model import RidgeCV

    x_tr, x_te = kern.design_train[:, 1:], kern.design_test[:, 1:]
    first = RidgeCV(alphas=A.RIDGE_ALPHAS, alpha_per_target=True).fit(x_tr, y)
    resid = y - np.asarray(first.predict(x_tr)).reshape(y.shape)
    settings, errs = [], []
    for g, (lam, vec, _) in kern.kernels.items():
        proj, sq = vec.T @ resid, vec**2
        for a in kern.alphas:
            shrink = lam / (lam + a)
            loo = (resid - vec @ (shrink[:, None] * proj)) / (1 - sq @ shrink)[:, None]
            settings.append((g, a))
            errs.append((loo**2).sum(0))
    best = np.argmin(np.array(errs), axis=0)
    out = np.asarray(first.predict(x_te)).reshape(len(x_te), y.shape[1]).copy()
    for i in np.unique(best):
        cols = np.where(best == i)[0]
        g, a = settings[i]
        lam, vec, k_test = kern.kernels[g]
        beta = vec @ ((vec.T @ resid[:, cols]) / (lam + a)[:, None])
        out[:, cols] += k_test @ beta
    return out


def predict_k(x_train, x_held, y_train):
    """K' and the ridge readout (VF.predict_prime without the old kernel)."""
    import panel_check
    from sklearn.linear_model import RidgeCV

    mean, sd = x_train.mean(0), x_train.std(0) + 1e-12
    ridge = RidgeCV(alphas=A.RIDGE_ALPHAS, alpha_per_target=True).fit((x_train - mean) / sd, y_train)
    kern = panel_check.LooKernel(x_train, x_held)
    linear = np.asarray(ridge.predict((x_held - mean) / sd)).reshape(len(x_held), y_train.shape[1])
    return {"linear": linear, "kernel": kprime_columns(kern, y_train)}


def cross_predict(x, y, folds, standardize_y=True):
    """Every row predicted by K' and ridge fitted on the other folds (x, and y if asked, standardized on the fitting
    rows): (y as scored, {readout: predictions})."""
    n = len(y)
    ys, pred = np.zeros(y.shape), {ro: np.zeros(y.shape) for ro in T.READOUTS}
    for held in folds:
        fit = np.setdiff1d(np.arange(n), held)
        x_fit, x_held = T.standardize(x[fit], x[held])
        y_fit, y_held = T.standardize(y[fit], y[held]) if standardize_y else (y[fit], y[held])
        p = predict_k(x_fit, x_held, y_fit)
        for ro in T.READOUTS:
            pred[ro][held] = p[ro]
        ys[held] = y_held
    return ys, pred


def all_rows(rep, v):
    return np.concatenate([np.asarray(rep[3][v], dtype=np.float64), np.asarray(rep[4][v], dtype=np.float64)])


def cross_pair(reps, t, x, folds, counts, n_train):
    """P(target | predictor) per view, cross-fitted over all subjects: points per readout, the kernel's resamples, and
    the kernel's R2 on the held-out subjects alone."""
    point, boot, held = {}, {}, {}
    for v, view in enumerate(VIEWS):
        ys, pred = cross_predict(all_rows(reps[x], v), all_rows(reps[t], v), folds)
        point[view] = {ro: T.pooled(ys, pred[ro]) for ro in T.READOUTS}
        boot[view] = T.boot_pooled(ys, pred["kernel"], counts)
        held[view] = T.pooled(ys[n_train:], pred["kernel"][n_train:])
    return point, boot, held


def gap_design(reps, targets, same, predictors, folds, counts, n_train):
    """G per predictor in both modes (code_to_code.gap_block), check S, and the held-out G (points)."""
    r = dict(reps)
    for label in {p for ps in same.values() for p in ps} | set(predictors):
        r[label + BV.BOTH] = BV.both(r[label])
    partners = {"same": same, "both": {t: [p + BV.BOTH for p in ps] for t, ps in same.items()}}
    preds = {"same": list(predictors), "both": [p + BV.BOTH for p in predictors]}
    pairs, boots, held = {}, {}, {}
    for m in MODES:
        for t in targets:
            for x in partners[m][t] + preds[m]:
                if (t, x) not in pairs:
                    pairs[(t, x)], boots[(t, x)], held[(t, x)] = cross_pair(r, t, x, folds, counts, n_train)
    out = {"G": {m: {p: T.gap_block(pairs, boots, targets, partners[m], q)["G"] for p, q in zip(predictors, preds[m])}
                 for m in MODES}}

    def held_g(m, q):
        gaps = [np.median([np.mean([held[(t, p)][v] for v in VIEWS]) for p in partners[m][t]])
                - np.mean([held[(t, q)][v] for v in VIEWS]) for t in targets]
        return float(np.median(gaps))

    out["G_heldout"] = {m: {p: held_g(m, q) for p, q in zip(predictors, preds[m])} for m in MODES}
    s = {}
    for t in targets:
        for x in same[t] + list(predictors):
            for view in VIEWS:
                one, two = pairs[(t, x)][view]["kernel"], pairs[(t, x + BV.BOTH)][view]["kernel"]
                s[f"{t} <- {x} | {view}"] = {"one": float(one), "both": float(two), "pass": bool(two >= one - S_MARGIN)}
    out["S"] = s
    out["S_pass"] = all(c["pass"] for c in s.values())
    return out


def part_a(a):
    import new_labels as NL

    reps, ids, one_mm = NL.representations(a)
    n_train, n = len(ids[0]), len(ids[0]) + len(ids[1])
    folds, counts = T.fold_list(n), T.counts_of(n, seed=SEED)
    out = {"subjects": n, "train": n_train, "one_mm_seeds": one_mm}
    r = T.with_reduced(dict(reps), T.TARGETS)
    same = {t: [f"{p}@pc{T.WIDTH}" for p in T.TARGETS if p != t] for t in T.TARGETS}
    out["154"] = gap_design(r, list(T.TARGETS), same, list(T.AES), folds, counts, n_train)
    print(f"A 154: G {json.dumps(out['154']['G'])}; S {out['154']['S_pass']}", flush=True)
    if len(one_mm) >= 2:
        out["157"] = {}
        for res, ae in (("2mm", "ae96u20_s42"), ("1mm", "ae192u20_s42")):
            targets = [f"{res}_s{s}" for s in one_mm]
            r = T.with_reduced(dict(reps), targets, k=20)
            same = {t: [f"{p}@pc20" for p in targets if p != t] for t in targets}
            out["157"][res] = gap_design(r, targets, same, [ae], folds, counts, n_train)
            print(f"A 157 {res}: G {json.dumps(out['157'][res]['G'])}; S {out['157'][res]['S_pass']}", flush=True)
    return out


def part_b(a):
    import own_parts as O
    import shared_measures as SM

    reps, ids = A.representations(W.code_paths(a), {}, [], a.bank2)
    wide = [x for m in ("c", "ae") for w in W.WIDE for x in W.labels(m, w)]
    reps = T.with_reduced(dict(reps), wide, k=20)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    n = len(rows_tr) + len(rows_he)
    folds, idx = T.fold_list(n), A.boot_indices(n, seed=SEED)
    out = {"subjects": {"train": len(rows_tr), "heldout": len(rows_he)}, "measures": len(names)}
    for k in (0, W.RULE_K):
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        y = np.vstack([y_tr, y_he])
        r2, boot = {}, {}
        for label, rep in reps.items():
            for v, view in enumerate(VIEWS):
                x = np.concatenate([np.asarray(rep[3][v], dtype=np.float64)[rows_tr],
                                    np.asarray(rep[4][v], dtype=np.float64)[rows_he]])
                _, pred = cross_predict(x, y, folds, standardize_y=False)
                r2.setdefault(label, {})[view] = {ro: A.r2(y, pred[ro]) for ro in T.READOUTS}
                boot[(label, view)] = A.boot_r2(y, pred["kernel"], idx)
        key = "whole" if k == 0 else "own"
        out[key] = W.statistics(r2, boot, names)
        out[key + "_top20"] = W.statistics(r2, boot, names, reduced=True)
        print(f"B {key}: M {json.dumps({m: round(s['point'], 3) for m, s in out[key]['M'].items()})}", flush=True)
    return out


def score(path, a):
    report = {"readout": "K' cross-fitted over all subjects"}
    report["A"] = part_a(a)
    Path(path).write_text(json.dumps(report, indent=1))
    report["B"] = part_b(a)
    Path(path).write_text(json.dumps(report, indent=1))
    print("SCORE", path, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def verdict_v_prime(design):
    if not design["S_pass"]:
        return "not read (check S fails)"
    gs = {ae: design["G"]["both"][ae] for ae in design["G"]["both"]}
    same = {ae: design["G"]["same"][ae]["point"] for ae in gs}
    if all(g["point"] >= SURVIVES and g["lo"] > 0 and g["point"] >= HALF * same[ae] for ae, g in gs.items()):
        return "survives"
    if all(g["point"] <= PER_SCAN and g["hi"] <= PER_SCAN_HI for g in gs.values()):
        return "per scan only"
    return "partly"


def check_sw(b):
    """Per part, model and wide width: M of the whole code at least M of its top 20 components minus the margin."""
    out = {}
    for key in ("whole", "own"):
        for m in ("c", "ae"):
            for w in W.WIDE:
                full, top = b[key]["M"][f"{m}{w}"]["point"], b[key + "_top20"]["M"][f"{m}{w}"]["point"]
                out[f"{key} {m}{w}"] = {"full": full, "top20": top, "pass": bool(full >= top - S_MARGIN)}
    return out


def rules(path, training_dir, summary_path=None):
    import tempfile

    rep = json.loads(Path(path).read_text())
    a, v = rep["A"], {}
    lines = ["== Stage 181: cross-fitted re-reads with K' (stage 177's ridge-first kernel), all subjects, five folds",
             f"   part A: {a['subjects']} subjects ({a['train']} training); 1 mm contrastive seeds {a['one_mm_seeds']}"]
    d = a["154"]
    v["V_prime"] = verdict_v_prime(d)
    fails = [k for k, c in d["S"].items() if not c["pass"]]
    lines.append(f"   V′ (stage 154's V): {v['V_prime']}; check S {'passes' if d['S_pass'] else 'FAILS: ' + '; '.join(fails)}")
    for m in MODES:
        lines.append(f"     {m:<4}: " + "; ".join(f"{ae} G {VF.fmt(g)} (held-out {d['G_heldout'][m][ae]:+.3f})"
                                              for ae, g in d["G"][m].items()))
    lines.append("     earlier: stage 154 (old kernel, training → new) same .140/.103, both .062/.005; stage 177 (K′, "
                 "training → new) both .069/.014")
    for res, d in a.get("157", {}).items():
        fails = [k for k, c in d["S"].items() if not c["pass"]]
        ok = d["S_pass"]
        v[f"S_157_{res}"] = ok
        lines.append(f"   stage 157's both-scan gap at {res} (described{', provisional' if res == '1mm' else ''}): "
                     f"check S {'passes' if ok else 'FAILS: ' + '; '.join(fails)}")
        for m in MODES:
            for ae, g in d["G"][m].items():
                note = "" if (m == "same" or ok) else " (not read)"
                lines.append(f"     {m:<4}: G {VF.fmt(g)} (held-out {d['G_heldout'][m][ae]:+.3f}){note}")
    lines.append("     earlier: stage 157 (old kernel) 2 mm both .045, 1 mm both −.053; stage 177 (K′, training → new) "
                 ".070, −.001")
    b = rep["B"]
    sw = check_sw(b)
    v["S_w"] = {k: c["pass"] for k, c in sw.items()}
    lines.append(f"   part B ({b['subjects']['train']} + {b['subjects']['heldout']} subjects, {b['measures']} measures): "
                 "check S_w " + "; ".join(f"{k} {c['full']:.3f} vs {c['top20']:.3f} {'ok' if c['pass'] else 'FAILS'}"
                                          for k, c in sw.items()))
    with tempfile.TemporaryDirectory() as tmp:
        bp = Path(tmp) / "b.json"
        bp.write_text(json.dumps(b))
        vb = W.rules(bp, training_dir, Path(tmp) / "b.txt")
        text_b = (Path(tmp) / "b.txt").read_text()
    for key, verdict in vb.items():
        if key == "C":
            v["C"] = verdict
            continue
        parts = key.split("_")  # W_{key}_{m}{w} or M_{key}_{w}
        if parts[0] == "W":
            part, mw = parts[1], parts[2]
            w = int(mw.lstrip("aec"))
            if w in W.WIDE and not sw[f"{part} {mw}"]["pass"]:
                verdict = "not read (check S_w fails)"
        elif parts[0] == "M":
            part, w = parts[1], int(parts[2])
            if w in W.WIDE and not all(sw[f"{part} {m}{w}"]["pass"] for m in ("c", "ae")):
                verdict = "not read (check S_w fails)"
        v[key] = verdict
    lines.append("   stage 175's rules on these readings (before check S_w; the verdicts after it are in rules.json):")
    lines += ["  " + line for line in text_b.splitlines()[1:]]
    lines.append("   verdicts after check S_w: " + "; ".join(f"{k} {x}" for k, x in v.items()
                                                           if k.startswith(("W_", "M_"))))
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
    for name in ("exports", "exports1", "ae_dir157", "ae64", "ae64s1", "ae64s2", "ae16", "bank3", "bank2", "exports20",
                 "exports150", "ae_wide", "anchors", "freesurfer", "manifest"):
        s.add_argument(f"--{name.replace('_', '-')}", dest=name, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--training", required=True)
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        a.ae20 = a.ae_dir157  # width.code_paths reads a.ae20
        score(a.out, a)
    else:
        rules(a.score, a.training, a.summary)


if __name__ == "__main__":
    main()
