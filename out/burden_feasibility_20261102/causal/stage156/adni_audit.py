"""Stage 106 (no training; rules in HANDOFF.md section 6, written 1 Dec 2026 about 22:30, before any of its results):
how wide is ADNI's shared content, and how much of it is the scanner?

    python adni_audit.py bank OUT.json LABEL=BUNDLE...   # A0 (PC): the curve on main-bank codes, |C| = 7
    python adni_audit.py audit OUT.json --exports DIR --manifest CSV --anchors CSV [--jobs N] [--only LABEL...]
    python adni_audit.py read AUDIT.json [--bank BANK.json]

The agreement curve. Each view's code is standardized on the fitting subjects, and CCA between the views (a copy of
chart_check.cca, ridge 1e-3, so that the cluster job needs no torch; a test checks the two agree) is fitted on them.
Each canonical direction is read on the reading subjects as the T1-FLAIR correlation of its variates, with a 95%
bootstrap interval over those subjects (1,000 draws) and a shuffled-pairing null (200 draws, 95th percentile). d.t
counts the directions whose lower bound exceeds t. The largest drop is the largest step between neighbours in the
curve sorted from high to low.

bank: each main-bank bundle's 1,000 test subjects, split at random (seed 0): 600 fit, 400 read.

audit: stage 90's exports (recomputed gauge) under --exports (adni/stage90). Subjects: the manifest's kept subjects
whose row in stage 105's table names the same two scans (adni_anchors.scan_name) and whose views were acquired within
30 days of each other (same visit). The training split fits; validation and test read.
  A   the curve.
  A'  the same after each view's code loses its ridge fit on the one-hot scanner labels (fitted on the fitting
      subjects): site (the subject ID's first three digits; at least 15 subjects), the T1 and FLAIR protocol families
      (the file name's series description; the six commonest of each), phase and field strength (the table's
      FreeSurfer row; at least 15 subjects). Rarer values are pooled.
  A3  A's directions read on held-out subjects whose views are more than a year apart (described).
  B   per view, on every same-visit subject: the balanced accuracy of 5-fold logistic regression (C = 1, stratified)
      for site, both protocol families, the ADNI4 protocol (MSV or ADNI4 in either name), phase, field strength and
      diagnosis, against 100 label shuffles (95th percentile). And each canonical direction's scanner share: the
      5-fold ridge R2 of its variate (the two views' mean) from the one-hot scanner labels.
Nothing per subject is written or printed: no IDs, codes or labels; only curves, intervals, accuracies and counts.
"""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict

CODES = {  # label -> stage 90 export under adni/stage90 (16, 20 and 32 units with code batches; 24 with uniform)
    **{f"c16_s{s}": f"c2/exports/adni_codebatch_predict1_c16_20k_s{s}.npz" for s in (42, 1, 2)},
    **{f"c20_s{s}": f"c/exports/adni_codebatch_predict1_c20_20k_s{s}.npz" for s in (42, 1, 2)},
    "u24_s42": "exports/adni_predict1_c24_20k.npz",
    "u24_s1": "exports/adni_predict1_c24_20k_s1.npz",
    **{f"c32_s{s}": f"c3/exports/adni_codebatch_predict1_c32_20k_s{s}.npz" for s in (42, 1, 2)},
}
VIEWS = ("T1", "FLAIR")
TOLERANCES = ("0.9", "0.8", "0.5")
RIDGE = 1e-3
BOOT, NULL, SHUFFLES = 1000, 200, 100
SAME_VISIT, FAR = 30, 365
MIN_CLASS, TOP_PROTOCOLS, MIN_FAR = 15, 6, 10
BANK_FIT = 600
SCANNER = ("site", "t1_protocol", "flair_protocol", "phase", "field_strength")
AUDITED = ("site", "t1_protocol", "flair_protocol", "adni4_protocol", "phase", "field_strength", "diagnosis")
RULED_SCANNER = ("site", "t1_protocol", "adni4_protocol")  # B1
NAME = re.compile(r"^(?P<subject>\d{3}_S_\d+)_(?P<description>.+?)_(?:\d{14}_)?(?P<series>\d+a?)_RAS\.nii\.gz$")
ALPHAS = np.logspace(-3, 4, 15)


# --- the agreement curve -------------------------------------------------------------------------------------------


def cca(a, b, ridge=RIDGE):  # chart_check.cca, copied (test_adni_audit checks that the two agree)
    a, b = a - a.mean(0), b - b.mean(0)

    def inverse_root(x):
        c = x.T @ x / len(x)
        c += ridge * np.trace(c) / len(c) * np.eye(len(c))
        w, v = np.linalg.eigh(c)
        return (v / np.sqrt(w)) @ v.T

    wa, wb = inverse_root(a), inverse_root(b)
    u, s, vt = np.linalg.svd(wa @ (a.T @ b / len(a)) @ wb)
    return wa @ u, wb @ vt.T, s


def fit_cca(codes):
    """codes (2, n, d) of the fitting subjects -> each view's mean and sd, the CCA weights and training correlations."""
    mean, sd = codes.mean(1, keepdims=True), codes.std(1, keepdims=True)
    sd = np.where(sd > 0, sd, 1.0)
    z = (codes - mean) / sd
    wa, wb, rho = cca(z[0], z[1])
    return {"mean": mean, "sd": sd, "w": (wa, wb), "rho": rho}


def variates(model, codes):
    z = (codes - model["mean"]) / model["sd"]
    return z[0] @ model["w"][0], z[1] @ model["w"][1]


def corr_columns(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0))


def curve(xa, xb, rng):
    """Each direction's agreement on the reading subjects (training order), its bootstrap interval and shuffled-pairing
    null; the counts above each tolerance and above the null; the largest drop of the sorted curve."""
    n = len(xa)
    point = corr_columns(xa, xb)
    boots = np.array([corr_columns(xa[i], xb[i]) for i in (rng.integers(0, n, n) for _ in range(BOOT))])
    null = np.array([np.abs(corr_columns(xa, xb[rng.permutation(n)])) for _ in range(NULL)])
    low, high = np.percentile(boots, 2.5, 0), np.percentile(boots, 97.5, 0)
    null95 = np.percentile(null, 95, 0)
    ordered = np.sort(point)[::-1]
    drops = -np.diff(ordered)
    k = int(np.argmax(drops)) if len(drops) else 0
    return {
        "subjects": int(n),
        "held": point.tolist(),
        "low": low.tolist(),
        "high": high.tolist(),
        "null95": null95.tolist(),
        "d": {t: int((low > float(t)).sum()) for t in TOLERANCES},
        "d_point": {t: int((point > float(t)).sum()) for t in TOLERANCES},
        "above_null": int((low > null95).sum()),
        "largest_drop": float(drops[k]) if len(drops) else 0.0,
        "drop_after": k + 1,
        "after_drop_max": float(ordered[k + 1 :].max()) if len(drops) else 0.0,
    }


def bank(out, pairs):
    """A0: the curve on each main-bank bundle (LABEL=PATH), 600 test subjects fitting and the rest reading."""
    report = {}
    for pair in pairs:
        label, path = pair.split("=", 1)
        d = np.load(path, allow_pickle=True)
        codes = np.stack([d["emb_view1"], d["emb_view2"]]).astype(np.float64)
        order = np.random.default_rng(0).permutation(codes.shape[1])
        fit, read = order[:BANK_FIT], order[BANK_FIT:]
        model = fit_cca(codes[:, fit])
        row = curve(*variates(model, codes[:, read]), np.random.default_rng(0))
        report[label] = {"units": int(codes.shape[2]), "fit": len(fit), "train_rho": model["rho"].tolist(), **row}
        print(f"{label}: d.9/.8/.5 {row['d']['0.9']}/{row['d']['0.8']}/{row['d']['0.5']} of {codes.shape[2]}; largest "
              f"drop {row['largest_drop']:.3f} after {row['drop_after']}", flush=True)
    out.write_text(json.dumps(report, indent=1) + "\n")


# --- ADNI's subjects and labels (cluster) --------------------------------------------------------------------------


def scan_name(file_name):  # adni_anchors.scan_name, on the file's own name (test_adni_audit checks that they agree)
    return re.sub(r"(_brain_stripped|_brain)?\.nii\.gz$", ".nii.gz", Path(file_name).name)


def family(file_name):
    m = NAME.match(scan_name(file_name))
    return re.sub(r"_+", "_", m["description"]).strip("_").lower() if m else "unparsed"


def subjects(manifest, anchors):
    """subject -> visit class (same, between, far or unknown) and labels, for each kept manifest subject whose table row
    names the same two scans; and the selection counts."""
    with open(anchors, newline="") as f:
        table = {r["subject"]: r for r in csv.DictReader(f)}
    info, counts = {}, Counter()
    with open(manifest, newline="") as f:
        for m in csv.DictReader(f):
            if str(m.get("excluded", "0")) not in ("0", ""):
                continue
            t = table.get(m["subject"])
            if t is None:
                counts["kept, not in the table"] += 1
                continue
            if (scan_name(t["t1_file"]), scan_name(t["flair_file"])) != (
                scan_name(m["t1_file"]),
                scan_name(m["flair_file"]),
            ):
                counts["kept, the table names other scans"] += 1
                continue
            counts["kept, same scans"] += 1
            gap = (t.get("pair_gap_days") or "").strip()
            gap = float(gap) if gap else None
            visit = "unknown" if gap is None else "same" if gap <= SAME_VISIT else "far" if gap > FAR else "between"
            counts[f"same scans, visit {visit}"] += 1
            t1, flair = family(m["t1_file"]), family(m["flair_file"])
            info[m["subject"]] = {
                "visit": visit,
                "site": m["subject"][:3],
                "t1_protocol": t1,
                "flair_protocol": flair,
                "adni4_protocol": "ADNI4" if re.search(r"msv|adni4", f"{t1} {flair}") else "earlier",
                "phase": (t.get("phase") or "").strip() or None,
                "field_strength": (t.get("field_strength") or "").strip() or None,
                "diagnosis": (m.get("group") or "").strip() or None,
            }
    return info, counts


def classes(values, name):
    """The classes a label keeps: a protocol family's six commonest; otherwise values with at least MIN_CLASS."""
    counts = Counter(v for v in values if v is not None and v != "unparsed")
    if name in ("t1_protocol", "flair_protocol"):
        return sorted(v for v, _ in counts.most_common(TOP_PROTOCOLS))
    return sorted(v for v, n in counts.items() if n >= MIN_CLASS)


def label_codes(info, ids):
    """name -> (class index per subject, -1 outside the kept classes; the kept classes)."""
    out = {}
    for name in AUDITED:
        values = [info[s][name] for s in ids]
        keep = classes(values, name)
        index = {v: i for i, v in enumerate(keep)}
        out[name] = (np.array([index.get(v, -1) for v in values]), keep)
    return out


def one_hot(codes, keep):
    x = np.zeros((len(codes), len(keep) + 1))
    x[np.arange(len(codes)), np.where(codes >= 0, codes, len(keep))] = 1
    return x


def design(lab, names=SCANNER):
    return np.concatenate([one_hot(*lab[k]) for k in names], 1)


def remove(codes, x, fit):
    """Each view's code (2, n, d) minus its ridge fit on x, fitted on the rows in ``fit``."""
    out = np.empty_like(codes)
    for v in range(2):
        model = RidgeCV(alphas=ALPHAS).fit(x[fit], codes[v][fit])
        out[v] = codes[v] - model.predict(x)
    return out


def balanced(x, y, seed=0):
    keep = y >= 0
    x, y = x[keep], y[keep]
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    pred = cross_val_predict(LogisticRegression(C=1.0, max_iter=2000), x, y, cv=folds)
    return float(balanced_accuracy_score(y, pred))


def shuffled(y, rng):
    out = y.copy()
    keep = np.flatnonzero(y >= 0)
    out[keep] = y[rng.permutation(keep)]
    return out


def audit_view(x, lab, rng, jobs):
    """Balanced accuracy of each label from one view's code, against its label shuffles."""
    names = [n for n in AUDITED if len(lab[n][1]) >= 2]
    tasks = [lab[n][0] for n in names] + [shuffled(lab[n][0], rng) for n in names for _ in range(SHUFFLES)]
    scores = Parallel(n_jobs=jobs)(delayed(balanced)(x, y) for y in tasks)
    out = {}
    for i, n in enumerate(names):
        y, keep = lab[n]
        null = scores[len(names) + i * SHUFFLES : len(names) + (i + 1) * SHUFFLES]
        out[n] = {
            "balanced_accuracy": scores[i],
            "null95": float(np.percentile(null, 95)),
            "chance": 1 / len(keep),
            "classes": len(keep),
            "subjects": int((y >= 0).sum()),
        }
    for n in AUDITED:
        if n not in out:
            out[n] = {"skipped": "fewer than two classes", "classes": len(lab[n][1])}
    return out


def shares(values, x):
    """Each column's 5-fold ridge R2 from x."""
    folds = KFold(5, shuffle=True, random_state=0)
    pred = np.asarray(cross_val_predict(RidgeCV(alphas=ALPHAS), x, values, cv=folds))
    return (1 - ((values - pred) ** 2).mean(0) / values.var(0)).tolist()


def audit_code(path, info, jobs):
    d = np.load(path, allow_pickle=True)
    splits = [s for s in ("train", "val", "test") if f"code_{s}" in d.files]
    ids = [str(v) for s in splits for v in d[f"ids_{s}"]]
    codes = np.concatenate([d[f"code_{s}"] for s in splits], axis=1).astype(np.float64)
    if codes.shape[1] != len(ids):
        raise SystemExit(f"{path.name}: {codes.shape[1]} codes for {len(ids)} IDs")
    split = np.concatenate([[s] * len(d[f"ids_{s}"]) for s in splits])
    visit = np.array([info[s]["visit"] if s in info else "left out" for s in ids])
    held = split != "train"
    same = visit == "same"
    fit, read, far = same & ~held, same & held, (visit == "far") & held
    counts = {"export": len(ids), "left out by the table check": int((visit == "left out").sum()),
              "same visit": int(same.sum()), "fit": int(fit.sum()), "read": int(read.sum()),
              "held out, views more than a year apart": int(far.sum()),
              "held out, between": int(((visit == "between") & held).sum()),
              "held out, visit unknown": int(((visit == "unknown") & held).sum())}
    rng = np.random.default_rng(0)
    model = fit_cca(codes[:, fit])
    row = {"units": int(codes.shape[2]), "counts": counts, "train_rho": model["rho"].tolist()}
    row["A"] = curve(*variates(model, codes[:, read]), rng)
    if far.sum() >= MIN_FAR:
        row["A3_far"] = curve(*variates(model, codes[:, far]), rng)
    else:
        row["A3_far"] = {"subjects": int(far.sum()), "skipped": f"fewer than {MIN_FAR}"}
    # A': the scanner removed, on the same-visit subjects
    same_ids = [s for s, keep in zip(ids, same) if keep]
    lab = label_codes(info, same_ids)
    x = design(lab)
    fit_s, read_s = fit[same], read[same]
    resid = remove(codes[:, same], x, fit_s)
    model_r = fit_cca(resid[:, fit_s])
    row["A_scanner_removed"] = curve(*variates(model_r, resid[:, read_s]), rng)
    row["A_scanner_removed"]["design_columns"] = int(x.shape[1])
    # B: what each view's code reads, and each canonical direction's scanner share
    z = codes[:, same]
    z = (z - z.mean(1, keepdims=True)) / np.where(z.std(1, keepdims=True) > 0, z.std(1, keepdims=True), 1.0)
    row["B"] = {VIEWS[v]: audit_view(z[v], lab, rng, jobs) for v in range(2)}
    xa, xb = variates(model, codes[:, same])
    mean_variate = (xa + xb) / 2
    row["B"]["scanner_share"] = shares(mean_variate, x)
    row["B"]["diagnosis_share"] = shares(mean_variate, one_hot(*lab["diagnosis"]))
    row["labels"] = {n: {"classes": len(lab[n][1]), "subjects": int((lab[n][0] >= 0).sum())} for n in AUDITED}
    row["labels"]["protocol_families"] = {n: lab[n][1] for n in ("t1_protocol", "flair_protocol")}
    row["labels"]["phases"] = lab["phase"][1]
    row["labels"]["field_strengths"] = lab["field_strength"][1]
    row["labels"]["diagnoses"] = lab["diagnosis"][1]
    return row


def audit(out, exports, manifest, anchors, jobs, only=None):
    info, counts = subjects(manifest, anchors)
    report = {"selection": dict(sorted(counts.items())), "codes": {}}
    print("selection: " + "; ".join(f"{k} {v}" for k, v in sorted(counts.items())), flush=True)
    for label, rel in CODES.items():
        if only and label not in only:
            continue
        path = Path(exports) / rel
        if not path.exists():
            print(f"{label}: no export at {rel}", flush=True)
            continue
        row = audit_code(path, info, jobs)
        report["codes"][label] = row
        a, r, b = row["A"], row["A_scanner_removed"], row["B"]
        print(f"{label}: d.9/.8/.5 {a['d']['0.9']}/{a['d']['0.8']}/{a['d']['0.5']} of {row['units']} (scanner removed "
              f"{r['d']['0.9']}/{r['d']['0.8']}/{r['d']['0.5']}); largest drop {a['largest_drop']:.3f} after "
              f"{a['drop_after']}; site {accuracy(b, 'T1', 'site')} / {accuracy(b, 'FLAIR', 'site')}", flush=True)
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
    Path(out).write_text(json.dumps(report, indent=1) + "\n")


# --- the rules and the summary -------------------------------------------------------------------------------------


def accuracy(b, view, name):
    cell = b[view].get(name, {})
    return f"{cell['balanced_accuracy']:.2f}" if "balanced_accuracy" in cell else "-"


def margin(row, name, view):
    cell = row["B"][view].get(name, {})
    return cell["balanced_accuracy"] - cell["null95"] if "balanced_accuracy" in cell else float("nan")


def width_of(label):
    return int(re.match(r"^[a-z]+(\d+)_", label).group(1))


def rule_a0(bank_report):
    by = {w: [r["d"]["0.8"] for k, r in bank_report.items() if k.startswith("w") and width_of(k) == w]
          for w in (16, 24, 32)}
    if any(len(v) < 5 for v in by.values()):
        return {"verdict": "incomplete", "d8": by}
    near = {w: sum(6 <= v <= 8 for v in values) for w, values in by.items()}
    median32 = float(np.median(by[32]))
    verdict = "works" if all(n >= 4 for n in near.values()) else "fails" if median32 >= 12 else "unresolved"
    return {"verdict": verdict, "d8": by, "within_6_8": near, "median_d8_32": median32}


def rule_a1(codes):
    rows = [codes[k]["A"] for k in ("c32_s42", "c32_s1", "c32_s2") if k in codes]
    if len(rows) < 3:
        return {"verdict": "incomplete", "codes": len(rows)}
    gap = sum(a["largest_drop"] >= 0.20 and a["after_drop_max"] < 0.5 for a in rows)
    smooth = sum(a["largest_drop"] < 0.10 for a in rows)
    verdict = "gap" if gap >= 2 else "continuum" if smooth >= 2 else "unresolved"
    return {"verdict": verdict, "gap": gap, "smooth": smooth, "drops": [a["largest_drop"] for a in rows]}


def rule_a2(codes):
    keys = [k for k in ("c20_s42", "c20_s1", "c20_s2") if k in codes]
    if len(keys) < 3:
        return {"verdict": "incomplete", "codes": len(keys)}
    falls = [codes[k]["A"]["d"]["0.8"] - codes[k]["A_scanner_removed"]["d"]["0.8"] for k in keys]
    verdict = ("works" if sum(f >= 3 for f in falls) >= 2 else "fails" if sum(f <= 1 for f in falls) >= 2
               else "unresolved")
    return {"verdict": verdict, "falls": falls}


def rule_b1(codes):
    keys = [k for k in ("c20_s42", "c20_s1", "c20_s2") if k in codes]
    if len(keys) < 3:
        return {"verdict": "incomplete", "codes": len(keys)}
    works = sum(any(all(margin(codes[k], n, v) >= 0.10 for v in VIEWS) for n in RULED_SCANNER) for k in keys)
    fails = sum(all(all(margin(codes[k], n, v) < 0.05 for v in VIEWS) for n in RULED_SCANNER) for k in keys)
    verdict = "works" if works >= 2 else "fails" if fails >= 2 else "unresolved"
    return {"verdict": verdict, "works_in": works, "fails_in": fails}


def fmt(values):
    return " ".join(f"{v:.2f}" for v in values)


def read(audit_path=None, bank_path=None):
    lines = ["Stage 106: how wide is ADNI's shared content, and how much of it is the scanner?", ""]
    if bank_path:
        b = json.loads(Path(bank_path).read_text())
        r = rule_a0(b)
        lines.append(f"A0, can the curve find |C| = 7 on the main bank? {r['verdict']} (d.8 at 16 / 24 / 32 units: "
                     + "; ".join(f"{w}: {', '.join(map(str, v))}" for w, v in r["d8"].items()) + ")")
        lines.append("  per code: d.9 / d.8 / d.5 of the width (lower bounds); above null; largest drop (after "
                     "direction k); the curve, sorted")
        for label, row in b.items():
            lines.append(f"  {label:8s} {row['d']['0.9']:2d} / {row['d']['0.8']:2d} / {row['d']['0.5']:2d} of "
                         f"{row['units']:2d}; null {row['above_null']:2d}; drop {row['largest_drop']:.3f} after "
                         f"{row['drop_after']}")
            lines.append(f"           {fmt(sorted(row['held'], reverse=True))}")
        lines.append("")
    if audit_path:
        a = json.loads(Path(audit_path).read_text())
        codes = a["codes"]
        r1, r2, rb = rule_a1(codes), rule_a2(codes), rule_b1(codes)
        lines += [
            "selection (kept bank subjects): " + "; ".join(f"{k} {v}" for k, v in a["selection"].items()),
            "",
            f"A1, does ADNI's curve have a gap (32 units)? {r1['verdict']}"
            + (f" (largest drops {fmt(r1['drops'])})" if "drops" in r1 else ""),
            f"A2, is part of the shared content the scanner (20 units)? {r2['verdict']}"
            + (f" (d.8 falls by {', '.join(map(str, r2['falls']))})" if "falls" in r2 else ""),
            f"B1, do the codes read the scanner (20 units)? {rb['verdict']}"
            + (f" (works in {rb['works_in']}, fails in {rb['fails_in']} of 3)" if "works_in" in rb else ""),
            "",
            "A, same-visit subjects: d.9 / d.8 / d.5 (lower bounds; scanner removed in brackets); above null; largest "
            "drop (after direction k); fitting / reading subjects; the curve, sorted",
        ]
        for label, row in codes.items():
            x, y, c = row["A"], row["A_scanner_removed"], row["counts"]
            dims = " / ".join(f"{x['d'][t]} ({y['d'][t]})" for t in TOLERANCES)
            lines.append(f"  {label:8s} {row['units']:2d} units: {dims}; null {x['above_null']} ({y['above_null']}); "
                         f"drop {x['largest_drop']:.3f} after {x['drop_after']}; {c['fit']} / {c['read']}")
            lines.append(f"           {fmt(sorted(x['held'], reverse=True))}")
            lines.append(f"           scanner removed: {fmt(sorted(y['held'], reverse=True))}")
        lines += ["", "A3, held-out views more than a year apart, A's directions in training order (same visit -> "
                  "apart)"]
        for label, row in codes.items():
            f = row["A3_far"]
            if "held" not in f:
                lines.append(f"  {label:8s} {f['subjects']} subjects: {f['skipped']}")
                continue
            same, apart = np.array(row["A"]["held"]), np.array(f["held"])
            lines.append(f"  {label:8s} {f['subjects']} subjects; mean change {np.mean(apart - same):+.3f}; first five "
                         f"{np.mean(apart[:5] - same[:5]):+.3f}; d.8 {row['A']['d']['0.8']} -> {f['d']['0.8']}")
            lines.append(f"           same  {fmt(same)}")
            lines.append(f"           apart {fmt(apart)}")
        lines += ["", "B, balanced accuracy T1 / FLAIR (null 95th percentile, T1 / FLAIR; chance; classes)"]
        for label, row in codes.items():
            lines.append(f"  {label}")
            for n in AUDITED:
                t, fl = row["B"]["T1"][n], row["B"]["FLAIR"][n]
                if "balanced_accuracy" not in t:
                    lines.append(f"    {n:15s} {t['skipped']}")
                    continue
                lines.append(f"    {n:15s} {t['balanced_accuracy']:.2f} / {fl['balanced_accuracy']:.2f} "
                             f"({t['null95']:.2f} / {fl['null95']:.2f}; {t['chance']:.2f}; {t['classes']})")
            share = row["B"]["scanner_share"]
            lines.append(f"    scanner share per direction (training order): {fmt(share)}; at least .30: "
                         f"{sum(v >= 0.30 for v in share)}")
            lines.append(f"    diagnosis share per direction: {fmt(row['B']['diagnosis_share'])}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    return text


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bank")
    b.add_argument("out", type=Path)
    b.add_argument("pairs", nargs="+")
    a = sub.add_parser("audit")
    a.add_argument("out", type=Path)
    a.add_argument("--exports", type=Path, required=True)
    a.add_argument("--manifest", type=Path, required=True)
    a.add_argument("--anchors", type=Path, required=True)
    a.add_argument("--jobs", type=int, default=4)
    a.add_argument("--only", nargs="*", default=None)
    r = sub.add_parser("read")
    r.add_argument("audit", type=Path, nargs="?")
    r.add_argument("--bank", type=Path)
    args = p.parse_args()
    if args.command == "bank":
        bank(args.out, args.pairs)
    elif args.command == "audit":
        audit(args.out, args.exports, args.manifest, args.anchors, args.jobs, args.only)
    else:
        read(args.audit, args.bank)


if __name__ == "__main__":
    main()
