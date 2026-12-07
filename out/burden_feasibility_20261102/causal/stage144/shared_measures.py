"""Stage 138 (rules in HANDOFF section 6, written 6 Dec about 20:20, before this code ran and before any result): ADNI's
codes against FreeSurfer's whole table (UCSFFSX7), on stage 134's representations.

    python shared_measures.py score OUT.json --anchors CSV --freesurfer CSV --manifest CSV --codes LABEL=EXPORT...
        --floors LABEL=EXPORT... --charts DIR --bank DIR [--stage134 SCORE.json]   # cluster, CPU: aggregates only
    python shared_measures.py rules SCORE.json [--summary TXT]                       # PC

score reads every UCSFFSX7 measure of four families (subcortical volumes ST..SV, cortical volumes ST..CV, thickness
ST..TA, area ST..SA) from the FreeSurfer row stage 105's table matched to each subject (fs_imageuid), on stage 105's
main subjects, residualized on log ICV. Each representation's T1 and FLAIR code is read with stage 105's readout
(adni_anchors.predict, the pinned copy beside this file). It writes R2 per measure, representation, view and readout,
the rules' statistics with paired-bootstrap intervals, cross-view transfer and the replica of stage 134's seven
anchors: nothing per subject. Run from the repo root with
PYTHONPATH=<stage138>:<stage90>:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

import adni_anchors as A

ICV = "ST10CV"
FAMILIES = {"SV": "subcortical volume", "CV": "cortical volume", "TA": "cortical thickness", "SA": "cortical area"}
CORTICAL = ("CV", "TA", "SA")
VOLUMES = ("SV", "CV")
LOBE_QC = ("TEMPQC", "FRONTQC", "PARQC", "INSULAQC", "OCCQC")
SUBCORTICAL_QC = ("HIPPOQC", "VENTQC", "BGQC", "CWMQC")
PRESENT = 0.95  # a measure enters if present and positive in this share of the main training subjects passing QC
READABLE = 0.10  # a measure is readable if the image reads it at least this well in one view
VIEWS = ("T1", "FLAIR")
PICKS = (
    "adni_codebatch_predict1_c16_20k_s2",
    "adni_codebatch_predict1_c20_20k_s42",
    "adni_codebatch_predict1_c32_20k_s1",
)
CHARTS = tuple(f"{p}_u{w}" for p, w in zip(PICKS, (11, 14, 24)))
CHART14 = CHARTS[1]  # the method's chart at the autoencoders' width
AES = ("ae64", "ae16")
S1_HOLDS, S1_FAILS = 0.20, 0.50
S2_FOLLOWS, S2_SAME = 0.20, 0.05
G_RHO, G_SMALL, G_NONE = 0.30, -0.05, 0.10
SPREAD = 2.0  # S is read only if the images' gaps spread at least this many times their bootstrap noise
CEILING = 0.05
TRANSFER_MIN = 0.10  # transfer ratios over readable measures the fitting view reads at least this well
REPLICA = 0.005
HERE = Path(__file__).resolve().parent


# --- targets -----------------------------------------------------------------------------------------------------


def measure_columns(columns):
    """(code, family) of every UCSFFSX7 column of the four families, ICV left out."""
    out = []
    for c in columns:
        m = re.fullmatch(r"ST\d+(SV|CV|TA|SA)", c)
        if m and c != ICV:
            out.append((c, m.group(1)))
    return out


def positive(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) and v > 0 else math.nan


def failed(row, names):
    return any(str(row.get(n, "")).strip().lower() == "fail" for n in names)


def raw_measures(anchor_csv, freesurfer):
    """subject -> (icv, {code: value or nan}, {family: passed QC}) from the UCSFFSX7 row that stage 105's table matched
    to the subject (fs_imageuid), read as stage 105 read UCSFFSX7 (adni_anchors.freesurfer_rows). OVERALLQC Fail drops
    the subject; any lobe's QC Fail blanks its cortical families; any of HIPPOQC, VENTQC, BGQC and CWMQC its
    subcortical family. Also the measure columns and counts."""
    by_image, _, columns = A.freesurfer_rows(freesurfer)
    cols = measure_columns(columns)
    out, counts = {}, {"rows": 0, "no FreeSurfer row": 0, "other subject": 0, "OVERALLQC fail": 0, "no ICV": 0}
    with open(anchor_csv, newline="") as f:
        for row in csv.DictReader(f):
            counts["rows"] += 1
            uid = row.get("fs_imageuid", "")
            fs = by_image.get(int(float(uid))) if uid != "" else None
            if fs is None:
                counts["no FreeSurfer row"] += 1
                continue
            if fs["PTID"] != row["subject"]:
                counts["other subject"] += 1
                continue
            if failed(fs, ("OVERALLQC",)):
                counts["OVERALLQC fail"] += 1
                continue
            icv = positive(fs.get(ICV))
            if math.isnan(icv):
                counts["no ICV"] += 1
                continue
            passed = {f: not (failed(fs, LOBE_QC) if f in CORTICAL else failed(fs, SUBCORTICAL_QC)) for f in FAMILIES}
            values = {code: (positive(fs.get(code)) if passed[family] else math.nan) for code, family in cols}
            out[row["subject"]] = (icv, values, passed)
    return out, cols, counts


def targets(raw, cols, ids_train, ids_held, main):
    """The target groups [(names, rows_train, rows_held, y_train, y_held)], as adni_anchors.groups_of returns them,
    each measure's metadata and the measures left out. log ICV on every main subject with it. Each family's measures
    on the main subjects that have all of them, as log(1 + x) (thickness as measured), residualized on log ICV by a
    line fitted on the family's training subjects. Families on the same subjects share a group."""
    on_main = [s for s in ids_train if s in main and s in raw]
    meta, dropped, merged = {}, {}, {}

    def rows(ids, ok):
        return np.array([i for i, s in enumerate(ids) if s in main and s in raw and ok(s)], dtype=int)

    def log_icv(ids, r):
        return np.log(np.array([raw[ids[i]][0] for i in r], dtype=np.float64))

    tr, he = rows(ids_train, lambda s: True), rows(ids_held, lambda s: True)
    merged[(tuple(tr), tuple(he))] = {"train": tr, "held": he, "names": [ICV],
                                      "y": [log_icv(ids_train, tr)[:, None]], "h": [log_icv(ids_held, he)[:, None]]}
    meta[ICV] = {"family": "ICV", "median": float(np.median([raw[ids_train[i]][0] for i in tr]))}
    for family in FAMILIES:
        passing = [s for s in on_main if raw[s][2][family]]
        kept = []
        for code in (c for c, f in cols if f == family):
            share = float(np.mean([np.isfinite(raw[s][1][code]) for s in passing])) if passing else 0.0
            if share >= PRESENT:
                kept.append(code)
            else:
                dropped[code] = {"family": family, "present": share}
        if not kept:
            continue

        def complete(s, kept=kept):
            return all(np.isfinite(raw[s][1][c]) for c in kept)

        tr, he = rows(ids_train, complete), rows(ids_held, complete)
        x_tr = np.array([[raw[ids_train[i]][1][c] for c in kept] for i in tr], dtype=np.float64)
        x_he = np.array([[raw[ids_held[i]][1][c] for c in kept] for i in he], dtype=np.float64)
        y_tr, y_he = (x_tr, x_he) if family == "TA" else (np.log1p(x_tr), np.log1p(x_he))
        d_tr = np.column_stack([np.ones(len(tr)), log_icv(ids_train, tr)])
        d_he = np.column_stack([np.ones(len(he)), log_icv(ids_held, he)])
        coef = np.linalg.lstsq(d_tr, y_tr, rcond=None)[0]
        group = merged.setdefault((tuple(tr), tuple(he)), {"train": tr, "held": he, "names": [], "y": [], "h": []})
        group["names"] += kept
        group["y"].append(y_tr - d_tr @ coef)
        group["h"].append(y_he - d_he @ coef)
        for j, code in enumerate(kept):
            meta[code] = {"family": family, "median": float(np.median(x_tr[:, j]))}
    groups = [(g["names"], g["train"], g["held"], np.hstack(g["y"]), np.hstack(g["h"])) for g in merged.values()]
    return groups, meta, dropped


# --- statistics ----------------------------------------------------------------------------------------------------


def slopes(x, y):
    """Least-squares slopes of y on x with an intercept, along the last axis (one per row of 2-D input)."""
    xc = x - x.mean(-1, keepdims=True)
    yc = y - y.mean(-1, keepdims=True)
    return (xc * yc).sum(-1) / (xc**2).sum(-1)


def ranks(x):
    from scipy.stats import rankdata

    return rankdata(x, axis=-1)


def spearman(x, y):
    """Spearman correlations of each row of y with x (1-D)."""
    rx, ry = ranks(x), ranks(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean(-1, keepdims=True)
    return (ry * rx).sum(-1) / np.sqrt((ry**2).sum(-1) * (rx**2).sum())


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def statistics(r2, boot, order, meta, labels):
    """The rules' statistics from each representation's kernel R2 per measure (``r2``) and its bootstrap samples
    (``boot``: (label, view) -> (B, measures), the measures in ``order``, resamples shared by every representation)."""

    def vec(label, view):
        return np.array([r2[label][view]["kernel"][m] for m in order])

    img_t, img_f = vec("image", "T1"), vec("image", "FLAIR")
    readable = np.maximum(img_t, img_f) >= READABLE
    names = [m for m, k in zip(order, readable) if k]
    g_img = (img_f - img_t)[readable]
    g_img_boot = (boot[("image", "FLAIR")] - boot[("image", "T1")])[:, readable]
    out = {"readable": names, "S": {"spread": float(g_img.std()), "noise": float(np.median(g_img_boot.std(0)))}}
    b_point, b_boot = {}, {}
    for label in labels:
        g = (vec(label, "FLAIR") - vec(label, "T1"))[readable]
        g_boot = (boot[(label, "FLAIR")] - boot[(label, "T1")])[:, readable]
        b_point[label], b_boot[label] = float(slopes(g_img, g)), slopes(g_img_boot, g_boot)
    out["S"]["b"] = {k: summary(b_point[k], b_boot[k]) for k in labels}
    references = [k for k in PICKS + CHARTS if k in labels]
    out["S"]["delta"] = {
        ae: {ref: summary(b_point[ae] - b_point[ref], b_boot[ae] - b_boot[ref]) for ref in references}
        for ae in AES
        if ae in labels
    }
    volumes = readable & np.array([meta[m]["family"] in VOLUMES for m in order])
    size = np.log(np.array([meta[m]["median"] for m in order]))[volumes]
    third = size <= np.quantile(size, 1 / 3)
    out["G"] = {"volumes": int(volumes.sum())}
    for ae in AES:
        if ae not in labels:
            continue
        out["G"][ae] = {}
        for ref in references:
            d = np.mean([vec(ae, v) - vec(ref, v) for v in VIEWS], axis=0)[volumes]
            d_boot = np.mean([boot[(ae, v)] - boot[(ref, v)] for v in VIEWS], axis=0)[:, volumes]
            out["G"][ae][ref] = {
                "rho": summary(spearman(size, d[None])[0], spearman(size, d_boot)),
                "small": float(d[third].mean()),
                "large": float(d[~third].mean()),
            }
    out["ceiling"] = {}
    weaker = np.minimum(img_t, img_f)[readable]
    for label in labels:
        out["ceiling"][label] = {v: float(np.mean(vec(label, v)[readable] > weaker + CEILING)) for v in VIEWS}
    return out


def family_medians(r2, order, meta, readable):
    out = {}
    for label, views in r2.items():
        for view, readouts in views.items():
            for readout, cells in readouts.items():
                for family in ("ICV",) + tuple(FAMILIES):
                    xs = [cells[m] for m in order if m in readable and meta[m]["family"] == family]
                    if xs:
                        out.setdefault(label, {}).setdefault(view, {}).setdefault(readout, {})[family] = {
                            "median": float(np.median(xs)), "n": len(xs)}
    return out


# --- transfer ------------------------------------------------------------------------------------------------------


def transfer(train, held, tr, he, y_tr, y_he):
    """R2 of a kernel readout fitted on one view's training codes, applied to the other view's held-out codes: (a) each
    view standardized on its own training subjects; (b) the other view's codes first mapped into the fitting view's by
    ridge, fitted on training subjects. {"T1->FLAIR": {"a": R2s, "b": R2s}, "FLAIR->T1": ...}"""
    import panel_check
    from sklearn.linear_model import RidgeCV

    out = {}
    for src, dst in ((0, 1), (1, 0)):
        xs, xd, xh = (np.asarray(a, dtype=np.float64) for a in (train[src][tr], train[dst][tr], held[dst][he]))
        ms, ss = xs.mean(0), xs.std(0) + 1e-12
        md, sd = xd.mean(0), xd.std(0) + 1e-12
        zs, zd, zh = (xs - ms) / ss, (xd - md) / sd, (xh - md) / sd
        mapped = RidgeCV(alphas=A.RIDGE_ALPHAS).fit(zd, zs).predict(zh)
        kernel = panel_check.LooKernel(zs, np.vstack([zh, mapped]))
        pred = np.column_stack([kernel.predict(y_tr[:, [j]])[0][:, 0] for j in range(y_tr.shape[1])])
        m = len(he)
        out[f"{VIEWS[src]}->{VIEWS[dst]}"] = {"a": A.r2(y_he, pred[:m]), "b": A.r2(y_he, pred[m:])}
    return out


def transfer_ratios(tr_r2, r2, order, readable):
    """Per label, direction and variant: the median over readable measures that the fitting view reads at least
    TRANSFER_MIN of transferred R2 over within-view R2, and the count."""
    out = {}
    for label, directions in tr_r2.items():
        for direction, variants in directions.items():
            src = direction.split("->")[0]
            within = r2[label][src]["kernel"]
            keep = [m for m in order if m in readable and within[m] >= TRANSFER_MIN]
            for variant, cells in variants.items():
                ratios = [cells[m] / within[m] for m in keep]
                out.setdefault(label, {}).setdefault(direction, {})[variant] = {
                    "median_ratio": float(np.median(ratios)) if ratios else None, "n": len(keep)}
    return out


# --- scoring -------------------------------------------------------------------------------------------------------


def run(reps, ids_train, ids_held, raw, cols, main, boot_n=None):
    """Everything score writes but the replica and the scan identity counts, from representations already loaded."""
    groups, meta, dropped = targets(raw, cols, ids_train, ids_held, main)
    order = [n for names, *_ in groups for n in names]
    r2, boots, tr_r2 = {}, {}, {}
    for g, (names, tr, he, y_tr, y_he) in enumerate(groups):
        idx = A.boot_indices(len(he), seed=g)
        if boot_n is not None:
            idx = idx[:boot_n]
        for label, (kind, units, parent, train, held) in reps.items():
            for v, view in enumerate(VIEWS):
                pred = A.predict(train[v][tr].astype(np.float64), held[v][he].astype(np.float64), y_tr)
                for readout in A.READOUTS:
                    point = A.r2(y_he, pred[readout])
                    cell = r2.setdefault(label, {}).setdefault(view, {}).setdefault(readout, {})
                    cell.update({n: float(point[j]) for j, n in enumerate(names)})
                boots.setdefault((label, view), []).append(A.boot_r2(y_he, pred["kernel"], idx))
            if kind != "image":
                for direction, variants in transfer(train, held, tr, he, y_tr, y_he).items():
                    for variant, values in variants.items():
                        cell = tr_r2.setdefault(label, {}).setdefault(direction, {}).setdefault(variant, {})
                        cell.update({n: float(values[j]) for j, n in enumerate(names)})
        print(f"group {g}: {len(names)} measures, {len(tr)} training and {len(he)} held-out subjects", flush=True)
    boot = {k: np.concatenate(v, axis=1) for k, v in boots.items()}
    labels = [k for k in reps if k != "image"]
    stats = statistics(r2, boot, order, meta, labels)
    readable = set(stats["readable"])
    return {
        "settings": {
            "present": PRESENT, "readable": READABLE, "spread": SPREAD, "ceiling": CEILING,
            "transfer_min": TRANSFER_MIN, "boot": int(len(next(iter(boot.values())))), "same_visit_days": A.SAME_VISIT,
        },
        "representations": {k: {"kind": v[0], "units": int(v[1]), "parent": v[2]} for k, v in reps.items()},
        "subjects": {"/".join(names[:1] + ([f"+{len(names) - 1}"] if len(names) > 1 else [])): {
            "train": len(tr), "heldout": len(he), "measures": len(names)} for names, tr, he, _, _ in groups},
        "measures": meta,
        "dropped": dropped,
        "r2": r2,
        "statistics": stats,
        "families": family_medians(r2, order, meta, readable),
        "transfer": {"r2": tr_r2, "ratios": transfer_ratios(tr_r2, r2, order, readable)},
    }


def replica(reps, ids_train, ids_held, values, near, stage134):
    """Stage 105's seven anchors through the same representations and readout, against stage 134's kernel R2."""
    old = json.loads(Path(stage134).read_text())["r2"]["same_visit"]
    groups = A.groups_of(values, ids_train, ids_held, lambda s: s in values and s in near)
    within, differ, largest = 0, [], 0.0
    for names, tr, he, y_tr, y_he in groups:
        for label, (kind, units, parent, train, held) in reps.items():
            if label not in old:
                continue
            for v, view in enumerate(VIEWS):
                point = A.r2(y_he, A.predict(train[v][tr].astype(np.float64), held[v][he].astype(np.float64),
                                             y_tr)["kernel"])
                for j, name in enumerate(names):
                    gap = abs(float(point[j]) - old[label][view]["kernel"][name]["r2"])
                    largest = max(largest, gap)
                    if gap <= REPLICA:
                        within += 1
                    else:
                        differ.append(f"{label}/{view}/{name} {gap:.4f}")
    return {"within": within, "differ": len(differ), "examples": differ[:20], "largest": largest}


def score(out, anchor_csv, freesurfer, manifest, codes, floors, chart_dirs, bank, stage134=None):
    values, near, identity = A.load_anchors(anchor_csv, manifest=manifest)
    main = {s for s in values if s in near}
    raw, cols, counts = raw_measures(anchor_csv, freesurfer)
    reps, (ids_train, ids_held) = A.representations(codes, floors, chart_dirs, bank)
    print(f"{len(reps)} representations; {len(main)} main subjects; FreeSurfer rows: {counts}", flush=True)
    report = run(reps, ids_train, ids_held, raw, cols, main)
    report["identity"], report["freesurfer"] = identity, counts
    if stage134:
        report["replica"] = replica(reps, ids_train, ids_held, values, near, stage134)
        print(f"replica: {report['replica']['within']} within {REPLICA}, {report['replica']['differ']} differ "
              f"(largest {report['replica']['largest']:.4f})", flush=True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def verdicts(report):
    st = report["statistics"]
    s, out = st["S"], {}
    rep = report.get("replica")
    out["replica"] = None if rep is None else rep["differ"] == 0
    out["S readable"] = s["spread"] >= SPREAD * s["noise"]
    bs = [s["b"][k]["point"] for k in PICKS + CHARTS]
    out["S1"] = "holds" if all(b <= S1_HOLDS for b in bs) else "fails" if any(b >= S1_FAILS for b in bs) else "partly"
    ds = [s["delta"][ae][CHART14] for ae in AES]
    if all(d["point"] >= S2_FOLLOWS and d["lo"] > 0 for d in ds):
        out["S2"] = "follows"
    elif all(abs(d["point"]) <= S2_SAME for d in ds):
        out["S2"] = "no difference"
    else:
        out["S2"] = "partly"
    if not out["S readable"]:
        out["S1"] = out["S2"] = "unreadable"
    gs = [st["G"][ae][CHART14] for ae in AES]
    if all(g["rho"]["point"] >= G_RHO and g["small"] <= G_SMALL for g in gs):
        out["G"] = "falls behind"
    elif all(abs(g["rho"]["point"]) <= G_NONE for g in gs):
        out["G"] = "no size effect"
    else:
        out["G"] = "partly"
    return out


WORDS = {
    "S1": {"holds": "the contrastive codes read anatomy equally from either scan", "fails": "they do not",
           "partly": "partly", "unreadable": "unreadable (the scans differ too little across structures)"},
    "S2": {"follows": "the autoencoders follow their scan and the contrastive chart does not",
           "no difference": "no difference", "partly": "partly",
           "unreadable": "unreadable (the scans differ too little across structures)"},
    "G": {"falls behind": "reconstruction falls behind on small structures", "no size effect": "no size effect",
          "partly": "partly"},
}


def short(label):
    return label.replace("adni_codebatch_predict1_", "").replace("@untrained", "@0")


def names_of():
    path = HERE / "measure_names.json"
    return json.loads(path.read_text()) if path.exists() else {}


def rules(path, summary_path=None):
    report = json.loads(Path(path).read_text())
    v, st, meta = verdicts(report), report["statistics"], report["measures"]
    names = names_of()
    r2 = report["r2"]
    lines = ["== Stage 138: FreeSurfer's whole table from ADNI's codes (kernel readout, held-out subjects)"]
    rep = report.get("replica")
    if rep is not None:
        lines.append(f"   replica of stage 134's seven anchors: {rep['within']} within {REPLICA}, {rep['differ']} "
                     f"differ (largest {rep['largest']:.4f})")
    lines.append("   subjects per group: " + "; ".join(f"{k} {g['train']}+{g['heldout']} ({g['measures']} measures)"
                                                     for k, g in report["subjects"].items()))
    fam = {}
    for m, x in meta.items():
        fam.setdefault(x["family"], [0, 0])[0] += 1
        fam[x["family"]][1] += m in st["readable"]
    lines.append("   measures entered (readable): " + ", ".join(f"{f} {n} ({r})" for f, (n, r) in fam.items())
                 + f"; left out {len(report['dropped'])}")
    s = st["S"]
    lines.append(f"   S: the images' view gaps spread {s['spread']:.3f} against bootstrap noise {s['noise']:.3f} "
                 f"(needs {SPREAD:.0f}x): {'readable' if v['S readable'] else 'unreadable'}")
    lines.append("   slope b of each code's view gap on the image's (95% interval):")
    for k, b in s["b"].items():
        lines.append(f"     {short(k):28s} {b['point']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}]")
    lines.append(f"   S1: {WORDS['S1'][v['S1']]}")
    for ae in AES:
        d = s["delta"][ae][CHART14]
        lines.append(f"     {ae} - chart u14: {d['point']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]")
    lines.append(f"   S2: {WORDS['S2'][v['S2']]}")
    lines.append(f"   G, over {st['G']['volumes']} readable volumes: d = R2(autoencoder) - R2(chart u14), mean of views")
    for ae in AES:
        g = st["G"][ae][CHART14]
        lines.append(f"     {ae}: Spearman with log size {g['rho']['point']:+.2f} [{g['rho']['lo']:+.2f}, "
                     f"{g['rho']['hi']:+.2f}]; mean d smallest third {g['small']:+.3f}, the rest {g['large']:+.3f}")
    lines.append(f"   G: {WORDS['G'][v['G']]}")
    lines.append("   described, G against the other contrastive codes (rho; mean d smallest third):")
    for ae in AES:
        cells = [f"{short(ref)} {g['rho']['point']:+.2f}/{g['small']:+.3f}" for ref, g in st["G"][ae].items()
                 if ref != CHART14]
        lines.append(f"     {ae}: " + "; ".join(cells))
    lines.append("   described, median kernel R2 over readable measures (T1 / FLAIR):")
    families = ("ICV",) + tuple(FAMILIES)
    lines.append("     " + " " * 28 + "".join(f"{f:>13s}" for f in families))
    for label, views in report["families"].items():
        cells = []
        for f in families:
            t, fl = views["T1"]["kernel"].get(f), views["FLAIR"]["kernel"].get(f)
            cells.append(f"{t['median']:+.2f}/{fl['median']:+.2f}" if t and fl else "-")
        lines.append(f"     {short(label):28s}" + "".join(f"{c:>13s}" for c in cells))
    lines.append(f"   described, the ceiling: share of readable measures read more than {CEILING} above the weaker "
                 "view's image (T1 / FLAIR):")
    lines.append("     " + "; ".join(f"{short(k)} {c['T1']:.2f}/{c['FLAIR']:.2f}" for k, c in st["ceiling"].items()))
    lines.append("   described, transfer: median ratio of transferred to within-view R2 (a: own standardization; "
                 "b: ridge map first)")
    for label, directions in report["transfer"]["ratios"].items():
        cells = [f"{d} a {x['a']['median_ratio']:.2f} b {x['b']['median_ratio']:.2f}"
                 for d, x in directions.items() if x["a"]["median_ratio"] is not None]
        lines.append(f"     {short(label):28s} " + "; ".join(cells))
    readable = [m for m in st["readable"] if meta[m]["family"] in VOLUMES]
    if readable:
        d = {m: np.mean([r2["ae64"][w]["kernel"][m] - r2[CHART14][w]["kernel"][m] for w in VIEWS]) for m in readable}
        worst, best = sorted(d, key=d.get)[:8], sorted(d, key=d.get)[-5:]
        lines.append("   described, ae64 - chart u14 on readable volumes, largest deficits: " + "; ".join(
            f"{names.get(m, m)} {d[m]:+.2f}" for m in worst))
        lines.append("     largest gains: " + "; ".join(f"{names.get(m, m)} {d[m]:+.2f}" for m in best))
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1) + "\n")
    return v


def pairs(items):
    return dict(item.split("=", 1) for item in items)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("--anchors", required=True)
    s.add_argument("--freesurfer", required=True)
    s.add_argument("--manifest", required=True)
    s.add_argument("--codes", nargs="+", required=True, metavar="LABEL=EXPORT")
    s.add_argument("--floors", nargs="*", default=[], metavar="LABEL=EXPORT")
    s.add_argument("--charts", nargs="*", default=[])
    s.add_argument("--bank", required=True)
    s.add_argument("--stage134", default=None)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a.anchors, a.freesurfer, a.manifest, pairs(a.codes), pairs(a.floors), a.charts, a.bank,
              a.stage134)
    else:
        rules(a.score, a.summary)


if __name__ == "__main__":
    main()
