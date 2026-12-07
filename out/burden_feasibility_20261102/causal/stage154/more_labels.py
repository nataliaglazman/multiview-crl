"""Stage 146 (rules in HANDOFF section 6, written 7 Dec about 12:49, before this code ran and before any result): does
seed 42's 20-unit code add to both autoencoders for prognosis, tau PET and CSF, finer cognition, or person traits?

    python more_labels.py score OUT.json --exports DIR --ae64 NPZ --ae16 NPZ --scans CSV --manifest CSV
        --demographics CSV --apoe CSV --plasma CSV --mmse CSV --tables DIR                 # cluster, CPU: aggregates only
    python more_labels.py rules SCORE.json --stage142 JSON [--summary TXT]                # PC

The statistic is stage 142's dR2 (its pinned base_and_added): the base is both autoencoders' codes side by side, the
added code seed 42's; fitted on the training split, read on validation and test, the views averaged, with 1,000
resamples of the held-out subjects drawn once and shared by every target. The targets come from the user's ADNI
tables (copied to the cluster's adni/stage146/tables/ with the user's OK), each subject's T1 date from stage 105's
scan table. Pinned copies beside this file: stage 139's adni_anchors and adni_confounding, stage 142's added_value
with stage 117's biomarker_graph, stage 143's name_content, stage 141's code_to_code (and the modules they import).
Run from the repo root with PYTHONPATH=<stage146>[:<stage90>]:out/burden_feasibility_20261102:
out/regional_pilot_20261028/shim:.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

import adni_anchors as A
import added_value as V
import code_to_code as T

VIEWS = ("T1", "FLAIR")
Y = "adni_codebatch_predict1_c20_20k_s42"
PARTNERS = ("adni_codebatch_predict1_c20_20k_s1", "adni_codebatch_predict1_c20_20k_s2")
AES = ("ae64", "ae16")
FAMILIES = {
    "prognosis": ("cdrsb_slope", "adas13_slope", "conversion"),
    "tau and CSF": ("tau_meta_temporal", "tau_entorhinal", "csf_abeta42", "csf_ptau", "csf_tau", "csf_ptau_abeta42"),
    "neuropsychology": ("adas13", "cdrsb", "faq", "moca", "ravlt_immediate", "ravlt_delayed", "logical_memory_delayed",
                        "animal_fluency", "trails_b", "gds"),
    "traits": ("left_handed", "hispanic", "not_white"),
}
DESCRIBED = ("csf_abeta42_40",)
ADDS, NOTHING, NOTHING_INTERVAL = 0.02, 0.01, 0.02  # rule A
LEVEL = 100 * (1 - 0.05 / len(FAMILIES))  # the rule's interval: 98.75%
MIN_TRAIN, MIN_HELD, MIN_TARGETS = 50, 20, 2
REPLICA = 0.005
BOOT_SEED = 146
TABLES = {  # the cluster copies' names: the user's files
    "diagnosis": "diagnosis.csv", "cdr": "cdr.csv", "adas": "adas.csv", "faq": "faq.csv", "moca": "moca.csv",
    "neurobat": "neurobat.csv", "gds": "gds.csv", "csf": "csf.csv", "tau": "tau_pet.csv", "demographics": "demographics.csv",
}


# --- the tables --------------------------------------------------------------------------------------------------


def number(text):
    """A non-negative finite value, or None (blank, text, or ADNI's negative missing codes)."""
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v >= 0 else None


def positive_log(text):
    v = number(text)
    return math.log(v) if v is not None and v > 0 else None


def rows_by_subject(path, date_columns):
    """subject -> [(date, row)] for the rows with a subject and a readable date (the first of date_columns that has
    one)."""
    import adni_confounding as K

    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            s, when = (row.get("PTID") or "").strip(), None
            for c in date_columns:
                text = (row.get(c) or "").strip()
                if text:
                    try:
                        when = K.parse_date(text)
                    except ValueError:
                        when = None
                    break
            if s and when is not None:
                out.setdefault(s, []).append((when, row))
    return out


def nearest(rows, t1, window, value):
    best = None
    for when, row in rows:
        v = value(row)
        if v is None:
            continue
        gap = abs((when - t1).days)
        if gap <= window and (best is None or gap < best[0]):
            best = (gap, v)
    return None if best is None else best[1]


def slope(rows, t1, value, before=90, years=3.0, span=1.0):
    """The least-squares slope per year over the visits from `before` days before the T1 to `years` after, needing
    two or more visits at least `span` years apart."""
    points = [((when - t1).days / 365.25, value(row)) for when, row in rows]
    points = [(t, v) for t, v in points if v is not None and -before / 365.25 <= t <= years]
    if len(points) < 2:
        return None
    t = np.array([p[0] for p in points])
    v = np.array([p[1] for p in points])
    if t.max() - t.min() < span:
        return None
    return float(np.polyfit(t, v, 1)[0])


def diagnosis(row):
    v = number(row.get("DIAGNOSIS"))
    return v if v in (1.0, 2.0, 3.0) else None


def conversion(rows, t1, years=3.0, follow=2.0):
    """1 if a diagnosis within `years` after the T1 is worse than the one nearest the T1 (CN or MCI), 0 if none is and
    the last is at least `follow` years after it, otherwise None."""
    base = nearest(rows, t1, 180, diagnosis)
    if base not in (1.0, 2.0):
        return None
    later = [((when - t1).days / 365.25, diagnosis(row)) for when, row in rows]
    later = [(t, v) for t, v in later if v is not None and 0 < t <= years]
    if any(v > base for _, v in later):
        return 1.0
    if later and max(t for t, _ in later) >= follow:
        return 0.0
    return None


def ravlt_immediate(row):
    parts = [number(row.get(f"AVTOT{i}")) for i in range(1, 6)]
    return float(sum(parts)) if all(p is not None for p in parts) else None


def tau_value(column):
    def value(row):
        if (row.get("TRACER") or "").strip() != "FTP" or (row.get("qc_flag") or "").strip() != "2":
            return None
        return positive_log(row.get(column))

    return value


def ratio_log(top, bottom):
    def value(row):
        a, b = number(row.get(top)), number(row.get(bottom))
        return math.log(a / b) if a and b else None

    return value


def traits(path):
    """subject -> {trait: 0/1} from each subject's last valid row of the demographics table."""
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            s = (row.get("PTID") or "").strip()
            if not s:
                continue
            t = out.setdefault(s, {})
            hand, eth, race = (row.get(k, "").strip() for k in ("PTHAND", "PTETHCAT", "PTRACCAT"))
            if hand in ("1", "2"):
                t["left_handed"] = float(hand == "2")
            if eth in ("1", "2"):
                t["hispanic"] = float(eth == "1")
            if race in ("1", "2", "3", "4", "5", "6"):
                t["not_white"] = float(race != "5")
    return out


def targets(tables, main):
    """subject -> {target: value} for the main subjects (subject -> (T1 date, split)), and counts per target."""
    d = Path(tables)
    dated = {"VISDATE": ("VISDATE", "USERDATE"), "EXAMDATE": ("EXAMDATE", "USERDATE")}
    dx = rows_by_subject(d / TABLES["diagnosis"], dated["EXAMDATE"])
    cdr = rows_by_subject(d / TABLES["cdr"], dated["VISDATE"])
    adas = rows_by_subject(d / TABLES["adas"], dated["VISDATE"])
    faq = rows_by_subject(d / TABLES["faq"], dated["VISDATE"])
    moca = rows_by_subject(d / TABLES["moca"], dated["VISDATE"])
    nb = rows_by_subject(d / TABLES["neurobat"], dated["VISDATE"])
    gds = rows_by_subject(d / TABLES["gds"], dated["VISDATE"])
    csf = rows_by_subject(d / TABLES["csf"], ("EXAMDATE",))
    tau = rows_by_subject(d / TABLES["tau"], ("SCANDATE",))
    person = traits(d / TABLES["demographics"])
    get = lambda col: (lambda row: number(row.get(col)))  # noqa: E731
    out = {}
    for s, (t1, _) in main.items():
        row = {}
        base = nearest(dx.get(s, []), t1, 180, diagnosis)
        if base in (1.0, 2.0):
            row["cdrsb_slope"] = slope(cdr.get(s, []), t1, get("CDRSB"))
            row["adas13_slope"] = slope(adas.get(s, []), t1, get("TOTAL13"))
            row["conversion"] = conversion(dx.get(s, []), t1)
        row["tau_meta_temporal"] = nearest(tau.get(s, []), t1, 365, tau_value("META_TEMPORAL_SUVR"))
        row["tau_entorhinal"] = nearest(tau.get(s, []), t1, 365, tau_value("CTX_ENTORHINAL_SUVR"))
        row["csf_abeta42"] = nearest(csf.get(s, []), t1, 365, lambda r: positive_log(r.get("ABETA42")))
        row["csf_ptau"] = nearest(csf.get(s, []), t1, 365, lambda r: positive_log(r.get("PTAU")))
        row["csf_tau"] = nearest(csf.get(s, []), t1, 365, lambda r: positive_log(r.get("TAU")))
        row["csf_ptau_abeta42"] = nearest(csf.get(s, []), t1, 365, ratio_log("PTAU", "ABETA42"))
        row["csf_abeta42_40"] = nearest(csf.get(s, []), t1, 365, ratio_log("ABETA42", "ABETA40"))
        row["adas13"] = nearest(adas.get(s, []), t1, 180, get("TOTAL13"))
        row["cdrsb"] = nearest(cdr.get(s, []), t1, 180, get("CDRSB"))
        row["faq"] = nearest(faq.get(s, []), t1, 180, get("FAQTOTAL"))
        row["moca"] = nearest(moca.get(s, []), t1, 180, get("MOCA"))
        row["ravlt_immediate"] = nearest(nb.get(s, []), t1, 180, ravlt_immediate)
        row["ravlt_delayed"] = nearest(nb.get(s, []), t1, 180, get("AVDEL30MIN"))
        row["logical_memory_delayed"] = nearest(nb.get(s, []), t1, 180, get("LDELTOTAL"))
        row["animal_fluency"] = nearest(nb.get(s, []), t1, 180, get("CATANIMSC"))
        row["trails_b"] = nearest(nb.get(s, []), t1, 180, lambda r: positive_log(r.get("TRABSCOR")))
        row["gds"] = nearest(gds.get(s, []), t1, 180, get("GDTOTAL"))
        row.update(person.get(s, {}))
        out[s] = {k: float(v) for k, v in row.items() if v is not None}
    names = [t for fam in FAMILIES.values() for t in fam] + list(DESCRIBED)
    return out, {t: sum(t in v for v in out.values()) for t in names}


# --- the statistic -----------------------------------------------------------------------------------------------


def block(reps, labels, v):
    tr = np.concatenate([np.asarray(reps[k][3][v], dtype=np.float64) for k in labels], axis=1)
    he = np.concatenate([np.asarray(reps[k][4][v], dtype=np.float64) for k in labels], axis=1)
    return tr, he


def added_value(reps, ids, values, target, base, added, all_counts):
    """dR2(added | base) for one target, per view (kernel and ridge), with the kernel's resamples; None when the
    target has too few subjects."""
    ids_tr, ids_he = ids
    rows_tr = np.array([i for i, s in enumerate(ids_tr) if target in values.get(s, {})], dtype=int)
    rows_he = np.array([i for i, s in enumerate(ids_he) if target in values.get(s, {})], dtype=int)
    if len(rows_tr) < MIN_TRAIN or len(rows_he) < MIN_HELD:
        return None
    t_tr = np.array([[values[ids_tr[i]][target]] for i in rows_tr])
    t_he = np.array([[values[ids_he[i]][target]] for i in rows_he])
    t_tr, t_he = V.standardize(t_tr, t_he)
    counts = all_counts[:, rows_he]
    cell, samples = {"subjects": {"train": len(rows_tr), "heldout": len(rows_he)}}, []
    for v, view in enumerate(VIEWS):
        b_tr, b_he = block(reps, base, v)
        x_tr, x_he = block(reps, added, v)
        r = V.base_and_added(b_tr[rows_tr], b_he[rows_he], x_tr[rows_tr], x_he[rows_he], t_tr)
        cell[view] = {ro: {"base": float(V.r2_cols(t_he, r[ro][0])[0]),
                           "delta": float(V.r2_cols(t_he, r[ro][1])[0] - V.r2_cols(t_he, r[ro][0])[0])}
                      for ro in V.READOUTS}
        samples.append(V.weighted_delta(t_he[:, 0], r["kernel"][0][:, 0], r["kernel"][1][:, 0], counts))
    boot = np.mean(samples, axis=0)
    point = float(np.mean([cell[view]["kernel"]["delta"] for view in VIEWS]))
    cell["delta"] = interval(point, boot, 95)
    return cell, boot


def interval(point, samples, level):
    lo, hi = np.percentile(samples, [(100 - level) / 2, 100 - (100 - level) / 2])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def run(reps, ids, values, boot_n=None):
    ids = tuple(np.asarray(i).astype(str) for i in ids)
    idx = A.boot_indices(len(ids[1]), seed=BOOT_SEED)
    if boot_n is not None:
        idx = idx[:boot_n]
    all_counts = np.stack([np.bincount(row, minlength=len(ids[1])) for row in idx]).astype(np.float64)
    report = {"settings": {"base": list(AES), "added": Y, "level": LEVEL, "adds": ADDS, "nothing": NOTHING,
                           "nothing_interval": NOTHING_INTERVAL, "boot": int(len(idx))},
              "targets": {}, "families": {}}
    boots = {}
    for target in [t for fam in FAMILIES.values() for t in fam] + list(DESCRIBED):
        fwd = added_value(reps, ids, values, target, list(AES), [Y], all_counts)
        if fwd is None:
            report["targets"][target] = None
            continue
        rev = added_value(reps, ids, values, target, [Y], list(AES), all_counts)
        report["targets"][target] = {"code adds": fwd[0], "autoencoders add": rev[0]}
        boots[target] = fwd[1]
        print(f"{target}: {fwd[0]['subjects']}; the code adds {fwd[0]['delta']['point']:+.3f}", flush=True)
    for fam, names in FAMILIES.items():
        have = [t for t in names if t in boots]
        if len(have) < MIN_TARGETS:
            report["families"][fam] = {"targets": have, "F": None}
            continue
        point = float(np.mean([report["targets"][t]["code adds"]["delta"]["point"] for t in have]))
        samples = np.mean([boots[t] for t in have], axis=0)
        report["families"][fam] = {"targets": have, "F": interval(point, samples, LEVEL),
                                   "F95": interval(point, samples, 95)}
    return report


def replica_cells(reps, ids, clinical_values, all_counts):
    """stage 142's dR2(seed 42 | 64^3) for MMSE and diagnosis, per view, from this run."""
    ids = tuple(np.asarray(i).astype(str) for i in ids)
    out = {}
    for target in ("mmse", "diagnosis"):
        cell = added_value(reps, ids, clinical_values, target, ["ae64"], [Y], all_counts)
        out[target] = {view: cell[0][view]["kernel"]["delta"] for view in VIEWS} if cell else None
    return out


def association(reps, ids, values, folds_n=None):
    """Described: stage 143's three directions of the content per view (E both autoencoders, partners seeds 1 and 2,
    all subjects, five folds), read from each family's targets together by stage 143's family_r2."""
    import name_content as N

    all_ids = np.concatenate(ids).astype(str)
    y = N.stacked(reps[Y])
    e = np.concatenate([N.stacked(reps[a]) for a in AES], axis=2)
    partners = np.concatenate([N.stacked(reps[p]) for p in PARTNERS], axis=2)
    folds = T.fold_list(len(all_ids))
    out = {}
    for v, view in enumerate(VIEWS):
        yz, pb, pa = N.content(y[v], e[v], partners[v], folds)
        var, scores = N.directions(pa - pb)
        out[view] = {"share": T.pooled(yz, pa) - T.pooled(yz, pb), "variance": var[: N.TOP].tolist(), "families": {}}
        for fam, names in FAMILIES.items():
            rows = [i for i, s in enumerate(all_ids) if all(t in values.get(s, {}) for t in names)]
            if len(rows) < 50:
                out[view]["families"][fam] = {"subjects": len(rows), "r2": None}
                continue
            x = np.array([[values[all_ids[i]][t] for t in names] for i in rows])
            out[view]["families"][fam] = {"subjects": len(rows),
                                          "r2": [N.family_r2(scores[rows, k], x) for k in range(N.TOP)]}
    return out


def score(out, a):
    codes = {Y: f"{a.exports}/{Y}.npz", **{p: f"{a.exports}/{p}.npz" for p in PARTNERS}, "ae64": a.ae64, "ae16": a.ae16}
    reps, ids = A.representations(codes, {}, [], None)
    import biomarker_graph as G

    main = G.main_subjects(a.scans, a.manifest)
    values, counts = targets(a.tables, main)
    clinical_values, _ = V.clinical(a.scans, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse)
    print(f"subjects: {len(main)} main; per target {counts}", flush=True)
    report = run(reps, ids, values)
    idx = A.boot_indices(len(ids[1]), seed=BOOT_SEED)
    all_counts = np.stack([np.bincount(row, minlength=len(ids[1])) for row in idx]).astype(np.float64)
    report["replica_cells"] = replica_cells(reps, ids, clinical_values, all_counts)
    report["association"] = association(reps, ids, values)
    report["counts"] = counts
    report["subjects"] = {"main": len(main), "train": len(ids[0]), "heldout": len(ids[1])}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def verdict_a(fam):
    f = fam.get("F")
    if f is None:
        return "unreadable"
    if f["point"] >= ADDS and f["lo"] > 0:
        return "adds"
    if abs(f["point"]) <= NOTHING and f["lo"] >= -NOTHING_INTERVAL and f["hi"] <= NOTHING_INTERVAL:
        return "adds nothing"
    return "partly"


def replica(rep, stage142):
    old = json.loads(Path(stage142).read_text())["targets"]
    gaps = {}
    for t, cells in rep["replica_cells"].items():
        for view in VIEWS:
            gaps[f"{t}/{view}"] = abs(cells[view] - old[t][f"{Y} | ae64"][view]["kernel"]["delta"])
    return {"within": sum(g <= REPLICA for g in gaps.values()), "of": len(gaps), "largest": max(gaps.values())}


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def rules(path, stage142, summary_path=None):
    rep = json.loads(Path(path).read_text())
    r = replica(rep, stage142)
    ok = r["within"] == r["of"]
    lines = ["== Stage 146: does seed 42's code add to both autoencoders (64^3 and 16^3 side by side)? dR2, kernel, "
             "held-out subjects",
             f"   replica of stage 142 (MMSE and diagnosis, seed 42 | 64^3): {r['within']} of {r['of']} within {REPLICA} "
             f"(largest {r['largest']:.4f})",
             "   subjects per target: " + ", ".join(f"{t} {n}" for t, n in rep["counts"].items())]
    v = {"replica": ok}
    for fam, block_ in rep["families"].items():
        verdict = verdict_a(block_) if ok else "not read"
        v[fam] = verdict
        f = block_.get("F")
        lines.append(f"   A, {fam} ({len(block_['targets'])} targets): " + (
            f"F {fmt(f)} ({LEVEL:.2f}% interval); 95% {fmt(block_['F95'])}" if f else "too few targets")
            + f" -> {verdict}")
        for t in FAMILIES[fam]:
            cell = rep["targets"].get(t)
            if not cell:
                lines.append(f"     {t}: too few subjects")
                continue
            c, rv = cell["code adds"], cell["autoencoders add"]
            base = np.mean([c[view]["kernel"]["base"] for view in VIEWS])
            own = np.mean([rv[view]["kernel"]["base"] for view in VIEWS])
            lines.append(f"     {t} ({c['subjects']['train']}+{c['subjects']['heldout']}): autoencoders R2 {base:+.2f}, "
                         f"code R2 {own:+.2f}; the code adds {fmt(c['delta'])}; the autoencoders add {fmt(rv['delta'])}")
    for t in DESCRIBED:
        cell = rep["targets"].get(t)
        lines.append(f"   described, {t}: " + (fmt(cell["code adds"]["delta"]) if cell else "too few subjects"))
    lines.append("   described, stage 143's three directions read from each family's targets together (R2):")
    for view, block_ in rep["association"].items():
        lines.append(f"     {view} (content share {block_['share']:.3f}): " + "; ".join(
            f"{fam} ({b['subjects']}) " + (", ".join(f"{x:+.2f}" for x in b["r2"]) if b["r2"] else "n/a")
            for fam, b in block_["families"].items()))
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
    for name in ("exports", "ae64", "ae16", "scans", "manifest", "demographics", "apoe", "plasma", "mmse", "tables"):
        s.add_argument(f"--{name}", required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--stage142", required=True)
    r.add_argument("--summary", type=Path)
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.stage142, a.summary)


if __name__ == "__main__":
    main()
