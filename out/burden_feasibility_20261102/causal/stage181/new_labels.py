"""Stage 173 (rules in causal/stage173/NOTES.md, written 10 Dec about 12:50, before this code ran and before any result):
the user's new ADNI tables (UC Davis WMH, DTI, amyloid PET, vital signs, Hachinski, medical history) against the codes.

    python new_labels.py score OUT.json --tables DIR --exports DIR --exports1 DIR --ae-dir157 DIR --ae64 NPZ
        --ae64s1 NPZ --ae64s2 NPZ --ae16 NPZ --bank3 DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV
        --demographics CSV --apoe CSV --plasma CSV --mmse CSV                                    # cluster, CPU
    python new_labels.py rules SCORE.json --stage143 JSON --stage148 JSON [--summary TXT]        # PC

Rule F: each target read from every representation (stage 105's kernel readout, cross-fitted over the subjects with
the target, the acquisition adjustment fitted inside each fold), the contrastive seeds' median R2 against the
autoencoder seeds'. Rule L: stage 143's content named with a sixth family. Described: stage 148's direct tests.
Pinned copies beside this file. Everything written is an aggregate over subjects. Run from the repo root with
PYTHONPATH=<stage173>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

import adni_anchors as A
import code_to_code as T
import name_content as N

VIEWS = ("T1", "FLAIR")
SEEDS = (42, 1, 2)
C3 = "adni_codebatch_predict1_c20_20k"
C2 = "adni_n4_96_codebatch_predict1_c20_20k_j3"
C1 = "adni_n4_192_codebatch_predict1_c20_20k_j6"
RULE_TARGETS = ("wmh_ucd", "fa", "md", "centiloid", "sbp", "bmi")
TRACTS = ("MCP", "PCT", "GCC", "BCC", "SCC", "FX") + tuple(
    f"{t}_{side}" for t in ("CST", "ML", "ICP", "SCP", "CP", "ALIC", "PLIC", "RLIC", "ACR", "SCR", "PCR", "PTR", "SS",
                            "EC", "CGC", "CGH", "FXST", "SLF", "SFO", "UNC", "TAP") for side in ("R", "L"))
MEDHIST = {"mh_cardiac": "MH4CARD", "mh_endocrine": "MH9ENDO", "mh_smoking": "MH16SMOK", "mh_alcohol": "MH14ALCH"}
DESCRIBED_TARGETS = ("hachinski", "dbp", "pulse", "ad", "rd", "amyloid_positive") \
    + tuple(f"fa_{t.lower()}" for t in TRACTS) + tuple(f"md_{t.lower()}" for t in TRACTS) + tuple(MEDHIST)
TABLES = {"wmh": "UCD_WMH_07Dec2026.csv", "dti": "DTIROI_MEAN_10Dec2026.csv", "amyloid": "UCBERKELEY_AMY_6MM_10Dec2026.csv",
          "vitals": "VITALS_10Dec2026.csv", "hachinski": "MODHACH_10Dec2026.csv", "medhist": "MEDHIST_10Dec2026.csv"}
WINDOW = {"dti": 30, "amyloid": 365, "vitals": 90, "hachinski": 365, "medhist": 3650}
DTI_BAD = ("severe", "failed", "incomplete", "fov", "field of view", "misregistration")
BMI_RANGE = (15.0, 60.0)
WMH_OFFSET = 0.1  # mL
MIN_SUBJECTS = 100  # a target is read only with at least this many subjects
KEEPS, LEVEL, LEVEL_INTERVAL, READABLE, DROPPED = 0.05, 0.02, 0.05, 0.05, 0.5  # rule F
NEW_FAMILY = "white matter and vascular"
BOOT_SEED = 173
REPLICA = 0.005


# --- the tables --------------------------------------------------------------------------------------------------


def when(text):
    text = (text or "").strip()[:10]
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            pass
    return None


def number(text, low=None, high=None):
    """A finite float within [low, high], or None (blank or text)."""
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or (low is not None and v < low) or (high is not None and v > high):
        return None
    return v


def scans(anchors_csv, ids):
    """subject -> (scan date, FLAIR image ID without its "I", icv) from stage 105's anchors table."""
    wanted, out = set(ids), {}
    with open(anchors_csv, newline="") as f:
        for r in csv.DictReader(f):
            s = r["subject"]
            if s in wanted:
                out[s] = (when(r.get("flair_date")) or when(r.get("t1_date")), (r.get("flair_image_id") or "").strip().lstrip("I"),
                          number(r.get("icv"), low=1e-9))
    return out


def rows_of(path, date_cols, subjects):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            s = (r.get("PTID") or "").strip()
            if s not in subjects:
                continue
            d = None
            for c in date_cols:
                d = when(r.get(c))
                if d:
                    break
            out.setdefault(s, []).append((d, r))
    return out


def nearest(recs, scan, window, ok):
    best = None
    for d, r in recs or ():
        if d is None or scan is None or not ok(r):
            continue
        gap = abs((d - scan).days)
        if gap <= window and (best is None or gap < best[0]):
            best = (gap, r)
    return best[1] if best else None


def dti_ok(r):
    return (r.get("STATUS") or "").strip() == "complete" and not any(b in (r.get("QC") or "").lower() for b in DTI_BAD)


def bmi_of(r):
    w, h = number(r.get("VSWEIGHT"), low=1e-9), number(r.get("VSHEIGHT"), low=1e-9)
    wu, hu = (r.get("VSWTUNIT") or "").strip(), (r.get("VSHTUNIT") or "").strip()
    if w is None or h is None or wu not in ("1", "1.0", "2", "2.0") or hu not in ("1", "1.0", "2", "2.0"):
        return None
    kg = w * 0.45359237 if wu.startswith("1") else w
    m = h * 0.0254 if hu.startswith("1") else h / 100.0
    b = kg / m**2
    return b if BMI_RANGE[0] <= b <= BMI_RANGE[1] else None


def labels(tables, anchors_csv, ids, train_ids):
    """subject -> {target: value} by the rules' matching, the amyloid tracer per subject, and the counts."""
    scan = scans(anchors_csv, ids)
    subjects = set(scan)
    values = {s: {} for s in ids}
    tracer = {}
    wmh_raw = {}
    with open(Path(tables) / TABLES["wmh"], newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            s = (r.get("PTID") or "").strip()
            if s not in subjects or (r.get("STATUS") or "").strip() == "BAD FLAIR":
                continue
            if (r.get("IMAGEUID") or "").strip().lstrip("I") != scan[s][1] or not scan[s][1]:
                continue
            v = number(r.get("TOTAL_WMH"), low=0.0)
            if v is not None:
                wmh_raw[s] = math.log(v + WMH_OFFSET)
    # stage 105's adjustment: a line on icv fitted on the training subjects
    fit = [s for s in train_ids if s in wmh_raw and scan.get(s, (None, None, None))[2]]
    if len(fit) >= 20:
        x = np.array([scan[s][2] for s in fit])
        slope, intercept = np.polyfit(x, np.array([wmh_raw[s] for s in fit]), 1)
        for s, v in wmh_raw.items():
            if scan[s][2]:
                values[s]["wmh_ucd"] = v - (intercept + slope * scan[s][2])
    dti = rows_of(Path(tables) / TABLES["dti"], ("EXAMDATE",), subjects)
    for s in subjects:
        r = nearest(dti.get(s), scan[s][0], WINDOW["dti"], dti_ok)
        if r is None:
            continue
        for key, col in (("fa", "FA_FULLWM"), ("md", "MD_FULLWM"), ("ad", "AD_FULLWM"), ("rd", "RD_FULLWM")):
            v = number(r.get(col), low=1e-12)
            if v is not None:
                values[s][key] = v
        for t in TRACTS:
            for m in ("FA", "MD"):
                v = number(r.get(f"{m}_{t}"), low=1e-12)
                if v is not None:
                    values[s][f"{m.lower()}_{t.lower()}"] = v
    amy = rows_of(Path(tables) / TABLES["amyloid"], ("SCANDATE",), subjects)
    for s in subjects:
        r = nearest(amy.get(s), scan[s][0], WINDOW["amyloid"], lambda r: number(r.get("CENTILOIDS")) is not None)
        if r is None:
            continue
        values[s]["centiloid"] = number(r.get("CENTILOIDS"))
        tracer[s] = (r.get("TRACER") or "").strip()
        status = number(r.get("AMYLOID_STATUS"), low=0, high=1)
        if status is not None:
            values[s]["amyloid_positive"] = status
    vit = rows_of(Path(tables) / TABLES["vitals"], ("VISDATE", "USERDATE"), subjects)
    for s in subjects:
        for key, col, lo, hi in (("sbp", "VSBPSYS", 50, 260), ("dbp", "VSBPDIA", 20, 160), ("pulse", "VSPULSE", 20, 200)):
            r = nearest(vit.get(s), scan[s][0], WINDOW["vitals"], lambda r, c=col, a=lo, b=hi: number(r.get(c), a, b) is not None)
            if r is not None:
                values[s][key] = number(r.get(col))
        r = nearest(vit.get(s), scan[s][0], WINDOW["vitals"], lambda r: bmi_of(r) is not None)
        if r is not None:
            values[s]["bmi"] = bmi_of(r)
    hach = rows_of(Path(tables) / TABLES["hachinski"], ("VISDATE", "USERDATE"), subjects)
    for s in subjects:
        r = nearest(hach.get(s), scan[s][0], WINDOW["hachinski"], lambda r: number(r.get("HMSCORE"), 0, 20) is not None)
        if r is not None:
            values[s]["hachinski"] = number(r.get("HMSCORE"))
    med = rows_of(Path(tables) / TABLES["medhist"], ("VISDATE", "USERDATE"), subjects)
    for s in subjects:
        r = nearest(med.get(s), scan[s][0], WINDOW["medhist"], lambda r: True)
        if r is None:
            continue
        for key, col in MEDHIST.items():
            v = number(r.get(col), 0, 1)
            if v is not None:
                values[s][key] = v
    counts = Counter(t for row in values.values() for t in row)
    counts["subjects"] = len(ids)
    return values, tracer, {t: int(counts.get(t, 0)) for t in ("subjects",) + RULE_TARGETS + DESCRIBED_TARGETS}


def tracer_onehot(tracer, s, kinds=("FBP", "FBB", "NAV")):
    return [float(tracer.get(s) == k) for k in kinds[1:]]


# --- the readout -------------------------------------------------------------------------------------------------


def cross_read(x, y, cov, folds):
    """Per fold: y (n, k) residualized on cov (if given) by least squares with an intercept fitted on the other folds,
    then stage 105's kernel readout fitted there. Returns every row's out-of-fold residual target and prediction, for
    the adjusted (cov) and the unadjusted forms side by side: (y_adj, pred_adj, y_raw, pred_raw)."""
    n, k = y.shape
    ya, pa, yr, pr = (np.zeros((n, k)) for _ in range(4))
    for held in folds:
        fit = np.setdiff1d(np.arange(n), held)
        y_fit, y_held = y[fit], y[held]
        if cov is not None:
            design_fit = np.column_stack([np.ones(len(fit)), cov[fit]])
            design_held = np.column_stack([np.ones(len(held)), cov[held]])
            coef = np.linalg.lstsq(design_fit, y_fit, rcond=None)[0]
            a_fit, a_held = y_fit - design_fit @ coef, y_held - design_held @ coef
        else:
            a_fit, a_held = y_fit, y_held
        pred = A.predict(np.asarray(x[fit], dtype=np.float64), np.asarray(x[held], dtype=np.float64),
                         np.column_stack([a_fit, y_fit]))["kernel"]
        ya[held], pa[held] = a_held, pred[:, :k]
        yr[held], pr[held] = y_held, pred[:, k:]
    return ya, pa, yr, pr


def groups_of(values, all_ids, targets):
    """Targets sharing the same subjects, read together: (rows, [targets])."""
    by = {}
    for t in targets:
        rows = tuple(i for i, s in enumerate(all_ids) if t in values[s])
        if len(rows) >= MIN_SUBJECTS:
            by.setdefault(rows, []).append(t)
    return [(np.array(rows, dtype=int), ts) for rows, ts in by.items()]


def read_all(reps, values, tracer, acq, all_ids, targets, labels_wanted, boot_n=None):
    """Per target: for every representation and view, the pooled R2 (adjusted and unadjusted) and the adjusted form's
    bootstrap samples (the same resamples for every representation)."""
    out, boots = {}, {}
    for rows, ts in groups_of(values, all_ids, targets):
        keep = np.array([i for i in rows if all_ids[i] in acq], dtype=int)
        if len(keep) < MIN_SUBJECTS:
            continue
        ids = [all_ids[i] for i in keep]
        y = np.array([[values[s][t] for t in ts] for s in ids], dtype=np.float64)
        cov = np.array([acq[s] for s in ids], dtype=np.float64)
        if "centiloid" in ts or "amyloid_positive" in ts:
            cov = np.column_stack([cov, [tracer_onehot(tracer, s) for s in ids]])
        folds = T.fold_list(len(keep))
        counts = T.counts_of(len(keep), boot_n=boot_n, seed=BOOT_SEED)
        for t in ts:
            out[t] = {"n": int(len(keep)), "r2": {}, "r2_unadjusted": {}}
        for label in labels_wanted:
            if label not in reps:
                continue
            x_all = N.stacked(reps[label])
            for v, view in enumerate(VIEWS):
                ya, pa, yr, pr = cross_read(x_all[v][keep], y, cov, folds)
                for j, t in enumerate(ts):
                    out[t]["r2"].setdefault(label, {})[view] = T.pooled(ya[:, [j]], pa[:, [j]])
                    out[t]["r2_unadjusted"].setdefault(label, {})[view] = T.pooled(yr[:, [j]], pr[:, [j]])
                    boots[(t, label, view)] = T.boot_pooled(ya[:, [j]], pa[:, [j]], counts)
            print(f"read {label} for {', '.join(ts[:4])}{'...' if len(ts) > 4 else ''} on {len(keep)} subjects", flush=True)
    return out, boots


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def deltas(read, boots, sides):
    """Per target, resolution and view: Δ = median R2 over the contrastive labels - median over the autoencoder
    labels, with its paired interval; and whether some representation there reads the target at READABLE."""
    out = {}
    for t, block in read.items():
        out[t] = {}
        for res, (c_labels, ae_labels, others) in sides.items():
            have_c = [c for c in c_labels if c in block["r2"]]
            have_a = [a for a in ae_labels if a in block["r2"]]
            if not have_c or not have_a:
                continue
            cell = {"readable": max(block["r2"][lab][v] for lab in have_c + have_a + [o for o in others if o in block["r2"]]
                                    for v in VIEWS) >= READABLE}
            for view in VIEWS:
                c = float(np.median([block["r2"][lab][view] for lab in have_c]))
                a = float(np.median([block["r2"][lab][view] for lab in have_a]))
                cb = np.median([boots[(t, lab, view)] for lab in have_c], axis=0)
                ab = np.median([boots[(t, lab, view)] for lab in have_a], axis=0)
                cell[view] = {"contrastive": c, "autoencoder": a, "delta": summary(c - a, cb - ab)}
            out[t][res] = cell
    return out


# --- rule L: the contrastive-only content named --------------------------------------------------------------------


def new_family(values, tracer, acq, all_ids):
    """The sixth family: the six rule targets on the subjects that have all six, each residualized on acquisition (and
    centiloid on the tracer too) by least squares over those subjects."""
    rows = [i for i, s in enumerate(all_ids) if all(t in values[s] for t in RULE_TARGETS) and s in acq]
    if len(rows) < 50:
        return np.array(rows, dtype=int), np.zeros((len(rows), len(RULE_TARGETS)))
    ids = [all_ids[i] for i in rows]
    x = np.array([[values[s][t] for t in RULE_TARGETS] for s in ids], dtype=np.float64)
    cov = np.array([acq[s] for s in ids], dtype=np.float64)
    out = np.zeros_like(x)
    for j, t in enumerate(RULE_TARGETS):
        c = np.column_stack([cov, [tracer_onehot(tracer, s) for s in ids]]) if t == "centiloid" else cov
        design = np.column_stack([np.ones(len(ids)), c])
        out[:, j] = x[:, j] - design @ np.linalg.lstsq(design, x[:, j], rcond=None)[0]
    return np.array(rows, dtype=int), out


def name_block(block, fams):
    """Rule N's numbers and names for a built content block (per view, its top directions), with the sixth family."""
    out = {}
    for view in VIEWS:
        b = block[view]
        entry = {k: b[k] for k in ("P_E", "P_E_then_partners", "share", "variance", "D")}
        entry["directions"] = []
        for k in range(N.TOP):
            n_r2, raw = N.read_families(b["scores"][:, k], fams)
            entry["directions"].append({"variance": b["variance"][k], "N": n_r2, "raw": raw, "name": N.name_of(n_r2)})
        out[view] = entry
    return out


def with_new_family():
    """Stage 143's families and the adjusted ones, with the sixth family added (read by its gain over anatomy)."""
    if NEW_FAMILY not in N.FAMILIES:
        N.FAMILIES = N.FAMILIES + (NEW_FAMILY,)
        N.ADJUSTED = N.ADJUSTED + (NEW_FAMILY,)


def rule_l(reps, all_ids, n_train, values, tracer, acq, a):
    import both_views as BV
    import nuisance as NU

    folds = T.fold_list(len(all_ids))
    built = N.build(reps, folds, es=(N.AES,))["+".join(N.AES)]
    a1 = BV.a1_content(reps, folds)
    volumes = N.bank_volumes(a.bank3, all_ids)
    geometry = {s: sum((N.geometry_of(volumes[k][i]) for k in N.BANK_VIEWS), []) for i, s in enumerate(all_ids)}
    geometry = {s: g for s, g in geometry.items() if np.isfinite(g).all()}
    stats = {s: v.reshape(-1) for s, v in NU.bank_stats(a.bank3, set(all_ids)).items() if np.isfinite(v).all()}
    fams, _, counts = N.label_families({"all": all_ids, "n_train": n_train}, a.anchors, a.freesurfer, a.manifest,
                                       (a.demographics, a.apoe, a.plasma, a.mmse), stats, geometry)
    fams[NEW_FAMILY] = new_family(values, tracer, acq, all_ids)
    counts[NEW_FAMILY] = int(len(fams[NEW_FAMILY][0]))
    with_new_family()
    return {"family_subjects": counts, "contrastive": name_block(built, fams), "autoencoder_A1": name_block(a1, fams)}


# --- described: stage 148's direct tests with the new targets ------------------------------------------------------


def direct_tests(reps, all_ids, values, acq):
    import leftover_tests as L
    import swap_tests as S

    L.TARGETS = RULE_TARGETS  # the six rule targets in place of stage 147's
    out = {}
    for arm in ("C147", "A1"):
        l, l_share, shares, other = S.arm_content(reps, arm, len(all_ids))
        out[arm] = {"shares": shares, "l_share": l_share, "leak": S.leak(l, other),
                    "tests": S.arm_tests(arm, l, other, values, {}, acq, all_ids, kinds=("strong+acq",))}
        print(f"direct {arm}: leak {out[arm]['leak']:.3f}, {len(S.associated(out[arm]['tests']['strong+acq']))} "
              f"of {len(RULE_TARGETS)} associated", flush=True)
    return out


# --- score (cluster) -----------------------------------------------------------------------------------------------


def representations(a):
    codes = {f"{C3}_s{s}": f"{a.exports}/{C3}_s{s}.npz" for s in SEEDS}
    codes.update({f"2mm_s{s}": f"{a.exports}/{C2}_s{s}.npz" for s in SEEDS})
    codes.update({"ae64": a.ae64, "ae64_s1": a.ae64s1, "ae64_s2": a.ae64s2, "ae16": a.ae16})
    codes.update({f"ae96u20_s{s}": f"{a.ae_dir157}/ae96_u20_s{s}/trained.npz" for s in SEEDS})
    one_mm = [s for s in SEEDS if Path(f"{a.exports1}/{C1}_s{s}.npz").exists()]
    if len(one_mm) >= 2:
        codes.update({f"1mm_s{s}": f"{a.exports1}/{C1}_s{s}.npz" for s in one_mm})
        codes.update({f"ae192u20_s{s}": f"{a.ae_dir157}/ae192_u20_s{s}/trained.npz" for s in SEEDS})
    reps, ids = A.representations(codes, {}, [], a.bank3)
    reps["image_3mm"] = reps.pop("image")
    s = A.image_scores(a.bank2)
    held = np.concatenate([s["ids_val"], s["ids_test"]])
    if not (np.array_equal(s["ids_train"], ids[0]) and np.array_equal(held, ids[1])):
        raise SystemExit("the 2 mm bank's subjects differ from the codes'")
    reps["image_2mm"] = ("image", s["train"].shape[2], None, s["train"], np.concatenate([s["val"], s["test"]], axis=1))
    reps = T.with_reduced(dict(reps), [f"{C3}_s{s}" for s in SEEDS], k=14)
    return reps, ids, one_mm


def sides_of(one_mm):
    sides = {"2mm": ([f"2mm_s{s}" for s in SEEDS], [f"ae96u20_s{s}" for s in SEEDS], ["image_2mm"]),
             "3mm": ([f"{C3}_s{s}@pc14" for s in SEEDS], ["ae64", "ae64_s1", "ae64_s2"], ["image_3mm"])}
    described = {"3mm_full_width": ([f"{C3}_s{s}" for s in SEEDS], ["ae64", "ae64_s1", "ae64_s2"], []),
                 "3mm_ae16": ([f"{C3}_s{s}@pc14" for s in SEEDS], ["ae16"], [])}
    if len(one_mm) >= 2:
        described["1mm"] = ([f"1mm_s{s}" for s in one_mm], [f"ae192u20_s{s}" for s in SEEDS], [])
    return sides, described


def save(report, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))


def score(out, a):
    import swap_tests as S

    reps, ids, one_mm = representations(a)
    all_ids = np.concatenate(ids).astype(str)
    values, tracer, counts = labels(a.tables, a.anchors, list(all_ids), set(ids[0].astype(str)))
    acq = S.acquisition_table(a.manifest, a.anchors, all_ids)
    report = {"subjects": {"train": len(ids[0]), "heldout": len(ids[1]), "with_acquisition": len(acq)},
              "counts": counts, "one_mm_seeds": one_mm,
              "tracers": dict(Counter(tracer.get(s, "none") for s in all_ids if "centiloid" in values[s]))}
    print(f"counts: {counts}", flush=True)
    sides, described = sides_of(one_mm)
    wanted = list(dict.fromkeys(lab for blk in list(sides.values()) + list(described.values())
                                for group in blk for lab in group))
    read, boots = read_all(reps, values, tracer, acq, all_ids, RULE_TARGETS + DESCRIBED_TARGETS, wanted)
    report["read"] = read
    report["F"] = deltas(read, boots, sides)
    report["F_described"] = deltas(read, boots, described)
    save(report, out)
    report["direct"] = direct_tests(reps, all_ids, values, acq)
    save(report, out)
    report["L"] = rule_l(reps, all_ids, len(ids[0]), values, tracer, acq, a)
    save(report, out)
    print("SCORE", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def verdict_view(d):
    if d["point"] >= KEEPS and d["lo"] > 0:
        return "contrastive keeps more"
    if d["point"] <= -KEEPS and d["hi"] < 0:
        return "autoencoder keeps more"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "level"
    return "unresolved"


def verdict_target(cell):
    """A target's verdict at one resolution, and whether the side that keeps more drops it in the other code."""
    if not cell["readable"]:
        return "unreadable", False
    views = {view: verdict_view(cell[view]["delta"]) for view in VIEWS}
    for side, other in (("contrastive", "autoencoder"), ("autoencoder", "contrastive")):
        keeps = [v for v in VIEWS if views[v] == f"{side} keeps more"]
        if keeps and not any(views[v] == f"{other} keeps more" for v in VIEWS):
            dropped = any(cell[v][other] <= DROPPED * cell[v][side] for v in keeps)
            return f"{side} keeps more", dropped
    if all(views[v] == "level" for v in VIEWS):
        return "level", False
    return "unresolved", False


def verdict_f(f):
    dropped, keeps = [], []
    for t in RULE_TARGETS:
        for res, cell in f.get(t, {}).items():
            v, d = verdict_target(cell)
            if "keeps more" in v:
                keeps.append((t, res, v))
                if d:
                    dropped.append((t, res, v.split()[0]))
    if dropped:
        return "kept by one, dropped by the other", dropped
    if not keeps:
        return "none", []
    return "partly", keeps


def verdict_l(named):
    first = [named[view]["directions"][0]["name"] for view in VIEWS]
    if all(n == f"named by {NEW_FAMILY}" for n in first):
        return "named by the new labels"
    every = [d["name"] for view in VIEWS for d in named[view]["directions"]]
    if any(NEW_FAMILY in n for n in every):
        return "partly"
    return "not named"


def rules(path, stage143, stage148, summary_path=None):
    rep = json.loads(Path(path).read_text())
    s143 = json.loads(Path(stage143).read_text())
    s148 = json.loads(Path(stage148).read_text())
    shares = {view: abs(rep["L"]["contrastive"][view]["share"] - s143["ae64+ae16"][view]["share"]) for view in VIEWS}
    leak = abs(rep["direct"]["C147"]["leak"] - s148["arms"]["C147"]["leak"])
    ok = all(x <= REPLICA for x in shares.values()) and leak <= REPLICA
    f_verdict, which = verdict_f(rep["F"])
    l_verdict = verdict_l(rep["L"]["contrastive"]) if ok else "not read"
    lines = ["== Stage 173: the new ADNI labels against the codes (acquisition-adjusted targets, kernel R², cross-fitted)",
             "   subjects per target: " + ", ".join(f"{t} {rep['counts'].get(t, 0)}" for t in RULE_TARGETS)
             + f"; amyloid tracers {rep['tracers']}",
             f"   replicas (for L and the direct tests): stage 143's shares T1 {shares['T1']:.4f}, FLAIR {shares['FLAIR']:.4f}; "
             f"stage 148's C147 leak {leak:.4f} -> {'hold' if ok else 'FAIL'}",
             f"   F: {f_verdict}" + (f" ({'; '.join(' '.join(map(str, w)) for w in which)})" if which else "")]
    for t in RULE_TARGETS:
        for res, cell in rep["F"].get(t, {}).items():
            v, d = verdict_target(cell)
            per = "; ".join(f"{view} C {cell[view]['contrastive']:.3f} vs AE {cell[view]['autoencoder']:.3f}, Δ "
                            f"{cell[view]['delta']['point']:+.3f} [{cell[view]['delta']['lo']:+.3f}, {cell[view]['delta']['hi']:+.3f}]"
                            for view in VIEWS)
            lines.append(f"     {t:<10} {res}: {per} -> {v}{' (dropped)' if d else ''}")
    lines.append("   described comparisons:")
    for t in RULE_TARGETS:
        for res, cell in rep["F_described"].get(t, {}).items():
            per = "; ".join(f"{view} Δ {cell[view]['delta']['point']:+.3f} [{cell[view]['delta']['lo']:+.3f}, "
                            f"{cell[view]['delta']['hi']:+.3f}]" for view in VIEWS)
            lines.append(f"     {t:<10} {res}: {per}")
    lines.append("   described targets (2 mm, contrastive median vs autoencoder median, T1 | FLAIR):")
    for t in DESCRIBED_TARGETS:
        cell = rep["F"].get(t, {}).get("2mm")
        if cell and (t in ("hachinski", "dbp", "pulse", "ad", "rd", "amyloid_positive") or t in MEDHIST):
            lines.append(f"     {t:<16} n {rep['read'][t]['n']}: " + " | ".join(
                f"{cell[v]['contrastive']:.3f} vs {cell[v]['autoencoder']:.3f}" for v in VIEWS))
    tracts = [t for t in DESCRIBED_TARGETS if t.startswith(("fa_", "md_")) and "2mm" in rep["F"].get(t, {})]
    if tracts:
        ds = [rep["F"][t]["2mm"][v]["delta"]["point"] for t in tracts for v in VIEWS]
        lines.append(f"     per-tract FA and MD at 2 mm ({len(tracts)} targets × 2 views): Δ median {np.median(ds):+.3f}, "
                     f"range {min(ds):+.3f} to {max(ds):+.3f}")
    lines.append(f"   L (stage 143's content at 3 mm, with the sixth family on {rep['L']['family_subjects'].get(NEW_FAMILY)} "
                 f"subjects): {l_verdict}")
    for key in ("contrastive", "autoencoder_A1"):
        for view in VIEWS:
            for k, d in enumerate(rep["L"][key][view]["directions"]):
                lines.append(f"     {key} {view} d{k + 1} ({d['variance']:.2f}): " + ", ".join(
                    f"{f} {N.fmt_r2(d['N'].get(f))}" for f in N.FAMILIES + (NEW_FAMILY,) if f in d["N"])
                    + f" -> {d['name']}")
    for arm, block in rep["direct"].items():
        cell = block["tests"]["strong+acq"]
        lines.append(f"   direct, {arm} (strong + acquisition, leak {block['leak']:.3f}): " + "; ".join(
            f"{t} {r['partial_r2']:.3f} q {r['q']:.3f}" for t, r in cell["targets"].items() if r))
    v = {"replicas": ok, "F": f_verdict, "F_which": which, "L": l_verdict}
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
    for name in ("tables", "exports", "exports1", "ae_dir157", "ae64", "ae64s1", "ae64s2", "ae16", "bank3", "bank2",
                 "anchors", "freesurfer", "manifest", "demographics", "apoe", "plasma", "mmse"):
        s.add_argument(f"--{name.replace('_', '-')}", dest=name, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    for name in ("stage143", "stage148"):
        r.add_argument(f"--{name}", required=True)
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.stage143, a.stage148, a.summary)


if __name__ == "__main__":
    main()
