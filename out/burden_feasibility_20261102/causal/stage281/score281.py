"""Stage 281 (rules in causal/stage281/NOTES.md, written 20 Dec before this code or any result): does the best recent
contrastive code (stage 272's R_stop: E512 on the scan alone, stopped early) read features the autoencoder (stage 175's
ae512, the same network trained to rebuild the scan) fails to read? Every ADNI label we hold is read from both codes,
and (described) from ae512's untrained twin and the image's 64 components, by stage 187's reader with stage 260 W's grids
(core281). Rule F per feature; the false count from noise check N (sim281.py).

  python score281.py score OUT --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV --demographics CSV
      --apoe CSV --plasma CSV --mmse CSV --tables146 DIR --tables173 DIR --ashs CSV          # cluster, CPU
  python score281.py rules SCORE --sim SIM --refs DIR [--summary TXT] [--json JSON] [--figure PNG]   # PC

--refs is the PC's causal/ folder (stage 142's, 146's, 173's, 208's and 272's score.json, for gates L and T).
Run with PYTHONPATH=<stage281>:<stage260>:<stage251>:<stage187>:<stage208>[:<stage90>]:<stage root>:shim:.
Everything written is an aggregate over people: reads, counts and settings; no subject ID.
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

import core281 as C

SEEDS = C.SEEDS
VIEWS = C.VIEWS
STOPS = {42: 8000, 1: 16000, 2: 8000}  # stage 272's stopping points (gate T)
R_RUN = "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s{}"
PATHS = {"R": "stage272/exports_ckpt/" + R_RUN + "_step{}k.npz", "A": "stage175/ae96_u512_s{}/trained.npz",
         "twin": "stage175/ae96_u512_s{}/untrained.npz"}
LABS = {"R": [f"Rstop_s{s}" for s in SEEDS], "A": [f"ae512_s{s}" for s in SEEDS]}
TWIN = [f"ae512_s{s}@untrained" for s in SEEDS]  # adni_anchors.UNTRAINED
IMAGE = "image"
ALL = LABS["R"] + LABS["A"] + TWIN + [IMAGE]
NAMES = {"R": "R_stop", "A": "ae512"}
GATE_R = {"R": {"whole": 0.280704, "own": 0.232381}, "A": {"whole": 0.240432, "own": 0.184586}}  # stages 272, 251
TOL = 0.002
TABLES = ("whole", "own")
FS_FAMILY = {"whole": "FreeSurfer whole", "own": "FreeSurfer own parts"}
COGNITION, PROGNOSIS, FLUIDS = "cognition and diagnosis", "prognosis", "fluids and PET"
WHITE, PERSON, SUBFIELDS = "white matter", "vascular and person", "hippocampal subfields"
FAMILIES = ("FreeSurfer whole", "FreeSurfer own parts", COGNITION, PROGNOSIS, FLUIDS, WHITE, PERSON, SUBFIELDS)
STAGE142 = {"age": PERSON, "male": PERSON, "education": PERSON, "apoe4": PERSON, "ptau217": FLUIDS, "ab42_40": FLUIDS,
            "nfl": FLUIDS, "gfap": FLUIDS, "mmse": COGNITION, "diagnosis": COGNITION}
TRACER_LABELS = ("centiloid", "amyloid_positive")
PEOPLE = {"train": 1121, "heldout": 431}  # gate T: every code's people
SUBJECT_ID = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")  # gate S


def family_146(name):
    if name in ("cdrsb_slope", "adas13_slope", "conversion"):
        return PROGNOSIS
    if name.startswith(("tau_", "csf_")):
        return FLUIDS
    if name in ("left_handed", "hispanic", "not_white"):
        return PERSON
    return COGNITION


def family_173(name):
    if name in TRACER_LABELS:
        return FLUIDS
    if name == "wmh_ucd" or name in ("fa", "md", "ad", "rd") or name.startswith(("fa_", "md_")):
        return WHITE
    return PERSON


# --- the labels (cluster) --------------------------------------------------------------------------------------------


def clinical_labels(a, all_ids, train_ids):
    """subject -> {label: value} from the four builders, unchanged, with each label's family and the builders' counts.
    ASHS subfields are residualized on log ASHS ICV by a line fitted on the training people (NOTES.md)."""
    import added_value as V
    import biomarker_graph as G
    import more_labels as ML
    import new_labels as NL
    import subfields208 as SF

    v142, c142 = V.clinical(a.anchors, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse)
    main = G.main_subjects(a.anchors, a.manifest)
    v146, c146 = ML.targets(a.tables146, main)
    v173, tracer, c173 = NL.labels(a.tables173, a.anchors, list(all_ids), set(train_ids))
    ashs, c208, _ = SF.match_ashs(a.ashs, SF.bank_scans(a.anchors))
    names_ashs = [f"ashs_{s.lower()}" for s in SF.SUBFIELDS]
    fit = [s for s in train_ids if s in ashs]
    icv = np.array([ashs[s]["icv"] for s in fit])
    ys = np.array([ashs[s]["y"] for s in fit])
    coef = [np.polyfit(icv, ys[:, j], 1) for j in range(ys.shape[1])]
    values, family, source = {s: {} for s in all_ids}, {}, {}
    for name, src, fam in (("142", v142, lambda n: STAGE142[n]), ("146", v146, family_146), ("173", v173, family_173)):
        for s, row in src.items():
            if s in values:
                for k, x in row.items():
                    if source.setdefault(k, name) != name:
                        raise SystemExit(f"label {k} comes from stages {source[k]} and {name}")
                    if x is not None and np.isfinite(float(x)):
                        values[s][k] = float(x)
                        family[k] = fam(k)
    for s, r in ashs.items():
        if s in values:
            for j, k in enumerate(names_ashs):
                if source.setdefault(k, "208") != "208":
                    raise SystemExit(f"label {k} comes from stages {source[k]} and 208")
                values[s][k] = float(r["y"][j] - (coef[j][1] + coef[j][0] * r["icv"]))
                family[k] = SUBFIELDS
    counts = {"142": c142, "146": c146, "173": c173, "208": c208, "ashs_fit": len(fit)}
    return values, family, tracer, counts


def groups_of(values, all_ids, acq, labels):
    """Labels on the same people (with acquisition), read together; the amyloid labels apart (they take the tracer)."""
    by = {}
    for t in labels:
        rows = tuple(i for i, s in enumerate(all_ids) if t in values[s] and s in acq)
        by.setdefault((rows, t in TRACER_LABELS), []).append(t)
    return [(np.array(rows, dtype=int), tracer, ts) for (rows, tracer), ts in by.items()]


# --- one group's features with the described extras ------------------------------------------------------------------


def described(res, j):
    """The extras rule F does not read, for feature j: the twin and the image, the ridge reads, all people."""
    out = {}
    for key, labs in (("twin", TWIN), ("image", [IMAGE])):
        if all(lab in res["r2h"] for lab in labs):
            p, _, v = C.code_stats(res, labs)
            out[key], out[f"{key}_views"] = float(p[j]), [float(x) for x in v[:, j]]
    for code in ("R", "A"):
        out[f"{code}_ridge"] = float(C.code_stats(res, LABS[code], readout="linear")[0][j])
        out[f"{code}_all"] = float(C.code_stats(res, LABS[code], key="r2")[0][j])
    return out


def group_features(res, names, family, labels=None):
    feats = C.features(res, names, LABS["R"], LABS["A"])
    for j, f in enumerate(feats):
        f.update(described(res, j))
        ends = {code: C.ends_of(res, LABS[code], j) for code in ("R", "A")}
        f.update({"family": family if isinstance(family, str) else family[names[j]], "n": res["n"],
                  "held": res["held"], "in_rules": res["held"] >= C.MIN_HELD, "ends": ends,
                  "at_end": {code: C.at_end(e) for code, e in ends.items()}})
        if labels:
            f["label"] = labels.get(names[j], names[j])
    return feats


# --- the score (cluster) ---------------------------------------------------------------------------------------------


def code_paths(root):
    root = Path(root)
    codes = {f"Rstop_s{s}": root / PATHS["R"].format(s, STOPS[s] // 1000) for s in SEEDS}
    codes.update({f"ae512_s{s}": root / PATHS["A"].format(s) for s in SEEDS})
    floors = {f"ae512_s{s}": root / PATHS["twin"].format(s) for s in SEEDS}
    return codes, floors


def export_steps(codes):
    out = {}
    for lab, p in codes.items():
        if lab.startswith("Rstop"):
            with np.load(p) as d:
                out[lab] = int(json.loads(str(d["meta"]))["step"])
    return out


def m_of(res, labs, readable):
    import width as W

    q, _ = W.per_measure(res["r2h"], res["boot"], labs)
    return float(q[readable].mean())


def freesurfer(reps, ids, a, out):
    """Stage 187's table (stage 260's anatomy() calls in the same order): per table, gate R under the old grid, then
    every feature under the wide grid."""
    import adni_anchors as A
    import own_parts as O
    import score260
    import shared_measures as SM
    import width as W

    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    n_train = len(ids[0])
    rows = np.concatenate([rows_tr, n_train + rows_he])
    labels = SM.names_of()
    out["freesurfer"] = {"people": {"train": int(len(rows_tr)), "heldout": int(len(rows_he))}, "measures": len(names)}
    old, wide = C.predict_k("old"), C.predict_k("wide")
    for k in (0, W.RULE_K):
        key = "whole" if k == 0 else "own"
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        y = np.vstack([y_tr, y_he])
        t0 = time.time()
        score260.RECORD.clear()
        res = C.read_group(reps, rows, n_train, y, old, labels=LABS["R"] + LABS["A"] + [IMAGE],
                           boot_seed=C.BOOT_SEED_FS)
        readable = np.maximum(res["r2"][IMAGE]["T1"]["kernel"], res["r2"][IMAGE]["FLAIR"]["kernel"]) >= W.READABLE
        gate = {"readable": int(readable.sum()), "M": {c: m_of(res, LABS[c], readable) for c in ("R", "A")},
                "settings": score260.settings_summary(score260.RECORD, score260.GRIDS["old"])}
        score260.RECORD.clear()
        res = C.read_group(reps, rows, n_train, y, wide, labels=ALL, boot_seed=C.BOOT_SEED_FS)
        feats = group_features(res, names, FS_FAMILY[key], labels)
        for f, r in zip(feats, readable):
            f["image_readable_old"] = bool(r)
        out["freesurfer"][key] = {"gate": gate, "features": feats, "M_wide": {
            c: m_of(res, LABS[c], readable) for c in ("R", "A")},
            "settings": score260.settings_summary(score260.RECORD, score260.GRIDS["wide"])}
        print(f"freesurfer {key}: {len(names)} measures, {gate['readable']} readable; gate M "
              f"{json.dumps({c: round(m, 6) for c, m in gate['M'].items()})}; cells {json.dumps(C.counts(feats))}; "
              f"{time.time() - t0:.0f} s", flush=True)


def clinical(reps, ids, a, out):
    import new_labels as NL
    import score260
    import swap_tests as SW

    all_ids = np.concatenate(ids).astype(str)
    n_train = len(ids[0])
    values, family, tracer, counts = clinical_labels(a, all_ids, list(ids[0].astype(str)))
    acq = SW.acquisition_table(a.manifest, a.anchors, all_ids)
    labels = sorted(family)
    out["labels"] = {"counts": counts, "with_acquisition": len(acq), "labels": len(labels),
                     "acquisition_columns": int(len(next(iter(acq.values())))) if acq else 0,
                     "families": {f: sum(family[t] == f for t in labels) for f in FAMILIES if f in family.values()}}
    wide = C.predict_k("wide")
    score260.RECORD.clear()
    feats, groups, skipped = [], [], {}
    for rows, needs_tracer, ts in groups_of(values, all_ids, acq, labels):
        if len(rows) < C.MIN_PEOPLE:
            for t in ts:
                skipped[t] = int(len(rows))
            continue
        t0 = time.time()
        ids_g = all_ids[rows]
        y = np.array([[values[s][t] for t in ts] for s in ids_g], dtype=np.float64)
        cov = np.array([acq[s] for s in ids_g], dtype=np.float64)
        if needs_tracer:
            cov = np.column_stack([cov, [NL.tracer_onehot(tracer, s) for s in ids_g]])
        res = C.read_group(reps, rows, n_train, y, wide, cov=cov, labels=ALL, boot_seed=C.BOOT_SEED)
        feats += group_features(res, ts, family)
        groups.append({"labels": ts, "n": res["n"], "held": res["held"], "tracer": bool(needs_tracer),
                       "seconds": round(time.time() - t0, 1)})
        print(f"clinical: {len(ts)} labels on {res['n']} people ({res['held']} held out), "
              f"{time.time() - t0:.0f} s; {', '.join(ts[:4])}{'...' if len(ts) > 4 else ''}", flush=True)
    out["clinical"] = {"features": feats, "groups": groups, "skipped": skipped,
                       "settings": score260.settings_summary(score260.RECORD, score260.GRIDS["wide"])}


def score(path, a):
    import adni_anchors as A

    codes, floors = code_paths(a.adni)
    missing = sorted(str(p) for p in list(codes.values()) + list(floors.values()) if not p.exists())
    if missing:
        raise SystemExit(f"missing: {missing}")
    reps, ids = A.representations({k: str(p) for k, p in codes.items()}, {k: str(p) for k, p in floors.items()}, [],
                                  a.bank2)
    out = {"subjects": {"train": int(len(ids[0])), "heldout": int(len(ids[1]))}, "steps": export_steps(codes),
           "units": {k: int(r[1]) for k, r in reps.items()}, "codes": sorted(reps)}
    s272 = Path(a.adni) / "stage272" / "score.json"
    out["stage272_stops"] = json.loads(s272.read_text())["stops"] if s272.exists() else None
    print(f"codes {sorted(reps)}; {out['subjects']}; steps {out['steps']}", flush=True)
    freesurfer(reps, ids, a, out)
    Path(path).write_text(json.dumps(out, indent=1))
    clinical(reps, ids, a, out)
    Path(path).write_text(json.dumps(out, indent=1))
    print(f"SCORE {path}", flush=True)


# --- the rules (PC) --------------------------------------------------------------------------------------------------


def all_features(sc):
    feats = []
    for key in TABLES:
        feats += sc["freesurfer"][key]["features"]
    feats += sc["clinical"]["features"]
    return feats


def gate_r(sc):
    out = {}
    for key in TABLES:
        m = sc["freesurfer"][key]["gate"]["M"]
        out[key] = {c: {"M": m[c], "expected": GATE_R[c][key], "ok": abs(m[c] - GATE_R[c][key]) <= TOL} for c in m}
    return out, all(v["ok"] for blk in out.values() for v in blk.values())


def gate_t(sc, refs=None):
    steps_ok = sc["steps"] == {f"Rstop_s{s}": STOPS[s] for s in SEEDS}
    seeds_ok = all(all(lab in sc["codes"] for lab in LABS[c]) for c in LABS) and sc["subjects"] == PEOPLE
    stops = sc.get("stage272_stops")
    stops_ok = stops is not None and {int(k): v for k, v in stops.items()} == STOPS
    if refs is not None:
        p = Path(refs) / "stage272" / "score.json"
        stops_ok = stops_ok and p.exists() and {int(k): v for k, v in json.loads(p.read_text())["stops"].items()} == STOPS
    return {"steps": steps_ok, "seeds": seeds_ok, "stops": stops_ok}, steps_ok and seeds_ok and stops_ok


def gate_l(sc, refs):
    """Each builder's counts against its own stage's score.json."""
    refs = Path(refs)
    got = sc["labels"]["counts"]
    want = {"142": json.loads((refs / "stage142" / "score.json").read_text())["counts"],
            "146": json.loads((refs / "stage146" / "score.json").read_text())["counts"],
            "173": json.loads((refs / "stage173" / "score.json").read_text())["counts"],
            "208": {"QC at least 2 on both sides":
                    json.loads((refs / "stage208" / "score.json").read_text())["subjects"]["ashs"]
                    ["QC at least 2 on both sides"]}}
    out = {}
    for k, w in want.items():
        g = got.get(k, {})
        diff = {t: (g.get(t), v) for t, v in w.items() if g.get(t) != v}
        out[k] = {"ok": not diff, "differ": diff}
    return out, all(v["ok"] for v in out.values())


def gate_s(score_path):
    """No subject ID anywhere in the score copied back."""
    found = SUBJECT_ID.findall(Path(score_path).read_text())
    return {"ids": len(found)}, not found


def gate_n(sim):
    if sim is None or "n95" not in sim or len(sim.get("false_counts", [])) < 6:
        return {"ok": False, "why": "noise check N incomplete"}, False, None
    mean = float(np.mean(sim["false_counts"]))
    same = sim["settings"]["MARGIN"] == C.MARGIN and sim["settings"]["BAR"] == C.BAR
    ok = same and mean <= 3  # above 3 the rules raise the margin to .08 and the check is run again
    return {"ok": ok, "false_counts": sim["false_counts"], "n95": sim["n95"], "mean": mean,
            "margin": sim["settings"]["MARGIN"], "same_rule": same}, ok, int(sim["n95"])


def by_family(feats):
    out = {}
    for fam in FAMILIES:
        fs = [f for f in feats if f["family"] == fam]
        if not fs:
            continue
        ruled = [f for f in fs if f["in_rules"] and f["cell"] != C.NOT_FINITE]
        both = [f["delta"] for f in ruled if f["cell"] == C.BOTH]
        out[fam] = {"features": len(fs), "in_rules": len(ruled), "cells": C.counts(ruled),
                    "median_delta_both": float(np.median(both)) if both else None,
                    "mean_R": float(np.mean([f["R"] for f in ruled])) if ruled else None,
                    "mean_A": float(np.mean([f["A"] for f in ruled])) if ruled else None,
                    "A_fails": sum(f["A"] < C.BAR for f in ruled), "R_fails": sum(f["R"] < C.BAR for f in ruled)}
    return out


def settings_per_code(settings):
    """The share of fits at each end of each grid, per code (its seeds pooled, weighted by their fits)."""
    out = {}
    for code, labs in (("R_stop", LABS["R"]), ("ae512", LABS["A"]), ("twin", TWIN), ("image", [IMAGE])):
        per = [settings["per"][lab] for lab in labs if lab in settings.get("per", {})]
        fits = sum(p["fits"] for p in per)
        if fits:
            out[code] = {k: sum(p[k] * p["fits"] for p in per) / fits for k in per[0] if k != "fits"}
    return out


def what_training_did(f):
    twin = f.get("twin")
    if twin is None:
        return "twin not read"
    if f["cell"] == C.CONTRASTIVE:
        return ("the autoencoder's training dropped it" if twin >= C.BAR
                else "the untrained network does not read it; contrastive training put it in")
    if f["cell"] == C.AUTOENCODER:
        return ("contrastive training dropped it" if twin >= C.BAR
                else "the untrained network does not read it; the autoencoder's training put it in")
    return ""


def reading(n, n95, which):
    if n > n95:
        return ("yes: R_stop reads features that ae512 fails to read" if which == "C"
                else "yes: ae512 reads features that R_stop fails to read")
    return "none beyond noise"


def fmt(x, d=3):
    return "–" if x is None else f"{x:+.{d}f}" if x < 0 else f"{x:.{d}f}"


def feature_line(f):
    lab = f.get("label", f["name"])
    name = f"{f['name']} ({lab})" if lab != f["name"] else f["name"]
    seeds = lambda xs: "/".join(f"{x:.2f}" for x in xs)  # noqa: E731
    return (f"   - {name} [{f['family']}; {f['held']} held out]: R_stop {fmt(f['R'])} (seeds {seeds(f['R_seeds'])}; "
            f"T1 / FLAIR {fmt(f['R_views'][0])} / {fmt(f['R_views'][1])}), ae512 {fmt(f['A'])} (seeds "
            f"{seeds(f['A_seeds'])}; {fmt(f['A_views'][0])} / {fmt(f['A_views'][1])}); Δ {fmt(f['delta'])} "
            f"[{fmt(f['lo'])}, {fmt(f['hi'])}]; ridge {fmt(f['R_ridge'])} / {fmt(f['A_ridge'])}; all people "
            f"{fmt(f['R_all'])} / {fmt(f['A_all'])}; twin {fmt(f.get('twin'))}; image {fmt(f.get('image'))}. "
            f"{what_training_did(f)}{grid_mark(f)}")


def grid_mark(f):
    marks = [f"{NAMES[c]}: {', '.join(e)}" for c, e in f.get("at_end", {}).items() if e]
    return f" [grid end: {'; '.join(marks)}]" if marks else ""


def by_family_order(fs):
    rank = {fam: i for i, fam in enumerate(FAMILIES)}
    return sorted(fs, key=lambda f: (rank.get(f["family"], len(FAMILIES)), -abs(f["delta"])))


def figure(feats, path, flagged):
    import csv

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = dict(zip(FAMILIES, ("#1f77b4", "#aec7e8", "#d62728", "#ff9896", "#2ca02c", "#9467bd", "#8c564b",
                                  "#e377c2")))
    ruled = [f for f in feats if f["in_rules"] and np.isfinite(f["A"]) and np.isfinite(f["R"])]
    fig, ax = plt.subplots(figsize=(8, 8))
    for fam in FAMILIES:
        fs = [f for f in ruled if f["family"] == fam]
        if fs:
            ax.scatter([f["A"] for f in fs], [f["R"] for f in fs], s=10, alpha=0.6, c=colours[fam], label=fam)
    lo = min(-0.05, min(min(f["A"], f["R"]) for f in ruled))
    hi = max(0.8, max(max(f["A"], f["R"]) for f in ruled))
    ax.plot([lo, hi], [lo, hi], color="grey", lw=0.8)
    ax.axvline(C.BAR, color="grey", ls="--", lw=0.8)
    ax.axhline(C.BAR, color="grey", ls="--", lw=0.8)
    for f in flagged:
        ax.annotate(f.get("label", f["name"]), (f["A"], f["R"]), fontsize=6)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("ae512 (autoencoder): held-out R², seeds' median, views averaged")
    ax.set_ylabel("R_stop (contrastive, scan only, stopped early): held-out R²")
    ax.set_title("Stage 281: every feature, both codes (dashed: the .10 bar)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    with open(Path(path).with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "label", "family", "held", "R_stop", "ae512", "delta", "lo", "hi", "cell", "twin", "image"])
        for f in ruled:
            w.writerow([f["name"], f.get("label", f["name"]), f["family"], f["held"], f["R"], f["A"], f["delta"],
                        f["lo"], f["hi"], f["cell"], f.get("twin"), f.get("image")])


def rules(score_path, sim_path, refs, summary_path=None, json_path=None, figure_path=None):
    sc = json.loads(Path(score_path).read_text())
    sim = json.loads(Path(sim_path).read_text()) if sim_path and Path(sim_path).exists() else None
    gr, ok_r = gate_r(sc)
    gt, ok_t = gate_t(sc, refs)
    gl, ok_l = gate_l(sc, refs)
    gn, ok_n, n95 = gate_n(sim)
    gs, ok_s = gate_s(score_path)
    lines = ["== Stage 281: does R_stop (stage 272) read features that ae512 (stage 175) fails to read?",
             f"   people: {sc['subjects']['train']} trained on, {sc['subjects']['heldout']} held out; FreeSurfer "
             f"{sc['freesurfer']['people']['train']} + {sc['freesurfer']['people']['heldout']}",
             "-- gates"]
    for key in TABLES:
        lines.append(f"   R ({key}): " + "; ".join(f"{NAMES[c]} {v['M']:.6f} (expected {v['expected']:.6f})"
                                                   for c, v in gr[key].items()) + f" -> {'pass' if ok_r else 'FAIL'}")
    lines.append(f"   T: {json.dumps(gt)} -> {'pass' if ok_t else 'FAIL'}")
    lines.append(f"   L: " + "; ".join(f"stage {k} {'equal' if v['ok'] else 'DIFFER ' + json.dumps(v['differ'])}"
                                    for k, v in gl.items()) + f" -> {'pass' if ok_l else 'FAIL'}")
    lines.append(f"   N: {json.dumps(gn)} -> {'pass' if ok_n else 'FAIL'}")
    lines.append(f"   S: {gs['ids']} subject IDs in the score -> {'pass' if ok_s else 'FAIL'}")
    verdict = {"gates": {"R": gr, "T": gt, "L": gl, "N": gn, "S": gs}, "pass": ok_r and ok_t and ok_l and ok_n and ok_s}
    feats = all_features(sc)
    if not verdict["pass"]:
        lines.append("A GATE FAILS: nothing is read.")
        return finish(lines, verdict, summary_path, json_path)
    ruled = [f for f in feats if f["in_rules"]]
    n_c = [f for f in ruled if f["cell"] == C.CONTRASTIVE]
    n_a = [f for f in ruled if f["cell"] == C.AUTOENCODER]
    verdict.update({"features": len(feats), "in_rules": len(ruled), "n95": n95, "N_C": len(n_c), "N_A": len(n_a),
                    "listed": {"C": n_c, "A": n_a},
                    "reading_C": reading(len(n_c), n95, "C"), "reading_A": reading(len(n_a), n95, "A"),
                    "cells": C.counts(ruled), "families": by_family(feats),
                    "contrastive_only": [f["name"] for f in n_c], "autoencoder_only": [f["name"] for f in n_a]})
    lines += ["-- rule F (held out; features with at least 50 held-out people)",
              f"   {len(feats)} features read, {len(ruled)} in the rules; cells {json.dumps(verdict['cells'])}",
              f"   noise check N: false counts {gn['false_counts']}, n95 = {n95}",
              f"   N_C = {len(n_c)} contrastive only -> {verdict['reading_C']}",
              f"   N_A = {len(n_a)} autoencoder only -> {verdict['reading_A']}"]
    finite = [f for f in ruled if f["cell"] != C.NOT_FINITE]
    for code, other, cell in (("A", "R", C.CONTRASTIVE), ("R", "A", C.AUTOENCODER)):
        fails = [f for f in finite if f[code] < C.BAR]
        read = [f for f in fails if f[other] >= C.BAR]
        verdict[f"{NAMES[code]}_fails"] = {"features": len(fails), "other_reads": len(read),
                                           "listed": sum(f["cell"] == cell for f in read)}
        lines.append(f"   described: {NAMES[code]} fails {len(fails)} features (below .10); {NAMES[other]} reads "
                     f"{len(read)} of them at .10 or more, {verdict[f'{NAMES[code]}_fails']['listed']} with rule F's "
                     f"margin, interval and seeds")
    for title, fs in (("contrastive only (R_stop reads, ae512 fails)", n_c),
                      ("autoencoder only (ae512 reads, R_stop fails)", n_a)):
        lines.append(f"-- {title}: {len(fs)}")
        lines += [feature_line(f) for f in by_family_order(fs)]
    lines.append("-- described: per family (features in the rules)")
    for fam, b in verdict["families"].items():
        lines.append(f"   {fam}: {b['in_rules']} of {b['features']}; ae512 fails {b['A_fails']}, R_stop fails "
                     f"{b['R_fails']}; cells {json.dumps(b['cells'])}; mean read R_stop {fmt(b['mean_R'])}, ae512 "
                     f"{fmt(b['mean_A'])}; median Δ where both read {fmt(b['median_delta_both'])}")
    unres = sorted((f for f in ruled if f["cell"] == C.UNRESOLVED), key=lambda f: -abs(f["delta"]))
    lines.append(f"-- described: unresolved (one side at or above .10, the other below, rule F's other conditions "
                 f"not met): {len(unres)}; the largest ten by |Δ|")
    lines += [feature_line(f) for f in unres[:10]]
    nf = [f["name"] for f in ruled if f["cell"] == C.NOT_FINITE]
    if nf:
        lines.append(f"-- described: reads that are not a number (outside the cells): {nf}")
    lines.append("-- described: grid ends (share of fits; wide reader), per code")
    blocks = [(f"FreeSurfer {key}", sc["freesurfer"][key]["settings"]) for key in TABLES]
    blocks.append(("clinical", sc["clinical"]["settings"]))
    for title, settings in blocks:
        for code, s in settings_per_code(settings).items():
            lines.append(f"   {title}, {code}: " + ", ".join(f"{k} {v:.2f}" for k, v in s.items()))
    marked = [f for f in ruled if any(f.get("at_end", {}).values())]
    lines.append(f"   features with more than half of one code's fits at a grid end: {len(marked)} of {len(ruled)}")
    if sc["clinical"].get("skipped"):
        lines.append(f"   labels with fewer than {C.MIN_PEOPLE} people (not read): {json.dumps(sc['clinical']['skipped'])}")
    held_out = [f["name"] for f in feats if not f["in_rules"]]
    lines.append(f"   labels read but with fewer than {C.MIN_HELD} held out (described only): {held_out}")
    if figure_path:
        figure(feats, figure_path, n_c + n_a)
        lines.append(f"   figure: {figure_path} (CSV twin beside it)")
    return finish(lines, verdict, summary_path, json_path)


def finish(lines, verdict, summary_path, json_path):
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    if json_path:
        Path(json_path).write_text(json.dumps(verdict, indent=1))
    return verdict


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    for flag in ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma",
                 "--mmse", "--tables146", "--tables173", "--ashs"):
        s.add_argument(flag, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score")
    r.add_argument("--sim", required=True)
    r.add_argument("--refs", required=True)
    r.add_argument("--summary")
    r.add_argument("--json")
    r.add_argument("--figure")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.sim, a.refs, a.summary, a.json, a.figure)


if __name__ == "__main__":
    main()
