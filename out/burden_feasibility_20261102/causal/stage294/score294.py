"""Stage 294 (rules in causal/stage294/NOTES.md, written 21 Dec before this code or any result): the scorer (cluster)
and the rules (PC).

    python score294.py score OUT_DIR --adni A --anchors ... (stage 281's flags)       # cluster: writes score.json
    python score294.py rules --score S.json --sim sim.json --refs ../stage281/score.json --out DIR   # PC

score: stage 281's codes (stage 272's R_stop at its stops, stage 175's ae512), the parts (core294.build_parts: S, U,
S_AA), and stage 281's features read from R, A, S, U and S_AA with stage 281's reader (core281.read_group, the wide
grid): FreeSurfer whole and own parts, then the clinical labels with the acquisition adjustment. Only aggregates are
written: per feature, code and seed the reads; per group and code each resample's mean; the parts' records.
rules: gates R, T, P, N and S, rule A, the described tables, the figure (labels.png and labels.csv).
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

import core294 as C

ALL = [lab for code in C.CODES for lab in C.labs(code)]
STOPS = {"42": 8000, "1": 16000, "2": 8000}
PEOPLE = {"train": 1121, "heldout": 431}
GATE_R_TOL = 1e-6
GATE_P_TOL = 1e-10
SUBJECT_ID = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")
FS_FAMILY = {"whole": "FreeSurfer whole", "own": "FreeSurfer own parts"}
U_BAR = 0.10


# --- the score (cluster) ---------------------------------------------------------------------------------------------


def group_features(res, names, family, labels=None):
    """Per feature: every code's read (the seeds' median of the view-averaged held-out kernel R2), per seed and view,
    its ridge read and its read on all people; the intervals of S - A and R - S."""
    import core281 as C1

    stats = {c: C1.code_stats(res, C.labs(c)) for c in C.CODES}
    ridge = {c: C1.code_stats(res, C.labs(c), readout="linear")[0] for c in C.CODES}
    every = {c: C1.code_stats(res, C.labs(c), key="r2")[0] for c in C.CODES}
    boot = {c: C1.code_boot(res, C.labs(c)) for c in ("R", "A", "S")}
    sa = np.percentile(boot["S"] - boot["A"], [2.5, 97.5], axis=0)
    rs = np.percentile(boot["R"] - boot["S"], [2.5, 97.5], axis=0)
    out = []
    for j, name in enumerate(names):
        f = {"name": name, "family": family if isinstance(family, str) else family[name], "n": res["n"],
             "held": res["held"], "in_rules": res["held"] >= C1.MIN_HELD,
             "S_minus_A_ci": [float(sa[0, j]), float(sa[1, j])], "R_minus_S_ci": [float(rs[0, j]), float(rs[1, j])]}
        for c in C.CODES:
            point, seeds, views = stats[c]
            f[c] = {"r": float(point[j]), "seeds": [float(x) for x in seeds[:, j]],
                    "views": [float(x) for x in views[:, j]], "ridge": float(ridge[c][j]), "all": float(every[c][j])}
        if labels:
            f["label"] = labels.get(name, name)
        out.append(f)
    return out


def m_record(res):
    """Per code, over this group's features: the mean read, each seed's and each resample's (nan-free features)."""
    import core281 as C1

    out = {}
    for c in C.CODES:
        point, seeds, _ = C1.code_stats(res, C.labs(c))
        boot = C1.code_boot(res, C.labs(c))
        ok = np.isfinite(point)
        out[c] = {"n": int(ok.sum()), "nonfinite": int((~ok).sum()), "mean": float(point[ok].mean()),
                  "seeds": [float(x) for x in seeds[:, ok].mean(1)], "boot": [float(x) for x in boot[:, ok].mean(1)]}
    return out


def freesurfer(reps, ids, a, out):
    """Stage 281's FreeSurfer reads (its `freesurfer`, the wide grid only) of every code and part."""
    import adni_anchors as A
    import core281 as C1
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
    wide = C1.predict_k("wide")
    for k in (0, W.RULE_K):
        key = "whole" if k == 0 else "own"
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        y = np.vstack([y_tr, y_he])
        t0 = time.time()
        score260.RECORD.clear()
        res = C1.read_group(reps, rows, n_train, y, wide, labels=ALL, boot_seed=C1.BOOT_SEED_FS)
        rec = m_record(res)
        out["freesurfer"][key] = {"features": group_features(res, names, FS_FAMILY[key], labels), "M": rec,
                                  "settings": score260.settings_summary(score260.RECORD, score260.GRIDS["wide"])}
        print(f"freesurfer {key}: {len(names)} measures; M " + ", ".join(f"{c} {rec[c]['mean']:.4f}" for c in C.CODES)
              + f"; {time.time() - t0:.0f} s", flush=True)


def clinical(reps, ids, a, out):
    """Stage 281's clinical reads (its `clinical`: the same labels, groups and acquisition adjustment)."""
    import core281 as C1
    import new_labels as NL
    import score260
    import score281 as S1
    import swap_tests as SW

    all_ids = np.concatenate(ids).astype(str)
    n_train = len(ids[0])
    values, family, tracer, counts = S1.clinical_labels(a, all_ids, list(ids[0].astype(str)))
    acq = SW.acquisition_table(a.manifest, a.anchors, all_ids)
    labels = sorted(family)
    wide = C1.predict_k("wide")
    score260.RECORD.clear()
    feats, groups, skipped = [], [], {}
    for rows, needs_tracer, ts in S1.groups_of(values, all_ids, acq, labels):
        if len(rows) < C1.MIN_PEOPLE:
            for t in ts:
                skipped[t] = int(len(rows))
            continue
        t0 = time.time()
        ids_g = all_ids[rows]
        y = np.array([[values[s][t] for t in ts] for s in ids_g], dtype=np.float64)
        cov = np.array([acq[s] for s in ids_g], dtype=np.float64)
        if needs_tracer:
            cov = np.column_stack([cov, [NL.tracer_onehot(tracer, s) for s in ids_g]])
        res = C1.read_group(reps, rows, n_train, y, wide, cov=cov, labels=ALL, boot_seed=C1.BOOT_SEED)
        feats += group_features(res, ts, family)
        groups.append({"labels": ts, "n": res["n"], "held": res["held"], "in_rules": res["held"] >= C1.MIN_HELD,
                       "tracer": bool(needs_tracer), "M": m_record(res), "seconds": round(time.time() - t0, 1)})
        print(f"clinical: {len(ts)} labels on {res['n']} people ({res['held']} held out), "
              f"{time.time() - t0:.0f} s", flush=True)
    out["clinical"] = {"features": feats, "groups": groups, "skipped": skipped, "counts": counts,
                       "settings": score260.settings_summary(score260.RECORD, score260.GRIDS["wide"])}


def score(out_dir, a):
    import adni_anchors as A
    import score281 as S1

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    codes, _ = S1.code_paths(a.adni)
    missing = sorted(str(p) for p in codes.values() if not Path(p).exists())
    if missing:
        raise SystemExit(f"missing: {missing}")
    reps, ids = A.representations({k: str(p) for k, p in codes.items()}, {}, [], None)
    n_train = len(ids[0])
    t0 = time.time()
    parts, record = C.build_parts(reps, n_train, log=lambda m: print(m, flush=True))
    reps.update(parts)
    out = {"subjects": {"train": int(len(ids[0])), "heldout": int(len(ids[1]))},
           "steps": {lab: int(v) for lab, v in S1.export_steps(codes).items()},
           "units": {k: int(r[1]) for k, r in reps.items()}, "codes": sorted(reps), "parts": record}
    s272 = Path(a.adni) / "stage272" / "score.json"
    out["stage272_stops"] = json.loads(s272.read_text())["stops"] if s272.exists() else None
    print(f"codes {sorted(reps)}; {out['subjects']}; steps {out['steps']}; parts {time.time() - t0:.0f} s; gate P "
          f"{record['gate_p']:.1e}", flush=True)
    path = out_dir / "score.json"
    freesurfer(reps, ids, a, out)
    path.write_text(json.dumps(out, indent=1))
    clinical(reps, ids, a, out)
    out["seconds"] = round(time.time() - t0, 1)
    path.write_text(json.dumps(out, indent=1))
    print(f"SCORE {path}", flush=True)


# --- the rules (PC) --------------------------------------------------------------------------------------------------


def pooled(groups, codes=("R", "A", "S", "U", "SAA")):
    """M over several groups' features: {code: (point, seeds (3,), resamples (B,))}, each weighted by its count."""
    out = {}
    for c in codes:
        n = np.array([g[c]["n"] for g in groups], dtype=float)
        w = n / n.sum()
        point = float(sum(wi * g[c]["mean"] for wi, g in zip(w, groups)))
        seeds = sum(wi * np.asarray(g[c]["seeds"]) for wi, g in zip(w, groups))
        boot = sum(wi * np.asarray(g[c]["boot"]) for wi, g in zip(w, groups))
        out[c] = (point, seeds, boot)
    return out


def feature_list(sc):
    fs = [f for key in ("whole", "own") for f in sc["freesurfer"][key]["features"]]
    return fs, sc["clinical"]["features"]


def gate_r(sc, refs):
    """Every feature's R_stop and ae512 read against stage 281's, matched by table and name."""
    ref = {}
    for key in ("whole", "own"):
        for f in refs["freesurfer"][key]["features"]:
            ref[(key, f["name"])] = f
    for f in refs["clinical"]["features"]:
        ref[("clinical", f["name"])] = f
    mine = {}
    for key in ("whole", "own"):
        for f in sc["freesurfer"][key]["features"]:
            mine[(key, f["name"])] = f
    for f in sc["clinical"]["features"]:
        mine[("clinical", f["name"])] = f
    same_set = sorted(ref) == sorted(mine)
    worst = max((abs(mine[k][c]["r"] - ref[k][c]) for k in mine if k in ref for c in ("R", "A")
                 if np.isfinite(ref[k][c]) and np.isfinite(mine[k][c]["r"])), default=np.inf)
    finite_same = all(np.isfinite(ref[k][c]) == np.isfinite(mine[k][c]["r"]) for k in mine if k in ref
                      for c in ("R", "A"))
    m = pooled([sc["freesurfer"][k]["M"] for k in ("whole", "own")], ("R", "A"))
    return {"passes": bool(same_set and finite_same and worst <= GATE_R_TOL), "features": len(mine),
            "same_set": same_set, "worst": float(worst), "M_R": m["R"][0], "M_A": m["A"][0]}


def gate_t(sc):
    steps = {k.split("_s")[1]: v for k, v in sc["steps"].items()}
    stops = {str(k): int(v) for k, v in (sc.get("stage272_stops") or {}).items()}
    ok = steps == STOPS and (not stops or stops == STOPS) and sc["subjects"] == PEOPLE
    return {"passes": bool(ok), "steps": steps, "stage272_stops": stops, "subjects": sc["subjects"]}


def gate_p(sc):
    p = sc["parts"]
    return {"passes": bool(p["folds_ok"] and p["gate_p"] <= GATE_P_TOL), "folds_ok": p["folds_ok"],
            "worst": p["gate_p"]}


def gate_n(sim):
    ok = sim is not None and sim.get("draws") == {"L": C.PASS_OF, "C": C.PASS_OF} and "readable" in sim
    return {"passes": bool(ok), "readable": bool(sim.get("readable")) if sim else False}


def gate_s(score_path):
    text = Path(score_path).read_text()
    return {"passes": SUBJECT_ID.search(text) is None}


def fmt(x, d=3, signed=False):
    if x is None or not np.isfinite(x):
        return "–"
    s = f"{x:+.{d}f}" if signed else f"{x:.{d}f}"
    return s.replace("0.", ".", 1)


def ci(lo_hi, d=3, signed=True):
    return f"[{fmt(lo_hi[0], d, signed)}, {fmt(lo_hi[1], d, signed)}]"


def by_family(feats, families):
    rows = []
    for fam in families:
        fs = [f for f in feats if f["family"] == fam and f.get("in_rules", True)]
        fs = [f for f in fs if all(np.isfinite(f[c]["r"]) for c in ("R", "A", "S", "U", "SAA"))]
        if not fs:
            continue
        mean = {c: float(np.mean([f[c]["r"] for f in fs])) for c in C.CODES}
        lead = mean["R"] - mean["A"]
        rows.append({"family": fam, "features": len(fs), **{f"M_{c}": mean[c] for c in C.CODES}, "L": lead,
                     "d": mean["S"] - (mean["R"] + mean["A"]) / 2,
                     "phi": (mean["S"] - mean["A"]) / lead if abs(lead) > 1e-9 else None})
    return rows


def described(sc, sim):
    import score281 as S1

    fs, cl = feature_list(sc)
    m_fs = pooled([sc["freesurfer"][k]["M"] for k in ("whole", "own")])
    tables = {k: pooled([sc["freesurfer"][k]["M"]]) for k in ("whole", "own")}
    in_groups = [g["M"] for g in sc["clinical"]["groups"] if g["in_rules"]]
    m_cl = pooled(in_groups)
    out = {"tables": {k: C.rule_a(t) for k, t in tables.items()}, "clinical": C.rule_a(m_cl)}

    def diff(m, a, b):
        return {"point": m[a][0] - m[b][0], "ci": C.interval(m[a][2] - m[b][2])}

    out["M"] = {c: {"point": m_fs[c][0], "ci": C.interval(m_fs[c][2]), "seeds": [float(x) for x in m_fs[c][1]]}
                for c in C.CODES}
    out["S_minus_R"] = diff(m_fs, "S", "R")
    out["SAA_minus_A"] = diff(m_fs, "SAA", "A")
    out["S_minus_SAA"] = diff(m_fs, "S", "SAA")
    out["U"] = {"fs": {"point": m_fs["U"][0], "ci": C.interval(m_fs["U"][2])},
                "clinical": {"point": m_cl["U"][0], "ci": C.interval(m_cl["U"][2])},
                "at_bar": [{"name": f["name"], "label": f.get("label", f["name"]), "family": f["family"],
                            "U": f["U"]["r"], "R": f["R"]["r"], "A": f["A"]["r"]}
                           for f in fs + cl if f.get("in_rules", True) and np.isfinite(f["U"]["r"])
                           and f["U"]["r"] >= U_BAR]}
    out["families"] = by_family(fs + cl, list(FS_FAMILY.values()) + [f for f in S1.FAMILIES if f not in FS_FAMILY.values()])
    out["parts"] = {part: {k: {x: v[x] for x in ("r2_held", "r2_all", "u_share_held", "penalty_low", "penalty_high")}
                           for k, v in sc["parts"][part].items()} for part in ("S", "SAA")}
    def top(key, n=5):
        rows = [f for f in fs + cl if f.get("in_rules", True) and all(np.isfinite(f[c]["r"]) for c in ("R", "A", "S"))]
        val = {"S-A": lambda f: f["S"]["r"] - f["A"]["r"], "R-S": lambda f: f["R"]["r"] - f["S"]["r"]}[key]
        rows.sort(key=val, reverse=True)
        return [{"name": f["name"], "label": f.get("label", f["name"]), "family": f["family"], "value": val(f),
                 "R": f["R"]["r"], "A": f["A"]["r"], "S": f["S"]["r"], "U": f["U"]["r"]} for f in rows[:n]]
    out["largest"] = {"S-A": top("S-A"), "R-S": top("R-S")}
    out["features_s_keeps"] = {
        "share_S_above_A": float(np.mean([f["S"]["r"] > f["A"]["r"] for f in fs])),
        "share_R_above_A": float(np.mean([f["R"]["r"] > f["A"]["r"] for f in fs])),
        "share_S_above_mid": float(np.mean([f["S"]["r"] > (f["R"]["r"] + f["A"]["r"]) / 2 for f in fs
                                            if f["R"]["r"] > f["A"]["r"]]))}
    out["settings"] = {k: sc["freesurfer"][k]["settings"] for k in ("whole", "own")}
    return out, m_fs


def figure(sc, m_fs, desc, path_png, path_csv):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    blue, orange, aqua = "#257de0", "#f47230", "#00b894"  # the reference palette's first three slots (all-pairs safe)
    ink, muted, faint = "#1f1f1f", "#6b6b6b", "#d9d9d9"
    colour = {"A": blue, "S": aqua, "R": orange, "SAA": muted, "U": muted}
    order = ["U", "A", "SAA", "S", "R"]

    def num(x, d=3):
        return fmt(x, d).replace("-", "\u2212")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})
    mid = (m_fs["R"][0] + m_fs["A"][0]) / 2
    a1.axvline(mid, color=muted, lw=1, ls="--", zorder=1)
    a1.annotate("halfway between\nae512 and R_stop", xy=(mid, len(order) - 0.35), xytext=(-6, 0),
                textcoords="offset points", color=muted, fontsize=8.5, ha="right", va="center")
    rows = []
    for i, c in enumerate(order):
        lo, hi = C.interval(m_fs[c][2])
        a1.plot([lo, hi], [i, i], color=colour[c], lw=2.5, solid_capstyle="round", zorder=2)
        a1.plot([m_fs[c][0]], [i], marker="o", ms=9, color=colour[c], mec="white", mew=1.5, zorder=3)
        a1.annotate(num(m_fs[c][0]), xy=(m_fs[c][0], i), xytext=(0, 9), textcoords="offset points", color=ink,
                    fontsize=9, ha="center", va="bottom")
        rows.append({"panel": "M over the 506 FreeSurfer features", "row": C.NAMES[c], "code": C.NAMES[c],
                     "value": m_fs[c][0], "lo": lo, "hi": hi, "share_kept": ""})
    a1.set_yticks(range(len(order)), [C.NAMES[c] for c in order])
    a1.set_xlabel("mean held-out R\u00b2 over the 506 FreeSurfer features (95% interval)")
    a1.set_title("Which part of R_stop's code keeps its lead?", loc="left", fontsize=10.5)
    a1.set_ylim(-0.6, len(order) - 0.05)
    a1.text(0, -0.2, "Each interval sits about .004 below its dot: R\u00b2 on resampled held-out people runs low by the "
            "same\namount for every code, so the differences between codes are not affected.",
            transform=a1.transAxes, color=muted, fontsize=8, va="top", ha="left")
    fams = [r for r in desc["families"] if r["features"] >= 10]
    for j, r in enumerate(fams):
        y = len(fams) - 1 - j
        a2.plot([r["M_A"], r["M_R"]], [y, y], color=faint, lw=3, zorder=1, solid_capstyle="round")
        a2.plot([r["M_A"]], [y], marker="o", ms=11, mfc="white", mec=blue, mew=2, zorder=2)
        a2.plot([r["M_R"]], [y], marker="o", ms=8.5, color=orange, mec="white", mew=1.2, zorder=3)
        a2.plot([r["M_S"]], [y], marker="D", ms=6.5, color=aqua, mec="white", mew=1, zorder=4)
        a2.annotate(f"keeps {num(r['phi'], 2) if r['phi'] is not None else '\u2013'}",
                    xy=(max(r["M_R"], r["M_S"], r["M_A"]), y), xytext=(9, 0), textcoords="offset points", color=ink,
                    fontsize=8.5, va="center")
        name = f"{r['family']} ({r['features']})"
        for c in ("A", "S", "R"):
            rows.append({"panel": "per family (mean read)", "row": name, "code": C.NAMES[c], "value": r[f"M_{c}"],
                         "lo": "", "hi": "", "share_kept": r["phi"] if c == "S" else ""})
    a2.set_yticks(range(len(fams)), [f"{r['family']} ({r['features']})" for r in fams][::-1])
    a2.set_xlabel("mean held-out R\u00b2 per family (families with 10 or more features)")
    a2.set_title("By family: the share of R_stop's lead the shared part keeps", loc="left", fontsize=10.5)
    handles = [Line2D([], [], ls="", marker="o", ms=10, mfc="white", mec=blue, mew=2, label="ae512"),
               Line2D([], [], ls="", marker="D", ms=6.5, color=aqua, mec="white", label="shared part (S)"),
               Line2D([], [], ls="", marker="o", ms=8.5, color=orange, mec="white", label="R_stop")]
    a2.legend(handles=handles, frameon=False, loc="lower right", fontsize=8.5)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path_png, dpi=150)
    plt.close(fig)
    import csv

    with open(path_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["panel", "row", "code", "value", "lo", "hi", "share_kept"])
        w.writeheader()
        w.writerows(rows)


def rules(score_path, sim_path, refs_path, out_dir):
    out_dir = Path(out_dir)
    sc = json.loads(Path(score_path).read_text())
    sim = json.loads(Path(sim_path).read_text()) if sim_path and Path(sim_path).exists() else None
    refs = json.loads(Path(refs_path).read_text())
    gates = {"R": gate_r(sc, refs), "T": gate_t(sc), "P": gate_p(sc), "N": gate_n(sim), "S": gate_s(score_path)}
    every = all(g["passes"] for g in gates.values())
    desc, m_fs = described(sc, sim)
    rule = C.rule_a({c: m_fs[c] for c in ("R", "A", "S")})
    readable = every and gates["N"]["readable"]
    verdict = rule["reading"] if readable else ("gates fail: nothing is read" if not every else
                                                 "null check N failed: d is only described")
    lines = ["Stage 294: does R_stop's lead on labels come from content ae512 lacks, or from its layout? "
             "(rules: causal/stage294/NOTES.md)", "",
             "Gates: " + ", ".join(f"{k} {'passes' if g['passes'] else 'FAILS'}" for k, g in gates.items()),
             f"  R: {gates['R']['features']} features, worst |difference| from stage 281 {gates['R']['worst']:.1e}; "
             f"M_R {gates['R']['M_R']:.4f}, M_A {gates['R']['M_A']:.4f} (stage 281: .1563, .1361)",
             f"  T: steps {gates['T']['steps']}; P: folds {gates['P']['folds_ok']}, S + U - z {gates['P']['worst']:.1e}"]
    if sim:
        lines.append(f"Null check N: c_A {sim['L'].get('c_a')}, q {sim['C'].get('q')}; layout worlds "
                     f"{sim['L']['right']} of {sim['L']['of']} layout, {sim['L']['wrong']} content (passes "
                     f"{sim['L']['passes']}); content worlds {sim['C']['right']} of {sim['C']['of']} content, "
                     f"{sim['C']['wrong']} layout (passes {sim['C']['passes']})")
    lines += ["", "Rule A (the 506 FreeSurfer features)",
              f"  M: R_stop {fmt(rule['M']['R'], 4)}, ae512 {fmt(rule['M']['A'], 4)}, shared part {fmt(rule['M']['S'], 4)}",
              f"  L (R_stop's lead) {fmt(rule['L'], 4, True)} {ci(rule['L_ci'], 4)}",
              f"  d (S against the midpoint) {fmt(rule['d'], 4, True)} {ci(rule['d_ci'], 4)}; seeds "
              + ", ".join(fmt(x, 4, True) for x in rule["d_seeds"]),
              f"  phi (the share of the lead S keeps) {fmt(rule['phi'], 2)} "
              + (ci(rule["phi_ci"], 2, False) if rule["phi_ci"] else ""),
              f"  Reading: **{verdict}**", "", "Described"]
    for c in C.CODES:
        m = desc["M"][c]
        lines.append(f"  M {C.NAMES[c]}: {fmt(m['point'], 4)} {ci(m['ci'], 4, False)}; seeds "
                     + ", ".join(fmt(x, 4) for x in m["seeds"]))
    for key, name in (("S_minus_R", "S - R (what dropping U costs)"), ("SAA_minus_A", "S_AA - A (projection alone)"),
                      ("S_minus_SAA", "S - S_AA")):
        lines.append(f"  {name}: {fmt(desc[key]['point'], 4, True)} {ci(desc[key]['ci'], 4)}")
    for key, r in desc["tables"].items():
        lines.append(f"  FreeSurfer {key}: L {fmt(r['L'], 4, True)}, d {fmt(r['d'], 4, True)} {ci(r['d_ci'], 4)}, "
                     f"phi {fmt(r['phi'], 2)}")
    r = desc["clinical"]
    lines.append(f"  clinical labels (in the rules): L {fmt(r['L'], 4, True)} {ci(r['L_ci'], 4)}, d {fmt(r['d'], 4, True)} "
                 f"{ci(r['d_ci'], 4)}, phi {fmt(r['phi'], 2)}; seeds " + ", ".join(fmt(x, 4, True) for x in r["d_seeds"]))
    lines.append(f"  U alone: FreeSurfer {fmt(desc['U']['fs']['point'], 4)} {ci(desc['U']['fs']['ci'], 4)}, clinical "
                 f"{fmt(desc['U']['clinical']['point'], 4)} {ci(desc['U']['clinical']['ci'], 4)}; features where U reads "
                 f"at least {fmt(U_BAR, 2)}: {len(desc['U']['at_bar'])}")
    for f in desc["U"]["at_bar"][:15]:
        lines.append(f"    {f['label']} ({f['family']}): U {fmt(f['U'])}, R_stop {fmt(f['R'])}, ae512 {fmt(f['A'])}")
    lines.append("  By family (mean read: ae512, S, R_stop, U; S's share of the lead):")
    for row in desc["families"]:
        lines.append(f"    {row['family']} ({row['features']}): {fmt(row['M_A'])}, {fmt(row['M_S'])}, {fmt(row['M_R'])}, "
                     f"{fmt(row['M_U'])}; phi {fmt(row['phi'], 2)}")
    lines.append("  S's held-out R² of z (per seed and view): " + ", ".join(
        f"{k} {fmt(v['r2_held'])}" for k, v in desc["parts"]["S"].items()))
    lines.append("  S_AA's: " + ", ".join(f"{k} {fmt(v['r2_held'])}" for k, v in desc["parts"]["SAA"].items()))
    for key, name in (("S-A", "S above ae512"), ("R-S", "R_stop above S")):
        lines.append(f"  Largest {name}: " + "; ".join(f"{f['label']} {fmt(f['value'], 3, True)}"
                                                       for f in desc["largest"][key]))
    lines.append("  Shares over FreeSurfer features: S > ae512 {}, R_stop > ae512 {}; where R_stop leads, S above the "
                 "midpoint {}".format(*[fmt(desc["features_s_keeps"][k], 2) for k in (
                     "share_S_above_A", "share_R_above_A", "share_S_above_mid")]))
    figure(sc, m_fs, desc, out_dir / "labels.png", out_dir / "labels.csv")
    text = "\n".join(lines) + "\n"
    (out_dir / "rules.txt").write_text(text)
    (out_dir / "rules.json").write_text(json.dumps({"gates": {k: g["passes"] for k, g in gates.items()},
                                                    "rule_a": rule, "readable": readable, "verdict": verdict},
                                                   indent=1))
    print(text)
    return {"gates": gates, "rule": rule, "verdict": verdict, "described": desc}


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out")
    for flag in ("--adni", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma",
                 "--mmse", "--tables146", "--tables173", "--ashs"):
        s.add_argument(flag, required=True)
    r = sub.add_parser("rules")
    r.add_argument("--score", required=True)
    r.add_argument("--sim", required=True)
    r.add_argument("--refs", required=True)
    r.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a)
    else:
        rules(a.score, a.sim, a.refs, a.out)


if __name__ == "__main__":
    main()
