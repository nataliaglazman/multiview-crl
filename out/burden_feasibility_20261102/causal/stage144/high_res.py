"""Stage 144 parts A and C (rules in HANDOFF section 6, written 7 Dec about 10:24, before this code ran and before any
result): stages 139-143's comparisons at 3 mm and at 2 mm, paired, and the bank's FLAIR protocols.

    python high_res.py flair OUT.json --manifest CSV --anchors CSV --exports DIR                  # cluster: counts
    python high_res.py score OUT.json MAPS.npz --exports DIR --ae64 NPZ --ae96 NPZ --bank3 DIR --bank2 DIR
        --anchors CSV --freesurfer CSV --manifest CSV --demographics CSV --apoe CSV --plasma CSV --mmse CSV
        --stage141 JSON --flair FLAIR.json                                                        # cluster, CPU
    python high_res.py c3 OUT.json --exports DIR --ae64 NPZ --ae96 NPZ --bank3 DIR --bank2 DIR
        --anchors CSV --freesurfer CSV --manifest CSV                                             # cluster, CPU: C3 only
    python high_res.py rules SCORE.json --training JSON --flair JSON --stage140 JSON --stage142 JSON
        --stage143 JSON [--maps MAPS.npz] [--summary TXT] [--figures DIR]                         # PC

Pinned copies beside this file: stage 139's adni_anchors, shared_measures, adni_confounding and own_parts; stage
141's code_to_code; stage 142's added_value with stage 117's biomarker_graph; stage 143's name_content; stage 125's
adni_audit and nuisance. Everything written is an aggregate over subjects. Run from the repo root with
PYTHONPATH=<stage144>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

import adni_anchors as A
import added_value as V
import code_to_code as T
import name_content as N

VIEWS = ("T1", "FLAIR")
SEEDS = (42, 1, 2)
RES = ("3mm", "2mm")
EXPORT = {"3mm": "adni_codebatch_predict1_c20_20k", "2mm": "adni_n4_96_codebatch_predict1_c20_20k_j3"}
AE = {"3mm": "ae64", "2mm": "ae96"}
IMAGE = {"3mm": "image", "2mm": "image_2mm"}
STAGE140_LABEL = {"3mm": "adni_codebatch_predict1_c20_20k", "2mm": "2mm"}
RULE_TARGETS, DESCRIBED_TARGETS = V.RULE_TARGETS, V.DESCRIBED_TARGETS
RULE_K, READABLE = 5, 0.10
GROW, LEVEL, LEVEL_INTERVAL = 0.03, 0.01, 0.03  # G2 and O2
ADDS, NOTHING, NOTHING_INTERVAL = 0.02, 0.01, 0.02  # J2
REPLICA = 0.005
BOOT_SEED = 144


def codes_of(res):
    return [f"{res}_s{s}" for s in SEEDS]


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


# --- part A: the FLAIR protocols ---------------------------------------------------------------------------------


def dimension(family):
    return "3D" if "3d" in family.lower() else "2D"


def flair_counts(manifest, anchors, splits):
    """Counts of the kept subjects' FLAIR (and T1) protocol families, by 2D/3D, split and phase: no IDs."""
    import adni_audit as AU

    info, _ = AU.subjects(manifest, anchors)
    split_of = {s: name for name, ids in splits.items() for s in ids}
    out = {"subjects": len(info), "flair": Counter(), "t1": Counter(), "dimension": Counter(),
           "dimension_by_split": {}, "dimension_by_phase": {}}
    for s, row in info.items():
        d = dimension(row["flair_protocol"])
        out["flair"][row["flair_protocol"]] += 1
        out["t1"][row["t1_protocol"]] += 1
        out["dimension"][d] += 1
        out["dimension_by_split"].setdefault(split_of.get(s, "not in the bank"), Counter())[d] += 1
        out["dimension_by_phase"].setdefault(str(row["phase"]), Counter())[d] += 1
    return json.loads(json.dumps(out))


def flair_groups(manifest, anchors):
    import adni_audit as AU

    info, _ = AU.subjects(manifest, anchors)
    return {s: dimension(row["flair_protocol"]) for s, row in info.items()}


# --- representations ---------------------------------------------------------------------------------------------


def representations(exports, ae64, ae96, bank3, bank2):
    codes = {f"{res}_s{s}": f"{exports}/{EXPORT[res]}_s{s}.npz" for res in RES for s in SEEDS}
    codes.update({"ae64": ae64, "ae96": ae96})
    reps, ids = A.representations(codes, {}, [], bank3)
    s = A.image_scores(bank2)
    held = np.concatenate([s["ids_val"], s["ids_test"]])
    if not (np.array_equal(s["ids_train"], ids[0]) and np.array_equal(held, ids[1])):
        raise SystemExit("the 2 mm bank's subjects differ from the codes'")
    reps["image_2mm"] = ("image", s["train"].shape[2], None, s["train"], np.concatenate([s["val"], s["test"]], axis=1))
    return reps, ids


# --- C1: code to code --------------------------------------------------------------------------------------------


def predictions(reps, target, predictor):
    """Per view: the held-out target standardized on the training subjects, and its predictions from the predictor."""
    _, _, _, y_tr, y_he = reps[target]
    _, _, _, x_tr, x_he = reps[predictor]
    out = {}
    for v, view in enumerate(VIEWS):
        yt, yh = T.standardize(np.asarray(y_tr[v], dtype=np.float64), np.asarray(y_he[v], dtype=np.float64))
        out[view] = (yh, A.predict(np.asarray(x_tr[v], dtype=np.float64), np.asarray(x_he[v], dtype=np.float64), yt))
    return out


def c1(reps, counts, groups_held=None):
    """G per resolution (the median over seeds of the ceiling minus P(seed | autoencoder)), its resamples, the paired
    difference, and the gap within each FLAIR group (described)."""
    reps = T.with_reduced(dict(reps), [c for res in RES for c in codes_of(res)])
    point, samples, per_seed, pairs, sub = {}, {}, {}, {}, {}
    for res in RES:
        gaps, gap_b = [], []
        for t in codes_of(res):
            partners = [f"{p}@pc{T.WIDTH}" for p in codes_of(res) if p != t]
            preds = {x: predictions(reps, t, x) for x in partners + [AE[res]]}
            p = {x: {view: {ro: T.pooled(yh, pr[ro]) for ro in T.READOUTS} for view, (yh, pr) in pv.items()}
                 for x, pv in preds.items()}
            b = {x: np.mean([T.boot_pooled(yh, pr["kernel"], counts) for yh, pr in pv.values()], axis=0)
                 for x, pv in preds.items()}
            kernel = {x: float(np.mean([p[x][view]["kernel"] for view in VIEWS])) for x in p}
            c = float(np.median([kernel[x] for x in partners]))
            gaps.append(c - kernel[AE[res]])
            gap_b.append(np.median([b[x] for x in partners], axis=0) - b[AE[res]])
            per_seed[t] = {"ceiling": c, "P": kernel[AE[res]], "gap": c - kernel[AE[res]]}
            pairs.update({f"{t} <- {x}": p[x] for x in p})
            if groups_held is not None:
                for g in sorted(set(groups_held) - {None}):
                    rows = np.array([i for i, x in enumerate(groups_held) if x == g])
                    if len(rows) < 30:
                        continue
                    k = {x: float(np.mean([T.pooled(yh[rows], pr["kernel"][rows]) for yh, pr in pv.values()]))
                         for x, pv in preds.items()}
                    sub.setdefault(res, {}).setdefault(g, []).append(np.median([k[x] for x in partners]) - k[AE[res]])
        point[res], samples[res] = float(np.median(gaps)), np.median(gap_b, axis=0)
    return {"G": {res: summary(point[res], samples[res]) for res in RES},
            "dG": summary(point["2mm"] - point["3mm"], samples["2mm"] - samples["3mm"]),
            "seeds": per_seed, "P": pairs,
            "flair_groups": {res: {g: {"G": float(np.median(v))} for g, v in by.items()} for res, by in sub.items()}}


# --- C2: clinical ------------------------------------------------------------------------------------------------


def c2(reps, ids, values, all_counts):
    """dR2(seed 42 | autoencoder) and the reverse per target, view and resolution, with Ā and its paired difference."""
    ids_tr, ids_he = (np.asarray(i).astype(str) for i in ids)
    out, samples = {"targets": {}, "subjects": {}}, {}
    for target in RULE_TARGETS + DESCRIBED_TARGETS:
        rows_tr = np.array([i for i, s in enumerate(ids_tr) if target in values.get(s, {})], dtype=int)
        rows_he = np.array([i for i, s in enumerate(ids_he) if target in values.get(s, {})], dtype=int)
        out["subjects"][target] = {"train": len(rows_tr), "heldout": len(rows_he)}
        if len(rows_tr) < 50 or len(rows_he) < 20:
            continue
        t_tr = np.array([[values[ids_tr[i]][target]] for i in rows_tr])
        t_he = np.array([[values[ids_he[i]][target]] for i in rows_he])
        t_tr, t_he = V.standardize(t_tr, t_he)
        counts = all_counts[:, rows_he]
        block = {}
        for res in RES:
            for base, added in ((AE[res], f"{res}_s42"), (f"{res}_s42", AE[res])):
                cell = {}
                for v, view in enumerate(VIEWS):
                    b_tr, b_he = (np.asarray(a[v], dtype=np.float64) for a in reps[base][3:5])
                    x_tr, x_he = (np.asarray(a[v], dtype=np.float64) for a in reps[added][3:5])
                    r = V.base_and_added(b_tr[rows_tr], b_he[rows_he], x_tr[rows_tr], x_he[rows_he], t_tr)
                    cell[view] = {ro: {"base": float(V.r2_cols(t_he, r[ro][0])[0]),
                                       "delta": float(V.r2_cols(t_he, r[ro][1])[0] - V.r2_cols(t_he, r[ro][0])[0])}
                                  for ro in V.READOUTS}
                    samples[(target, base, added, view)] = V.weighted_delta(t_he[:, 0], r["kernel"][0][:, 0],
                                                                            r["kernel"][1][:, 0], counts)
                point = float(np.mean([cell[view]["kernel"]["delta"] for view in VIEWS]))
                cell["delta"] = summary(point, np.mean([samples[(target, base, added, view)] for view in VIEWS], axis=0))
                block[f"{added} | {base}"] = cell
        out["targets"][target] = block
    have = [t for t in RULE_TARGETS if t in out["targets"]]
    mean_b = {}
    for res in RES:
        key = (AE[res], f"{res}_s42")
        point = float(np.mean([out["targets"][t][f"{key[1]} | {key[0]}"]["delta"]["point"] for t in have]))
        mean_b[res] = np.mean([np.mean([samples[(t, *key, view)] for view in VIEWS], axis=0) for t in have], axis=0)
        out.setdefault("A", {})[res] = summary(point, mean_b[res])
    out["dA"] = summary(out["A"]["2mm"]["point"] - out["A"]["3mm"]["point"], mean_b["2mm"] - mean_b["3mm"])
    out["rule_targets"] = have
    return out


# --- C3: own parts -----------------------------------------------------------------------------------------------


def d_statistics(r2, boot, n_measures):
    """D per resolution over the own parts either image reads (the autoencoder's R2 minus the seeds' median, views
    averaged), with its resamples, and the paired 2 mm - 3 mm difference."""
    readable = np.zeros(n_measures, dtype=bool)
    for img in IMAGE.values():
        readable |= np.maximum(r2[img]["T1"]["kernel"], r2[img]["FLAIR"]["kernel"]) >= READABLE
    point, samples = {}, {}
    for res in RES:
        ae = np.mean([r2[AE[res]][v]["kernel"] for v in VIEWS], axis=0)
        seeds = np.median([np.mean([r2[c][v]["kernel"] for v in VIEWS], axis=0) for c in codes_of(res)], axis=0)
        point[res] = float((ae - seeds)[readable].mean())
        ae_b = np.mean([boot[(AE[res], v)] for v in VIEWS], axis=0)
        seeds_b = np.median([np.mean([boot[(c, v)] for v in VIEWS], axis=0) for c in codes_of(res)], axis=0)
        samples[res] = (ae_b - seeds_b)[:, readable].mean(1)
    return {"D": {res: summary(point[res], samples[res]) for res in RES},
            "dD": summary(point["2mm"] - point["3mm"], samples["2mm"] - samples["3mm"]), "readable": int(readable.sum())}


def c3(reps, ids, anchors, freesurfer, manifest, boot_n=None):
    """At k = 5, over the own parts either image reads: D per resolution (the autoencoder's R2 minus the seeds'
    median, views averaged), its paired difference, and every representation's R2 (for stage 140's replica). Also
    score the unprojected whole measures (k = 0), so the regional comparison is available at both target definitions."""
    import own_parts as O
    import shared_measures as SM

    values, near, _ = A.load_anchors(anchors, manifest=manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(anchors, freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, meta, _ = O.table(raw, cols, ids[0], ids[1], main)
    y_tr, y_he, share, _ = O.own(x_tr, x_he, RULE_K)
    wanted = {k: reps[k] for k in [c for res in RES for c in codes_of(res)] + list(AE.values()) + list(IMAGE.values())}
    r2, boot = O.read(wanted, rows_tr, rows_he, y_tr, y_he, seed=100 + RULE_K, boot_n=boot_n)  # stage 139's resamples
    whole_tr, whole_he, _, _ = O.own(x_tr, x_he, 0)
    whole_r2, whole_boot = O.read(wanted, rows_tr, rows_he, whole_tr, whole_he, seed=100, boot_n=boot_n)
    whole = {**d_statistics(whole_r2, whole_boot, len(names)),
             "measures": len(names),
             "subjects": {"train": len(rows_tr), "heldout": len(rows_he)},
             "r2": {lab: {v: {ro: dict(zip(names, whole_r2[lab][v][ro].tolist())) for ro in A.READOUTS}
                          for v in VIEWS} for lab in whole_r2}}
    out = d_statistics(r2, boot, len(names))
    return {**out,
            "whole": whole,
            "measures": len(names), "share": share,
            "subjects": {"train": len(rows_tr), "heldout": len(rows_he)},
            "r2": {lab: {v: {ro: dict(zip(names, r2[lab][v][ro].tolist())) for ro in A.READOUTS} for v in VIEWS}
                   for lab in r2}}


# --- C4: naming at 2 mm ------------------------------------------------------------------------------------------


def c4(reps, ids, bank2, anchors, freesurfer, manifest, tables):
    """Stage 143's construction at 2 mm with the 2 mm autoencoder as E; its families, rules' numbers and maps."""
    import nuisance as NU

    all_ids = np.concatenate(ids).astype(str)
    y = N.stacked(reps["2mm_s42"])
    e = N.stacked(reps["ae96"])
    partners = np.concatenate([N.stacked(reps[p]) for p in ("2mm_s1", "2mm_s2")], axis=2)
    folds = T.fold_list(len(all_ids))
    volumes = N.bank_volumes(bank2, all_ids)
    geometry = {s: sum((N.geometry_of(volumes[k][i]) for k in N.BANK_VIEWS), []) for i, s in enumerate(all_ids)}
    geometry = {s: g for s, g in geometry.items() if np.isfinite(g).all()}
    stats = {s: v.reshape(-1) for s, v in NU.bank_stats(bank2, set(all_ids)).items() if np.isfinite(v).all()}
    fams, plasma, counts = N.label_families({"all": all_ids, "n_train": len(ids[0])}, anchors, freesurfer, manifest,
                                            tables, stats, geometry)
    voxels = {k: N.standardized_voxels(volumes[k]) for k in N.BANK_VIEWS}
    out, maps = {"family_subjects": counts}, {}
    for v, view in enumerate(VIEWS):
        yz, pb, pa = N.content(y[v], e[v], partners[v], folds)
        var, scores = N.directions(pa - pb)
        entry = {"P_E": T.pooled(yz, pb), "share": T.pooled(yz, pa) - T.pooled(yz, pb), "variance": var.tolist(),
                 "D": float(var[: N.TOP].sum()), "directions": []}
        for k in range(N.TOP):
            n_r2, raw = N.read_families(scores[:, k], fams)
            entry["directions"].append({"variance": float(var[k]), "N": n_r2, "raw": raw,
                                        "plasma": N.family_r2(scores[plasma[0], k], plasma[1]) if len(plasma[0]) >= 50
                                        else None, "name": N.name_of(n_r2)})
        for scan_v, scan_key in enumerate(N.BANK_VIEWS):
            which = list(range(N.TOP)) if scan_v == v else [0]
            x, mask = voxels[scan_key]
            for k, r in zip(which, N.correlation_maps(x, mask, scores[:, which])):
                name = f"{view}_d{k + 1}_on_{VIEWS[scan_v]}"
                maps[name] = r.pop("map").astype(np.float16)
                entry.setdefault("maps", {})[name] = r
            entry["mask_voxels"] = int(mask.sum())
        out[view] = entry
        print(f"C4 {view}: share {entry['share']:.3f}, D {entry['D']:.2f}, first {entry['directions'][0]['name']}",
              flush=True)
    return out, maps


# --- score (cluster) -----------------------------------------------------------------------------------------------


def score(out, maps_out, a):
    reps, ids = representations(a.exports, a.ae64, a.ae96, a.bank3, a.bank2)
    all_counts = T.counts_of(len(ids[1]), seed=BOOT_SEED)
    groups = flair_groups(a.manifest, a.anchors)
    report = {"subjects": {"train": len(ids[0]), "heldout": len(ids[1])}}
    old = json.loads(Path(a.stage141).read_text())["P"]
    report["C1"] = c1(reps, all_counts, [groups.get(s) for s in np.asarray(ids[1]).astype(str)])
    gaps = {}
    for s in SEEDS:
        for view in VIEWS:
            new = report["C1"]["P"][f"3mm_s{s} <- ae64"][view]["kernel"]
            gaps[f"s{s}/{view}"] = abs(new - old[f"{EXPORT['3mm']}_s{s} <- ae64"][view]["kernel"])
    report["replica141"] = {"within": sum(g <= REPLICA for g in gaps.values()), "of": len(gaps),
                            "largest": max(gaps.values())}
    print(f"C1: G {report['C1']['G']}; replica of stage 141 {report['replica141']}", flush=True)
    values, _ = V.clinical(a.anchors, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse)
    report["C2"] = c2(reps, ids, values, all_counts)
    print(f"C2: {report['C2']['A']}", flush=True)
    report["C3"] = c3(reps, ids, a.anchors, a.freesurfer, a.manifest)
    print(f"C3: {report['C3']['D']}", flush=True)
    report["C4"], maps = c4(reps, ids, a.bank2, a.anchors, a.freesurfer, a.manifest,
                            (a.demographics, a.apoe, a.plasma, a.mmse))
    out, maps_out = Path(out), Path(maps_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    np.savez_compressed(maps_out, **maps)
    print("SCORE", out, flush=True)


def score_c3(out, a):
    reps, ids = representations(a.exports, a.ae64, a.ae96, a.bank3, a.bank2)
    report = {"C3": c3(reps, ids, a.anchors, a.freesurfer, a.manifest)}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("C3 SCORE", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def verdict_g2(d):
    if d["point"] >= GROW and d["lo"] > 0:
        return "the gap grows"
    if d["point"] <= -GROW and d["hi"] < 0:
        return "the gap shrinks"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "level"
    return "unresolved"


def verdict_j2(a):
    if a["point"] >= ADDS and a["lo"] > 0:
        return "the code adds"
    if abs(a["point"]) <= NOTHING and a["lo"] >= -NOTHING_INTERVAL and a["hi"] <= NOTHING_INTERVAL:
        return "adds nothing"
    return "partly"


def verdict_o2(d):
    if d["point"] <= -GROW and d["hi"] < 0:
        return "reconstruction falls behind"
    if d["point"] >= GROW and d["lo"] > 0:
        return "better"
    if abs(d["point"]) <= LEVEL and d["lo"] >= -LEVEL_INTERVAL and d["hi"] <= LEVEL_INTERVAL:
        return "no difference"
    return "partly"


def precondition_c(training):
    return all(training["views"][v]["stopped"] == "patience" for v in ("t1", "flair"))


def replica140(rep, stage140):
    old = json.loads(Path(stage140).read_text())["k"][str(RULE_K)]["r2"]
    within, largest, n = 0, 0.0, 0
    for res in RES:
        pairs = [(f"{res}_s{s}", f"{STAGE140_LABEL[res]}_s{s}") for s in SEEDS] + [(IMAGE[res], IMAGE[res])]
        for new_label, old_label in pairs:
            for view in VIEWS:
                for ro in A.READOUTS:
                    for m, x in rep["C3"]["r2"][new_label][view][ro].items():
                        gap = abs(x - old[old_label][view][ro][m])
                        n, largest = n + 1, max(largest, gap)
                        within += gap <= REPLICA
    return {"within": within, "of": n, "largest": largest}


def replica142(rep, stage142):
    old = json.loads(Path(stage142).read_text())["targets"]
    within, largest, n = 0, 0.0, 0
    for t, block in rep["C2"]["targets"].items():
        if t not in old:
            continue
        for view in VIEWS:
            gap = abs(block["3mm_s42 | ae64"][view]["kernel"]["delta"]
                      - old[t][f"{EXPORT['3mm']}_s42 | ae64"][view]["kernel"]["delta"])
            n, largest = n + 1, max(largest, gap)
            within += gap <= REPLICA
    return {"within": within, "of": n, "largest": largest}


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def rules(path, training, flair, stage140, stage142, stage143, maps=None, summary_path=None, figures=None):
    rep = json.loads(Path(path).read_text())
    tr = json.loads(Path(training).read_text())
    fl = json.loads(Path(flair).read_text())
    c_ok = precondition_c(tr)
    r141, r140, r142 = rep["replica141"], replica140(rep, stage140), replica142(rep, stage142)
    ok = c_ok and all(r["within"] == r["of"] and r["of"] > 0 for r in (r141, r140, r142))
    lines = ["== Stage 144: 3 mm against 2 mm, paired (the 2 mm autoencoder: stage 120's network with a 96^3 edge)",
             "   A, FLAIR protocols: " + ", ".join(f"{k} {v}" for k, v in fl["dimension"].items()) + "; by split "
             + "; ".join(f"{s}: " + ", ".join(f"{k} {v}" for k, v in c.items()) for s, c in fl["dimension_by_split"].items()),
             "     families: " + "; ".join(f"{k} {v}" for k, v in sorted(fl["flair"].items(), key=lambda kv: -kv[1])),
             "   B, precondition C: " + "; ".join(f"{v} stopped by {tr['views'][v]['stopped']} at best epoch "
                                                 f"{tr['views'][v]['epoch']} of {tr['views'][v]['epochs_run']}"
                                                 for v in ("t1", "flair")) + f" -> {'holds' if c_ok else 'fails'}",
             f"   replicas: stage 141 {r141['within']}/{r141['of']} (largest {r141['largest']:.4f}); stage 140 "
             f"{r140['within']}/{r140['of']} (largest {r140['largest']:.4f}); stage 142 {r142['within']}/{r142['of']} "
             f"(largest {r142['largest']:.4f})"]
    c1_, c2_, c3_, c4_ = rep["C1"], rep["C2"], rep["C3"], rep["C4"]
    v = {"C": c_ok, "replicas": ok}
    verdicts = {"G2": verdict_g2(c1_["dG"]), "J2": verdict_j2(c2_["A"]["2mm"]), "O2": verdict_o2(c3_["D"]["2mm"]),
                "D": N.verdict_d(c4_["T1"]["D"], c4_["FLAIR"]["D"]),
                "N": N.verdict_n({view: c4_[view]["directions"][0]["name"] for view in VIEWS})}
    if not ok:
        verdicts = {k: "not read" for k in verdicts}
    lines.append(f"   C1: G at 3 mm {fmt(c1_['G']['3mm'])}, at 2 mm {fmt(c1_['G']['2mm'])}; dG {fmt(c1_['dG'])} -> G2: "
                 f"{verdicts['G2']}")
    lines.append("     per seed: " + "; ".join(f"{t} ceiling {r['ceiling']:.3f}, P {r['P']:.3f}, gap {r['gap']:+.3f}"
                                              for t, r in c1_["seeds"].items()))
    for res, by in c1_.get("flair_groups", {}).items():
        lines.append(f"     within FLAIR groups, {res}: " + "; ".join(f"{g} G {x['G']:+.3f}" for g, x in by.items()))
    lines.append(f"   C2: Ā (seed 42 added to the autoencoder) at 3 mm {fmt(c2_['A']['3mm'])}, at 2 mm "
                 f"{fmt(c2_['A']['2mm'])}; difference {fmt(c2_['dA'])} -> J2: {verdicts['J2']}")
    for t, block in c2_["targets"].items():
        lines.append(f"     {t}: " + "; ".join(f"{res} code adds {fmt(block[f'{res}_s42 | {AE[res]}']['delta'])}, "
                                              f"autoencoder adds {fmt(block[f'{AE[res]} | {res}_s42']['delta'])}"
                                              for res in RES))
    lines.append(f"   C3 ({c3_['readable']} readable own parts of {c3_['measures']}): D at 3 mm {fmt(c3_['D']['3mm'])}, "
                 f"at 2 mm {fmt(c3_['D']['2mm'])}; difference {fmt(c3_['dD'])} -> O2: {verdicts['O2']}")
    lines.append(f"   C4 (2 mm, E the 2 mm autoencoder): " + "; ".join(
        f"{view} share {c4_[view]['share']:.3f}, top {N.TOP} {c4_[view]['D']:.2f}" for view in VIEWS)
        + f" -> D: {verdicts['D']}; N: {verdicts['N']}")
    for view in VIEWS:
        for k, d in enumerate(c4_[view]["directions"]):
            lines.append(f"     {view} d{k + 1} ({d['variance']:.2f}): " + ", ".join(
                f"{f} {N.fmt_r2(d['N'][f])}" for f in N.FAMILIES) + f"; plasma {N.fmt_r2(d['plasma'])} -> {d['name']}")
        for name, m in c4_[view].get("maps", {}).items():
            lines.append(f"     {name}: peak r {m['peak_r']:+.2f} at {tuple(m['peak'])}, threshold {m['threshold']:.2f}, "
                         f"{m['beyond']:.1%} of {c4_[view]['mask_voxels']} voxels beyond it")
    if stage143 and Path(stage143).exists():
        s143 = json.loads(Path(stage143).read_text())
        lines.append("   3 mm reference (stage 143, the 64^3 autoencoder alone): " + "; ".join(
            f"{view} share {s143['ae64'][view]['share']:.3f}, first {s143['ae64'][view]['directions'][0]['name']}"
            for view in VIEWS))
    gate = verdicts["G2"] == "the gap grows" or verdicts["O2"] == "reconstruction falls behind" or \
        verdicts["J2"] == "the code adds"
    lines.append(f"   gate: {'propose 1 mm' if gate else 'do not propose 1 mm'}" if ok else "   gate: not read")
    v.update(verdicts)
    v["gate"] = ("propose 1 mm" if gate else "do not propose 1 mm") if ok else "not read"
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    if maps and figures and Path(maps).exists():
        N.draw(maps, {"ae64+ae16": c4_}, figures)
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("flair")
    f.add_argument("out", type=Path)
    for name in ("manifest", "anchors", "exports"):
        f.add_argument(f"--{name}", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("maps", type=Path)
    for name in ("exports", "ae64", "ae96", "bank3", "bank2", "anchors", "freesurfer", "manifest", "demographics",
                 "apoe", "plasma", "mmse", "stage141"):
        s.add_argument(f"--{name}", required=True)
    c = sub.add_parser("c3", help="score C3 own parts and whole measures only")
    c.add_argument("out", type=Path)
    for name in ("exports", "ae64", "ae96", "bank3", "bank2", "anchors", "freesurfer", "manifest"):
        c.add_argument(f"--{name}", required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    for name in ("training", "flair", "stage140", "stage142"):
        r.add_argument(f"--{name}", required=True)
    for name in ("stage143", "maps", "summary", "figures"):
        r.add_argument(f"--{name}")
    a = ap.parse_args()
    if a.cmd == "flair":
        d = np.load(f"{a.exports}/{EXPORT['3mm']}_s42.npz")
        splits = {k: d[f"ids_{k}"].astype(str).tolist() for k in ("train", "val", "test")}
        counts = flair_counts(a.manifest, a.anchors, splits)
        if any(re.search(r"\d{3}_S_\d", k) for k in counts["flair"]):
            raise SystemExit("a protocol family looks like a subject ID")
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(counts, indent=1))
        print("FLAIR", counts["dimension"], flush=True)
    elif a.cmd == "score":
        score(a.out, a.maps, a)
    elif a.cmd == "c3":
        score_c3(a.out, a)
    else:
        rules(a.score, a.training, a.flair, a.stage140, a.stage142, a.stage143, a.maps, a.summary, a.figures)


if __name__ == "__main__":
    main()
