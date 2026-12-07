"""Stage 154 (rules in HANDOFF section 6, written 7 Dec about 22:45, before this code ran and before any result): does
stage 141's gap survive when each autoencoder sees both scans, and what is the autoencoders' own left-over?

    python both_views.py synthetic OUT.json [--root DIR] [--jobs 6] [--threads 2]              # PC: part A0
    python both_views.py score OUT.json MAPS.npz --exports DIR --ae64 NPZ --ae64s1 NPZ --ae64s2 NPZ --ae16 NPZ
        --anchors CSV --freesurfer CSV --manifest CSV --demographics CSV --apoe CSV --plasma CSV --mmse CSV
        --bank DIR                                                         # cluster, CPU: parts A and B, aggregates
    python both_views.py rules SYNTHETIC.json [--adni SCORE.json] [--maps MAPS.npz] [--stage148 JSON]
        [--summary TXT] [--figures DIR]                                                          # PC

Parts A0 and A are stage 141's gap (code_to_code, pinned beside this file) with every predictor and every partner given
both views side by side; the target is still one view, and the views are read separately and averaged. Part B is stage
143's content (name_content) with stage 148's A1 roles (swap_tests): the part of the 64^3 autoencoder's code that the
contrastive code cannot predict and the autoencoder's other seeds can. It is named by stage 143's families and rules,
and read from each scan's image once acquisition is taken out (rule X). Everything score writes is an aggregate over
subjects. The replicas read stage 141's and stage 143's outputs beside this folder. Run from the repo root with
PYTHONPATH=<stage154>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import code_to_code as T
import name_content as N
import swap_tests as S

HERE = Path(__file__).resolve().parent
VIEWS = T.VIEWS
MODES = ("same", "both")  # the predictor's (and partner's) own view, as stage 141; or both views side by side
SEES, BLIND, CLOSE = 0.02, 0.01, 0.5  # rule P2
SURVIVES, HALF, PER_SCAN, PER_SCAN_HI = 0.05, 0.5, 0.02, 0.05  # rule V
READABLE, SPECIFIC, NOT_SPECIFIC = 0.10, 0.10, 0.05  # rule X
REPLICA = 0.005
X_SEED = 154
BOTH, CROSSED = "|both", "|crossed"
JOINED = "+".join(T.AES) + BOTH
A1 = S.ARMS["A1"]  # y: the 64^3 autoencoder (seed 42); E: the contrastive seed 42 cut to 14 components; partners
C143 = "+".join(N.AES)  # stage 143's E, the key of its contrastive content
WHOLE = ("ae64", "ae16", S.YC)  # X's references: each whole code


def tally(gaps):
    return {"within": sum(g <= REPLICA for g in gaps.values()), "of": len(gaps),
            "largest": max(gaps.values()) if gaps else None,
            "ok": bool(gaps) and all(g <= REPLICA for g in gaps.values())}


# --- part A0: synthetic (PC) -------------------------------------------------------------------------------------


def side_by_side(x_by_view):
    return np.hstack([np.asarray(x_by_view[v], dtype=np.float64) for v in VIEWS])


def tasks_of(width):
    """Stage 141's side C tasks (a contrastive target, its partners and its predictors), once per mode:
    (mode, seed, kind, target, predictor, extra)."""
    return [(mode,) + tuple(t[1:]) for t in T.tasks_of(width) if t[0] == "C" for mode in MODES]


def one_task(mode, y_by_view, x_by_view, extra, folds):
    """P per target view and readout. same: stage 141's one_task. both: the predictor's two views side by side, with
    the extra columns added once."""
    if mode == "same":
        return T.one_task(y_by_view, x_by_view, extra, folds)
    x = side_by_side(x_by_view)
    if extra is not None:
        x = T.augment(x, extra)
    return {v: T.cross_fit(x, y_by_view[v], folds) for v in VIEWS}


def side_c(results):
    """code_to_code.width_statistics' side C block for one mode's results. That function reads both sides, so side A
    gets a copy of side C, which is dropped."""
    tagged = [(("C",) + tuple(t[1:]), r) for t, r in results]
    return T.width_statistics(tagged + [(("A",) + t[1:], r) for t, r in tagged])["C"]


def synthetic_run(loaded, jobs=1, threads=1):
    """loaded: {width: (codes, names, own, identity)} -> every P, and each width's side C statistics per mode."""
    from joblib import Parallel, delayed, parallel_backend

    report = {"settings": {"folds": T.FOLDS, "fold_seed": T.FOLD_SEED, "partners": T.PARTNERS,
                           "predictors": T.PREDICTORS, "sees": SEES, "blind": BLIND, "close": CLOSE}, "widths": {}}
    for width in T.WIDTHS:
        w = width[0]
        if w not in loaded:
            continue
        codes, names, own, identity = loaded[w]
        n = len(next(iter(codes.values()))["T1"])
        folds = T.fold_list(n)
        extras = {None: None, "own": own, "burden": own[:, [names.index(T.BURDEN)]]}
        tasks = tasks_of(width)
        with parallel_backend("loky", inner_max_num_threads=threads):
            res = Parallel(n_jobs=jobs)(delayed(one_task)(t[0], codes[t[3]], codes[t[4]], extras[t[5]], folds)
                                        for t in tasks)
        results = list(zip(tasks, res))
        block = {mode: side_c([(t, r) for t, r in results if t[0] == mode]) for mode in MODES}
        report["widths"][w] = {**block, "subjects": n, "factors": names,
                               "identity": json.loads(json.dumps(identity, default=str)),
                               "P": [{"task": list(map(str, t)), "P": r} for t, r in results]}
        s, b = block["same"], block["both"]
        print(f"width {w}: gap with the predictor's own view {s['median_gap']:+.3f}, with both views "
              f"{b['median_gap']:+.3f} (partner {b['median_partner']:.3f}, autoencoder {b['median_other']:.3f}); own "
              f"parts close {b.get('closed_other+own')}", flush=True)
    return report


def verdict_p2(report):
    blocks = [report["widths"][w]["both"] for w in T.RULE_WIDTHS]
    if all(b["median_gap"] >= SEES and b["all_above_zero"] and (b.get("closed_other+own") or 0) >= CLOSE
           for b in blocks):
        return "sees it"
    if all(b["median_gap"] < BLIND for b in blocks):
        return "blind"
    return "partly"


def replica_a0(report, stage141_synthetic):
    """Every width's and seed's same-view gaps (each kind, kernel) against stage 141's synthetic.json."""
    old = json.loads(Path(stage141_synthetic).read_text())["widths"]
    gaps = {}
    for w, block in report["widths"].items():
        for s, row in block["same"]["seeds"].items():
            for kind, g in row["gap"].items():
                gaps[f"{w}/{s}/{kind}"] = abs(g["kernel"] - old[w]["C"]["seeds"][s]["gap"][kind]["kernel"])
    return tally(gaps)


# --- part A: ADNI, rule V (cluster) ------------------------------------------------------------------------------


def both(rep):
    """The representation with every view replaced by both views side by side."""
    kind, _, parent, tr, he = rep
    tr = np.concatenate(list(np.asarray(tr, dtype=np.float64)), axis=1)
    he = np.concatenate(list(np.asarray(he, dtype=np.float64)), axis=1)
    return (kind, tr.shape[1], parent, np.stack([tr] * len(VIEWS)), np.stack([he] * len(VIEWS)))


def crossed(rep):
    """The representation with its views swapped: the T1 target is read from the FLAIR code, and the reverse."""
    kind, units, parent, tr, he = rep
    return (kind, units, parent, np.asarray(tr)[::-1], np.asarray(he)[::-1])


def joined(reps, labels):
    """Several representations side by side, each with both views."""
    parts = [both(reps[label]) for label in labels]
    tr, he = (np.concatenate([p[i] for p in parts], axis=2) for i in (3, 4))
    return ("joined", tr.shape[2], "+".join(labels), tr, he)


def gap_view(pairs, boots, target_list, partners_of, predictor, view):
    """code_to_code.gap_block on one target view (both of its view slots hold that view)."""
    keys = {(t, x) for t in target_list for x in list(partners_of[t]) + [predictor]}
    return T.gap_block({k: {v: pairs[k][view] for v in VIEWS} for k in keys},
                       {k: {v: boots[k][view] for v in VIEWS} for k in keys}, target_list, partners_of, predictor)


def part_a(reps, boot_n=None):
    """Stage 141's part B as it was (each predictor and partner on the target's view: the replica) and with both views,
    from representations already loaded; the described predictors beside them."""
    for t in T.TARGETS:
        if t not in reps:
            raise SystemExit(f"missing {t}")
    reps = T.with_reduced(dict(reps), T.TARGETS)
    n_held = reps[T.TARGETS[0]][4].shape[1]
    counts = T.counts_of(n_held, boot_n)
    same = {t: [f"{p}@pc{T.WIDTH}" for p in T.TARGETS if p != t] for t in T.TARGETS}
    for label in sorted({p for ps in same.values() for p in ps} | set(T.AES) | ({"image"} & set(reps))):
        reps[label + BOTH] = both(reps[label])
    for ae in T.AES:
        reps[ae + CROSSED] = crossed(reps[ae])
    reps[JOINED] = joined(reps, T.AES)
    partners = {"same": same, "both": {t: [p + BOTH for p in ps] for t, ps in same.items()}}
    predictors = {"same": list(T.AES), "both": [ae + BOTH for ae in T.AES]}
    described = [JOINED] + [ae + CROSSED for ae in T.AES] + (["image" + BOTH] if "image" in reps else [])
    wanted = {(t, x) for t in T.TARGETS for m in MODES for x in partners[m][t] + predictors[m]}
    wanted |= {(t, x) for t in T.TARGETS for x in described}
    pairs, boots = {}, {}
    for t, x in sorted(wanted):
        pairs[(t, x)], boots[(t, x)] = T.read_pair(reps, t, x, counts)
    report = {"settings": {"width": T.WIDTH, "boot": int(len(counts)), "survives": SURVIVES, "half": HALF,
                           "per_scan": PER_SCAN, "per_scan_hi": PER_SCAN_HI},
              "subjects": {"train": int(reps[T.TARGETS[0]][3].shape[1]), "heldout": int(n_held)},
              "P": {f"{t} <- {x}": pairs[(t, x)] for t, x in sorted(pairs)}}
    for m in MODES:
        report[m] = {ae: T.gap_block(pairs, boots, T.TARGETS, partners[m], p) for ae, p in zip(T.AES, predictors[m])}
    report["described"] = {
        "per_view": {m: {ae: {view: gap_view(pairs, boots, T.TARGETS, partners[m], p, view) for view in VIEWS}
                         for ae, p in zip(T.AES, predictors[m])} for m in MODES},
        "both_autoencoders": T.gap_block(pairs, boots, T.TARGETS, partners["both"], JOINED),
        "crossed": {ae: T.gap_block(pairs, boots, T.TARGETS, partners["same"], ae + CROSSED) for ae in T.AES},
    }
    if "image" in reps:
        report["described"]["image"] = T.gap_block(pairs, boots, T.TARGETS, partners["both"], "image" + BOTH)
    for ae in T.AES:
        print(f"{ae}: G with the target's view {T.fmt(report['same'][ae]['G'])}, with both views "
              f"{T.fmt(report['both'][ae]['G'])}", flush=True)
    return report


def verdict_v(report, g141):
    """report: part A's block; g141: stage 141's G per autoencoder (its point)."""
    gs = {ae: report["both"][ae]["G"] for ae in T.AES}
    if all(g["point"] >= SURVIVES and g["lo"] > 0 and g["point"] >= HALF * g141[ae] for ae, g in gs.items()):
        return "survives"
    if all(g["point"] <= PER_SCAN and g["hi"] <= PER_SCAN_HI for g in gs.values()):
        return "per scan only"
    return "partly"


def replica_a(report, s141):
    """The same-view G and every seed's gap against stage 141's score.json."""
    gaps = {}
    for ae in T.AES:
        old, new = s141["M"][ae], report["same"][ae]
        gaps[f"{ae}/G"] = abs(new["G"]["point"] - old["G"]["point"])
        for t in T.TARGETS:
            gaps[f"{ae}/{t}"] = abs(new["targets"][t]["gap"] - old["targets"][t]["gap"])
    return tally(gaps)


# --- part B: the autoencoder's own left-over, rules D, N and X (cluster) -------------------------------------------


def a1_content(reps, folds):
    """Stage 148's arm A1 per view, built as stage 143's build builds its content: R-hat_A1's share of the 64^3
    autoencoder's code, its directions' variance shares and the top scores."""
    y, e, p = N.stacked(reps[A1["y"]]), S.stacked_block(reps, A1["e"]), S.stacked_block(reps, A1["partners"])
    out = {}
    for v, view in enumerate(VIEWS):
        yz, pb, pa = N.content(y[v], e[v], p[v], folds)
        var, scores = N.directions(pa - pb)
        out[view] = {"P_E": T.pooled(yz, pb), "P_E_then_partners": T.pooled(yz, pa),
                     "share": T.pooled(yz, pa) - T.pooled(yz, pb), "variance": var.tolist(),
                     "D": float(var[:N.TOP].sum()), "scores": scores}
        print(f"A1, {view}: P(y | E) {out[view]['P_E']:.3f}, the other autoencoder seeds add {out[view]['share']:.3f}; "
              f"top {N.TOP} directions {out[view]['D']:.2f} of it", flush=True)
    return out


def residualized(s, acq, seed=X_SEED):
    """s minus its out-of-fold ridge prediction from the acquisition one-hots (standardized on the fitting folds; each
    column's penalty by leave-one-out)."""
    from sklearn.linear_model import RidgeCV

    s = np.asarray(s, dtype=np.float64).reshape(len(s), -1)
    acq = np.asarray(acq, dtype=np.float64)
    pred = np.zeros(s.shape)
    for held in T.fold_list(len(s), seed=seed):
        fit = np.setdiff1d(np.arange(len(s)), held)
        mean, sd = acq[fit].mean(0), acq[fit].std(0)
        sd[sd < 1e-8] = 1.0
        model = RidgeCV(alphas=N.ALPHAS, alpha_per_target=True).fit((acq[fit] - mean) / sd, s[fit])
        pred[held] = np.asarray(model.predict((acq[held] - mean) / sd)).reshape(len(held), -1)
    return s - pred


def scan_reading(y, image, v, folds):
    """y's pooled R2 (stage 105's readouts, cross-fitted) from its own scan's image components and from the other's."""
    own, other = (T.cross_fit(np.asarray(image[u], dtype=np.float64), y, folds) for u in (v, 1 - v))
    return {"own": own, "other": other, "S": own["kernel"] - other["kernel"]}


def x_block(scores, image, rows, acq, raw=True):
    """Rule X for one left-over (scores: {view: (subjects, k)}, all subjects; rows: those with acquisition, in acq's
    order): per view, the scores residualized on acquisition and read from each scan; S averaged over the views. raw
    adds the reading without the acquisition step."""
    folds = T.fold_list(len(rows), seed=X_SEED)
    img = np.asarray(image)[:, rows]
    out = {}
    for v, view in enumerate(VIEWS):
        s = np.asarray(scores[view], dtype=np.float64)[rows].reshape(len(rows), -1)
        out[view] = {"residual": scan_reading(residualized(s, acq), img, v, folds)}
        if raw:
            out[view]["raw"] = scan_reading(s, img, v, folds)
    out["S"] = float(np.mean([out[view]["residual"]["S"] for view in VIEWS]))
    if raw:
        out["S_raw"] = float(np.mean([out[view]["raw"]["S"] for view in VIEWS]))
    return out


def verdict_x(x_a1, x_c):
    if all(x_a1[view]["residual"]["own"]["kernel"] < READABLE for view in VIEWS):
        return "unreadable"
    if x_a1["S"] >= SPECIFIC and x_c["S"] <= NOT_SPECIFIC:
        return "scan-specific"
    if x_a1["S"] <= NOT_SPECIFIC:
        return "not scan-specific"
    return "partly"


def name_directions(scores, variance, fams, plasma, common, x_all, top=N.TOP):
    """Stage 143's reading of each top direction: N's numbers, the raw ones, all families together, plasma, the name."""
    out = []
    for k in range(top):
        s = scores[:, k]
        n_r2, raw = N.read_families(s, fams)
        out.append({"variance": variance[k], "N": n_r2, "raw": raw,
                    "together": N.family_r2(s[common], x_all) if x_all is not None else None,
                    "plasma": N.family_r2(s[plasma[0]], plasma[1]) if len(plasma[0]) >= 50 else None,
                    "name": N.name_of(n_r2)})
    return out


def part_b(reps, n_all, fams, plasma, image):
    """R-hat_A1 and stage 143's contrastive R-hat per view, over all subjects in stage 141's folds; A1's directions
    named (rules D and N); rule X for both left-overs and for the whole codes. Returns the report's block and A1's
    content (its scores feed the maps)."""
    folds = T.fold_list(n_all)
    reps = T.with_reduced(dict(reps), [S.YC], k=T.WIDTH)
    a1 = a1_content(reps, folds)
    c = N.build(reps, folds)
    common = sorted(set.intersection(*(set(f[0].tolist()) for f in fams.values())))
    at = {name: {r: j for j, r in enumerate(f[0].tolist())} for name, f in fams.items()}
    x_all = (np.hstack([fams[name][1][[at[name][r] for r in common]] for name in N.FAMILIES])
             if len(common) >= 50 else None)
    keep = ("P_E", "P_E_then_partners", "share", "variance", "D")
    block = {"A1": {}, "contrastive": {key: {view: {k: c[key][view][k] for k in keep} for view in VIEWS} for key in c},
             "family_subjects": {k: int(len(f[0])) for k, f in fams.items()}
             | {"all families": len(common), "plasma": int(len(plasma[0]))}}
    for view in VIEWS:
        b = a1[view]
        block["A1"][view] = {k: b[k] for k in keep}
        block["A1"][view]["directions"] = name_directions(b["scores"], b["variance"], fams, plasma, common, x_all)
    print("N, A1's first direction: " + "; ".join(f"{view} {block['A1'][view]['directions'][0]['name']}"
                                                  for view in VIEWS), flush=True)
    rows, acq = fams["acquisition"]
    whole = {label: {view: N.stacked(reps[label])[v] for v, view in enumerate(VIEWS)} for label in WHOLE}
    block["X"] = {"subjects": int(len(rows)),
                  "A1": x_block({view: a1[view]["scores"] for view in VIEWS}, image, rows, acq),
                  "contrastive": x_block({view: c[C143][view]["scores"] for view in VIEWS}, image, rows, acq),
                  "whole": {label: x_block(whole[label], image, rows, acq, raw=False) for label in WHOLE}}
    x = block["X"]
    print(f"X: S for A1 {x['A1']['S']:+.3f}, for the contrastive left-over {x['contrastive']['S']:+.3f}", flush=True)
    return block, a1


def score(out, maps_out, a, boot_n=None):
    codes = {t: f"{a.exports}/{t}.npz" for t in T.TARGETS}
    codes.update({"ae64": a.ae64, "ae64_s1": a.ae64s1, "ae64_s2": a.ae64s2, "ae16": a.ae16})
    reps, (ids_tr, ids_he) = A.representations(codes, {}, [], a.bank)
    all_ids = np.concatenate([ids_tr, ids_he]).astype(str)
    print(f"{len(reps)} representations; {len(ids_tr)} training and {len(ids_he)} held-out subjects", flush=True)
    report = {"settings": {"folds": T.FOLDS, "fold_seed": T.FOLD_SEED, "x_seed": X_SEED, "top": N.TOP,
                           "readable": READABLE, "specific": SPECIFIC, "not_specific": NOT_SPECIFIC,
                           "arm": {k: list(v) if isinstance(v, tuple) else v for k, v in A1.items()}},
              "subjects": {"train": len(ids_tr), "heldout": len(ids_he), "all": len(all_ids)}}
    report["A"] = part_a(reps, boot_n)
    volumes = N.bank_volumes(a.bank, all_ids)
    geometry = {s: sum((N.geometry_of(volumes[key][i]) for key in N.BANK_VIEWS), []) for i, s in enumerate(all_ids)}
    geometry = {s: g for s, g in geometry.items() if np.isfinite(g).all()}
    import nuisance as NU

    stats = {s: v.reshape(-1) for s, v in NU.bank_stats(a.bank, set(all_ids)).items() if np.isfinite(v).all()}
    fams, plasma, _ = N.label_families({"all": all_ids, "n_train": len(ids_tr)}, a.anchors, a.freesurfer, a.manifest,
                                       (a.demographics, a.apoe, a.plasma, a.mmse), stats, geometry)
    print(f"family subjects: { {k: len(f[0]) for k, f in fams.items()} }", flush=True)
    report["B"], a1 = part_b(reps, len(all_ids), fams, plasma, N.stacked(reps["image"]))
    voxels = {key: N.standardized_voxels(volumes[key]) for key in N.BANK_VIEWS}
    maps = {}
    for v, view in enumerate(VIEWS):
        entry = report["B"]["A1"][view]
        for scan_v, scan_key in enumerate(N.BANK_VIEWS):
            which = list(range(N.TOP)) if scan_v == v else [0]
            x, mask = voxels[scan_key]
            for k, r in zip(which, N.correlation_maps(x, mask, a1[view]["scores"][:, which])):
                name = f"{view}_d{k + 1}_on_{VIEWS[scan_v]}"
                maps[name] = r.pop("map").astype(np.float16)
                entry.setdefault("maps", {})[name] = r
            entry["mask_voxels"] = int(mask.sum())
    out, maps_out = Path(out), Path(maps_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    np.savez_compressed(maps_out, **maps)
    print("SCORE", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def f2(x):
    return "n/a" if x is None else f"{x:+.2f}"


def lines_a0(syn, r0, p2):
    lines = ["   A0, synthetic (stage 123's bundles; five folds over 1,000 subjects; one target view; views averaged)",
             f"     replica of stage 141's same-view gaps: {r0['within']} of {r0['of']} within {REPLICA} (largest "
             f"{r0['largest'] if r0['largest'] is None else round(r0['largest'], 4)})"]
    nan = float("nan")
    for w, b in syn["widths"].items():
        s, c = b["same"], b["both"]
        lines.append(f"     {w:>2} units, both views: partner {c['median_partner']:.3f}, autoencoder "
                     f"{c['median_other']:.3f}, gap {c['median_gap']:+.3f} (every seed above 0: {c['all_above_zero']}); "
                     f"with own parts {c.get('median_gap_other+own', nan):+.3f} (closes "
                     f"{c.get('closed_other+own') or 0:.2f}); burden's alone "
                     f"{c.get('median_gap_other+burden', nan):+.3f}; ridge gap {c['median_gap_linear']:+.3f}")
        lines.append(f"        the target's view only (stage 141): gap {s['median_gap']:+.3f}, own parts close "
                     f"{s.get('closed_other+own') or 0:.2f}, burden's alone {s.get('median_gap_other+burden', nan):+.3f}")
        lines.append("        both-view gaps per seed: " + ", ".join(f"{sd} {r['gap']['other']['kernel']:+.3f}"
                                                                     for sd, r in c["seeds"].items()))
    lines.append(f"   P2: {p2}")
    return lines


def lines_a(rep, p2, s141, v):
    ra = replica_a(rep, s141)
    g141 = {ae: s141["M"][ae]["G"]["point"] for ae in T.AES}
    sub = rep["subjects"]
    lines = [f"   A, ADNI ({sub['train']} training and {sub['heldout']} held-out subjects; the targets seeds 42, 1 and "
             f"2, each view read separately; partners cut to {T.WIDTH} components)",
             f"     replica of stage 141's G and per-seed gaps: {ra['within']} of {ra['of']} within {REPLICA} (largest "
             f"{ra['largest']:.4f})"]
    for ae in T.AES:
        s, b = rep["same"][ae], rep["both"][ae]
        lines.append(f"     {ae}: the target's view G {T.fmt(s['G'])}; both views G_both {T.fmt(b['G'])} (half of stage "
                     f"141's G: {HALF * g141[ae]:.3f}); ridge G_both {b['G_linear']:+.3f}")
        lines.append("        per seed, both views: " + "; ".join(
            f"{T.short(t)} ceiling {r['ceiling']:.3f}, P {r['P']:.3f}, gap {r['gap']:+.3f}"
            for t, r in b["targets"].items()))
    if not ra["ok"]:
        verdict = "not read (replica A fails)"
    elif p2 == "sees it":
        verdict = verdict_v(rep, g141)
    elif p2 == "partly":
        verdict = verdict_v(rep, g141) + " (with a caveat: P2 is partly)"
    else:
        verdict = f"not read (P2: {p2})"
    lines.append(f"   V: {verdict}")
    d = rep["described"]
    for m in MODES:
        lines.append(f"   described, each target view alone ({'both views' if m == 'both' else 'the target view'}): "
                     + "; ".join(f"{ae} " + ", ".join(f"{view} {T.fmt(d['per_view'][m][ae][view]['G'])}"
                                                      for view in VIEWS) for ae in T.AES))
    lines.append(f"   described, both autoencoders with both views (56 columns): G {T.fmt(d['both_autoencoders']['G'])}")
    lines.append("   described, the other scan's autoencoder alone, against the target view's partners: " + "; ".join(
        f"{ae} G {T.fmt(d['crossed'][ae]['G'])}" for ae in T.AES))
    if "image" in d:
        lines.append(f"   described, the image's 64 components with both views: G {T.fmt(d['image']['G'])}")
    v.update({"replica_A": ra["ok"], "V": verdict})
    return lines


def replica_b(blk, s143, s148):
    gaps = {f"{key}/{view}": abs(blk["contrastive"][key][view]["share"] - s143[key][view]["share"])
            for key in (C143, "ae64") for view in VIEWS}
    out = {"stage143": tally(gaps)}
    if s148 is None:
        out["stage148"] = None
    else:
        old = s148["arms"]["A1"]["shares"]
        out["stage148"] = tally({view: abs(blk["A1"][view]["share"] - old[view]) for view in VIEWS})
    out["ok"] = out["stage143"]["ok"] and bool(out["stage148"] and out["stage148"]["ok"])
    return out


def lines_b(blk, s143, s148, v):
    rb = replica_b(blk, s143, s148)
    a1, x = blk["A1"], blk["X"]
    r148 = rb["stage148"]
    lines = ["   B, the 64^3 autoencoder's own left-over R-hat_A1 (all subjects, stage 141's five folds):",
             f"     replicas: stage 143's contrastive shares {rb['stage143']['within']} of {rb['stage143']['of']} within "
             f"{REPLICA}; stage 148's A1 shares " + ("pending (no stage 148 score)" if r148 is None else
                                                    f"{r148['within']} of {r148['of']} within {REPLICA}"),
             "     A1: " + "; ".join(
                 f"{view} P(y | E) {a1[view]['P_E']:.3f}, the other autoencoder seeds add {a1[view]['share']:.3f}, top "
                 f"{N.TOP} directions {a1[view]['D']:.2f} ({', '.join(f'{u:.2f}' for u in a1[view]['variance'][:N.TOP])})"
                 for view in VIEWS),
             "     stage 143's contrastive left-over (E = both autoencoders): " + "; ".join(
                 f"{view} share {blk['contrastive'][C143][view]['share']:.3f}" for view in VIEWS),
             "     family subjects: " + ", ".join(f"{k} {n}" for k, n in blk["family_subjects"].items())]
    if s148 is not None:
        lines.append("     R-hat_A1's shares beside stage 148's: " + "; ".join(
            f"{view} {a1[view]['share']:.3f} / {s148['arms']['A1']['shares'][view]:.3f}" for view in VIEWS))
    first = {view: a1[view]["directions"][0]["name"] for view in VIEWS}
    if rb["ok"]:
        d = N.verdict_d(a1["T1"]["D"], a1["FLAIR"]["D"])
        n = N.verdict_n(first)
        xv = verdict_x(x["A1"], x["contrastive"])
        reading = N.reading(n)
    else:
        why = "not read (" + ("stage 148's A1 shares pending" if r148 is None else "a replica fails") + ")"
        d = n = xv = reading = why
    lines.append(f"   D: {d}")
    lines.append(f"   N, the first direction: {n}" + (f" (reads as {reading})" if rb["ok"] else ""))
    lines.append("   each direction's numbers (N's: anatomy, clinical, acquisition, scan statistics and geometry over "
                 "anatomy; raw scan statistics and geometry; all together; plasma):")
    for view in VIEWS:
        for k, dirn in enumerate(a1[view]["directions"]):
            nn, raw = dirn["N"], dirn["raw"]
            lines.append(f"     {view} d{k + 1} ({dirn['variance']:.2f} of the left-over): " + ", ".join(
                f"{fam} {f2(nn[fam])}" for fam in N.FAMILIES) + f"; raw stats {f2(raw['scan statistics'])}, raw "
                f"geometry {f2(raw['geometry'])}; together {f2(dirn['together'])}; plasma {f2(dirn['plasma'])} -> "
                f"{dirn['name']}")
    lines.append(f"   X, read from each scan's image (64 components) after acquisition is taken out ({x['subjects']} "
                 "subjects; kernel R2 own / other, S = own - other):")
    for label, key in (("R-hat_A1", "A1"), ("contrastive R-hat", "contrastive")):
        b = x[key]
        lines.append(f"     {label}: " + "; ".join(
            f"{view} {b[view]['residual']['own']['kernel']:.3f} / {b[view]['residual']['other']['kernel']:.3f}"
            for view in VIEWS) + f"; S {b['S']:+.3f} (without the acquisition step {b['S_raw']:+.3f}: " + "; ".join(
            f"{view} {b[view]['raw']['own']['kernel']:.3f} / {b[view]['raw']['other']['kernel']:.3f}" for view in VIEWS)
            + ")")
    lines.append(f"   X: {xv}")
    lines.append("   described, X's S for each whole code: " + "; ".join(
        f"{T.short(label)} {b['S']:+.3f} (" + ", ".join(
            f"{view} {b[view]['residual']['own']['kernel']:.3f} / {b[view]['residual']['other']['kernel']:.3f}"
            for view in VIEWS) + ")" for label, b in x["whole"].items()))
    lines.append("   where in the image (R-hat_A1's directions against the scans' voxels; threshold from 20 shuffles):")
    for view in VIEWS:
        for name, m in a1[view].get("maps", {}).items():
            lines.append(f"     {name}: peak r {m['peak_r']:+.2f} at {tuple(m['peak'])}, threshold {m['threshold']:.2f}, "
                         f"{m['beyond']:.1%} of {a1[view]['mask_voxels']} brain voxels beyond it")
    v.update({"replica_B": rb["ok"], "D": d, "N": n, "reading": reading, "X": xv})
    return lines


def rules(synthetic_path, adni_path=None, maps_path=None, stage148=None, summary_path=None, figures=None,
          stage141=HERE.parent / "stage141", stage143=HERE.parent / "stage143"):
    syn = json.loads(Path(synthetic_path).read_text())
    r0 = replica_a0(syn, Path(stage141) / "synthetic.json")
    p2 = verdict_p2(syn) if r0["ok"] else "not read (replica A0 fails)"
    lines = ["== Stage 154: stage 141's gap with both scans, and the autoencoders' own left-over (kernel readout)"]
    lines += lines_a0(syn, r0, p2)
    v = {"replica_A0": r0["ok"], "P2": p2}
    if adni_path:
        rep = json.loads(Path(adni_path).read_text())
        s141 = json.loads((Path(stage141) / "score.json").read_text())
        s143 = json.loads((Path(stage143) / "score.json").read_text())
        s148 = json.loads(Path(stage148).read_text()) if stage148 and Path(stage148).exists() else None
        lines += lines_a(rep["A"], p2, s141, v)
        lines += lines_b(rep["B"], s143, s148, v)
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    if adni_path and maps_path and figures and Path(maps_path).exists():
        N.draw(maps_path, {C143: rep["B"]["A1"]}, figures)  # draw reads rep["ae64+ae16"][view]["maps"]
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("out", type=Path)
    s.add_argument("--root", default=str(HERE.parent), help="where the bundles are (default: causal/)")
    s.add_argument("--jobs", type=int, default=6)
    s.add_argument("--threads", type=int, default=2)
    b = sub.add_parser("score")
    b.add_argument("out", type=Path)
    b.add_argument("maps", type=Path)
    for name in ("exports", "ae64", "ae64s1", "ae64s2", "ae16", "anchors", "freesurfer", "manifest", "demographics",
                 "apoe", "plasma", "mmse", "bank"):
        b.add_argument(f"--{name}", required=True)
    r = sub.add_parser("rules")
    r.add_argument("synthetic", type=Path)
    r.add_argument("--adni", type=Path)
    r.add_argument("--maps", type=Path)
    r.add_argument("--stage148", type=Path)
    r.add_argument("--summary", type=Path)
    r.add_argument("--figures", type=Path)
    a = ap.parse_args()
    if a.cmd == "synthetic":
        loaded = {w[0]: T.load_width(w, a.root) for w in T.WIDTHS}
        report = synthetic_run(loaded, a.jobs, a.threads)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1))
        print("SCORE", a.out, flush=True)
    elif a.cmd == "score":
        score(a.out, a.maps, a)
    else:
        rules(a.synthetic, a.adni, a.maps, a.stage148, a.summary, a.figures)


if __name__ == "__main__":
    main()
