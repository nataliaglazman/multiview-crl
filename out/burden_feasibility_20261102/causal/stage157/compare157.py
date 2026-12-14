"""Stage 157 step 4 (rules in stage 157's notes: written 8 Dec about 09:35, amended 8 Dec about 12:30 and 10 Dec about
12:30, before this code ran and before any step 4 result): stage 144's comparisons (high_res.py, pinned beside this
file) at 2 mm against 1 mm with step 2's 20-unit autoencoders, and stage 131's anchor rules on step 3's codes.

    python compare157.py score OUT.json MAPS.npz --exports2 DIR --exports1 DIR --ae96 NPZ --ae-dir DIR --bank2 DIR
        --bank1 DIR --anchors CSV --freesurfer CSV --manifest CSV --demographics CSV --apoe CSV --plasma CSV --mmse CSV
    python compare157.py described OUT.json --exports2 DIR --exports1 DIR --ae-dir DIR --anchors CSV --manifest CSV
        --demographics CSV --apoe CSV --plasma CSV --mmse CSV --tables DIR
    python compare157.py rules SCORE.json ANCHORS.json --stage131 JSON --stage144 JSON [--described JSON]
        [--twonn JSON] [--maps NPZ] [--summary TXT] [--figures DIR] [--logs1 LOG ...] [--logs2 LOG ...]

The 1 mm seeds are those whose export exists. Every 1 mm - 2 mm comparison uses the seeds present at both resolutions,
and the first of 42, 1, 2 among them takes seed 42's written role, its partners the others (10 Dec amendments 1-2).
Everything written is an aggregate over subjects. Run from the repo root with
PYTHONPATH=<stage157>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import added_value as V
import code_to_code as T
import high_res as H
import name_content as N

VIEWS = ("T1", "FLAIR")
RES = ("2mm", "1mm")  # reference, new
SEEDS = (42, 1, 2)
EXPORT = {"2mm": "adni_n4_96_codebatch_predict1_c20_20k_j3", "1mm": "adni_n4_192_codebatch_predict1_c20_20k_j6"}
AE = {"2mm": "ae96u20", "1mm": "ae192u20"}  # step 2's 20-unit autoencoders, seed 42
AE_DIR = {"2mm": "ae96_u20_s{}", "1mm": "ae192_u20_s{}"}
AE14 = "ae96"  # stage 144's 14-unit 2 mm autoencoder: the replicas only
IMAGE = {"2mm": "image_2mm", "1mm": "image_1mm"}
EDGE = {"2mm": 96, "1mm": 192}
WIDTH = 20  # G1's partners are cut to 20 components (8 Dec amendment)
BOOT_SEED = 157
REPLICA = 0.005
FINE = ("thickness", "hippocampus")
REST = ("icv", "brain", "ventricle", "wmh", "asymmetry")
ORDER = ("icv", "brain", "ventricle", "hippocampus", "thickness", "wmh", "asymmetry")


def code(res, s):
    return f"{res}_s{s}"


def seeds_present(exports1):
    return tuple(s for s in SEEDS if Path(f"{exports1}/{EXPORT['1mm']}_s{s}.npz").exists())


def roles(matched):
    """The seed in seed 42's written role, and its partners (10 Dec amendment 2)."""
    if len(matched) < 2:
        raise SystemExit(f"step 4 needs at least 2 of the 3 seeds at both resolutions; it has {list(matched)}")
    y = 42 if 42 in matched else matched[0]
    return y, tuple(s for s in matched if s != y)


def ae_path(ae_dir, res, seed=42):
    return f"{ae_dir}/{AE_DIR[res].format(seed)}/trained.npz"


def save(report, out):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))


# --- representations ---------------------------------------------------------------------------------------------


def representations(a, seeds1, extra=None, images=True):
    codes = {code("2mm", s): f"{a.exports2}/{EXPORT['2mm']}_s{s}.npz" for s in SEEDS}
    codes.update({code("1mm", s): f"{a.exports1}/{EXPORT['1mm']}_s{s}.npz" for s in seeds1})
    codes.update({AE[res]: ae_path(a.ae_dir, res) for res in RES})
    if getattr(a, "ae96", None):
        codes[AE14] = a.ae96
    codes.update(extra or {})
    reps, ids = A.representations(codes, {}, [], a.bank2 if images else None)
    if images:
        reps[IMAGE["2mm"]] = reps.pop("image")
        s = A.image_scores(a.bank1)
        held = np.concatenate([s["ids_val"], s["ids_test"]])
        if not (np.array_equal(s["ids_train"], ids[0]) and np.array_equal(held, ids[1])):
            raise SystemExit("the 1 mm bank's subjects differ from the codes'")
        reps[IMAGE["1mm"]] = ("image", s["train"].shape[2], None, s["train"], np.concatenate([s["val"], s["test"]], axis=1))
    return reps, ids


# --- C1: code to code (rule G1) ------------------------------------------------------------------------------------


def gap(reps, counts, targets, ae, width):
    """high_res.c1's loop at one resolution: per target the ceiling (the median over its partners, cut to width
    components) minus P(target | autoencoder), views averaged; G is the median over targets, with its resamples."""
    gaps, gap_b, per_seed, pairs = [], [], {}, {}
    for t in targets:
        partners = [f"{p}@pc{width}" for p in targets if p != t]
        preds = {x: H.predictions(reps, t, x) for x in partners + [ae]}
        p = {x: {view: {ro: T.pooled(yh, pr[ro]) for ro in T.READOUTS} for view, (yh, pr) in pv.items()}
             for x, pv in preds.items()}
        b = {x: np.mean([T.boot_pooled(yh, pr["kernel"], counts) for yh, pr in pv.values()], axis=0)
             for x, pv in preds.items()}
        kernel = {x: float(np.mean([p[x][view]["kernel"] for view in VIEWS])) for x in p}
        c = float(np.median([kernel[x] for x in partners]))
        gaps.append(c - kernel[ae])
        gap_b.append(np.median([b[x] for x in partners], axis=0) - b[ae])
        per_seed[t] = {"ceiling": c, "P": kernel[ae], "gap": c - kernel[ae]}
        pairs.update({f"{t} <- {x}": p[x] for x in p})
    return float(np.median(gaps)), np.median(gap_b, axis=0), per_seed, pairs


def c1(reps, counts, matched):
    new, ref = RES[1], RES[0]
    labels = list(dict.fromkeys([code(res, s) for res in RES for s in matched] + [code("2mm", s) for s in SEEDS]))
    reduced = T.with_reduced(dict(reps), labels, k=WIDTH)
    point, samples, per_seed, pairs = {}, {}, {}, {}
    for res in RES:
        point[res], samples[res], ps, pp = gap(reduced, counts, [code(res, s) for s in matched], AE[res], WIDTH)
        per_seed.update(ps)
        pairs.update(pp)
    g3, b3, ps3, _ = gap(reduced, counts, [code("2mm", s) for s in SEEDS], AE["2mm"], WIDTH)
    r14 = T.with_reduced(dict(reps), [code("2mm", s) for s in SEEDS], k=14)
    g14, _, ps14, pp14 = gap(r14, counts, [code("2mm", s) for s in SEEDS], AE14, 14)
    return {"G": {res: H.summary(point[res], samples[res]) for res in RES},
            "dG": H.summary(point[new] - point[ref], samples[new] - samples[ref]),
            "seeds": per_seed, "P": pairs, "matched": list(matched),
            "described": {"2mm_three_seeds": {**H.summary(g3, b3), "seeds": ps3}},
            "replica144": {"G": g14, "seeds": ps14, "P": pp14}}


# --- C2: clinical (rule J1) ----------------------------------------------------------------------------------------


def c2(reps, ids, values, all_counts, y):
    """high_res.c2's computation: ΔR2 of the code in seed 42's role added to the autoencoder, and the reverse, per
    target, view and resolution; Ā per resolution and its paired difference; and stage 144's 2 mm cell (seed 42 added
    to its 14-unit autoencoder) for the replica."""
    new, ref = RES[1], RES[0]
    pairs = [(AE[res], code(res, y)) for res in RES] + [(code(res, y), AE[res]) for res in RES]
    if AE14 in reps:
        pairs.append((AE14, code("2mm", 42)))
    ids_tr, ids_he = (np.asarray(i).astype(str) for i in ids)
    out, samples = {"targets": {}, "subjects": {}, "y": y}, {}
    for target in V.RULE_TARGETS + V.DESCRIBED_TARGETS:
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
        for base, added in pairs:
            cell = {}
            for v, view in enumerate(VIEWS):
                b_tr, b_he = (np.asarray(arr[v], dtype=np.float64) for arr in reps[base][3:5])
                x_tr, x_he = (np.asarray(arr[v], dtype=np.float64) for arr in reps[added][3:5])
                r = V.base_and_added(b_tr[rows_tr], b_he[rows_he], x_tr[rows_tr], x_he[rows_he], t_tr)
                cell[view] = {ro: {"base": float(V.r2_cols(t_he, r[ro][0])[0]),
                                   "delta": float(V.r2_cols(t_he, r[ro][1])[0] - V.r2_cols(t_he, r[ro][0])[0])}
                              for ro in V.READOUTS}
                samples[(target, base, added, view)] = V.weighted_delta(t_he[:, 0], r["kernel"][0][:, 0],
                                                                        r["kernel"][1][:, 0], counts)
            point = float(np.mean([cell[view]["kernel"]["delta"] for view in VIEWS]))
            cell["delta"] = H.summary(point, np.mean([samples[(target, base, added, view)] for view in VIEWS], axis=0))
            block[f"{added} | {base}"] = cell
        out["targets"][target] = block
    have = [t for t in V.RULE_TARGETS if t in out["targets"]]
    mean_b = {}
    for res in RES:
        base, added = AE[res], code(res, y)
        point = float(np.mean([out["targets"][t][f"{added} | {base}"]["delta"]["point"] for t in have]))
        mean_b[res] = np.mean([np.mean([samples[(t, base, added, view)] for view in VIEWS], axis=0) for t in have],
                              axis=0)
        out.setdefault("A", {})[res] = H.summary(point, mean_b[res])
    out["dA"] = H.summary(out["A"][new]["point"] - out["A"][ref]["point"], mean_b[new] - mean_b[ref])
    out["rule_targets"] = have
    return out


# --- C3: own parts (rule O1) ---------------------------------------------------------------------------------------


def d_statistics(r2, boot, n_measures, matched):
    """high_res.d_statistics with its images, autoencoders and seeds as this stage's: D per resolution over the own
    parts either image reads (the autoencoder's R2 minus the seeds' median, views averaged), and the paired difference."""
    new, ref = RES[1], RES[0]
    readable = np.zeros(n_measures, dtype=bool)
    for img in IMAGE.values():
        readable |= np.maximum(r2[img]["T1"]["kernel"], r2[img]["FLAIR"]["kernel"]) >= H.READABLE
    point, samples = {}, {}
    for res in RES:
        codes = [code(res, s) for s in matched]
        ae = np.mean([r2[AE[res]][v]["kernel"] for v in VIEWS], axis=0)
        seeds = np.median([np.mean([r2[c][v]["kernel"] for v in VIEWS], axis=0) for c in codes], axis=0)
        point[res] = float((ae - seeds)[readable].mean())
        ae_b = np.mean([boot[(AE[res], v)] for v in VIEWS], axis=0)
        seeds_b = np.median([np.mean([boot[(c, v)] for v in VIEWS], axis=0) for c in codes], axis=0)
        samples[res] = (ae_b - seeds_b)[:, readable].mean(1)
    return {"D": {res: H.summary(point[res], samples[res]) for res in RES},
            "dD": H.summary(point[new] - point[ref], samples[new] - samples[ref]), "readable": int(readable.sum())}


def c3(reps, ids, anchors, freesurfer, manifest, matched, boot_n=None):
    import own_parts as O
    import shared_measures as SM

    values, near, _ = A.load_anchors(anchors, manifest=manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(anchors, freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, meta, _ = O.table(raw, cols, ids[0], ids[1], main)
    y_tr, y_he, share, _ = O.own(x_tr, x_he, H.RULE_K)
    labels = [code(res, s) for res in RES for s in matched] + [code("2mm", s) for s in SEEDS] + list(AE.values()) \
        + [AE14] + list(IMAGE.values())
    wanted = {k: reps[k] for k in dict.fromkeys(labels) if k in reps}
    r2, boot = O.read(wanted, rows_tr, rows_he, y_tr, y_he, seed=100 + H.RULE_K, boot_n=boot_n)
    whole_tr, whole_he, _, _ = O.own(x_tr, x_he, 0)
    whole_r2, whole_boot = O.read(wanted, rows_tr, rows_he, whole_tr, whole_he, seed=100, boot_n=boot_n)
    table = lambda r: {lab: {v: {ro: dict(zip(names, r[lab][v][ro].tolist())) for ro in A.READOUTS}  # noqa: E731
                             for v in VIEWS} for lab in r}
    return {**d_statistics(r2, boot, len(names), matched),
            "whole": {**d_statistics(whole_r2, whole_boot, len(names), matched), "r2": table(whole_r2)},
            "measures": len(names), "share": share,
            "subjects": {"train": len(rows_tr), "heldout": len(rows_he)}, "r2": table(r2)}


# --- C4: naming (rules D and N) ------------------------------------------------------------------------------------


def c4(reps, ids, bank, y_label, e_label, partner_labels, anchors, freesurfer, manifest, tables, maps=True):
    """high_res.c4 with its labels and bank as arguments: stage 143's construction (Y's part that E cannot predict and
    the partners can), its families, rules' numbers and, if maps, the voxel maps on the bank's scans."""
    import nuisance as NU

    all_ids = np.concatenate(ids).astype(str)
    y = N.stacked(reps[y_label])
    e = N.stacked(reps[e_label])
    partners = np.concatenate([N.stacked(reps[p]) for p in partner_labels], axis=2)
    folds = T.fold_list(len(all_ids))
    volumes = N.bank_volumes(bank, all_ids)
    geometry = {s: sum((N.geometry_of(volumes[k][i]) for k in N.BANK_VIEWS), []) for i, s in enumerate(all_ids)}
    geometry = {s: g for s, g in geometry.items() if np.isfinite(g).all()}
    stats = {s: v.reshape(-1) for s, v in NU.bank_stats(bank, set(all_ids)).items() if np.isfinite(v).all()}
    fams, plasma, counts = N.label_families({"all": all_ids, "n_train": len(ids[0])}, anchors, freesurfer, manifest,
                                            tables, stats, geometry)
    voxels = {k: N.standardized_voxels(volumes[k]) for k in N.BANK_VIEWS} if maps else {}
    out, boxes = {"family_subjects": counts, "y": y_label, "e": e_label, "partners": list(partner_labels)}, {}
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
        for scan_v, scan_key in enumerate(N.BANK_VIEWS if maps else ()):
            which = list(range(N.TOP)) if scan_v == v else [0]
            x, mask = voxels[scan_key]
            for k, r in zip(which, N.correlation_maps(x, mask, scores[:, which])):
                name = f"{view}_d{k + 1}_on_{VIEWS[scan_v]}"
                boxes[name] = r.pop("map").astype(np.float16)
                entry.setdefault("maps", {})[name] = r
            entry["mask_voxels"] = int(mask.sum())
        out[view] = entry
        print(f"C4 {y_label} against {e_label}, {view}: share {entry['share']:.3f}, D {entry['D']:.2f}, first "
              f"{entry['directions'][0]['name']}", flush=True)
    return out, boxes


# --- score (cluster) -----------------------------------------------------------------------------------------------


def score(out, maps_out, a):
    seeds1 = seeds_present(a.exports1)
    matched = tuple(s for s in SEEDS if s in seeds1)
    y, partners = roles(matched)
    reps, ids = representations(a, seeds1)
    all_counts = T.counts_of(len(ids[1]), seed=BOOT_SEED)
    report = {"subjects": {"train": len(ids[0]), "heldout": len(ids[1])},
              "seeds": {"1mm": list(seeds1), "matched": list(matched), "y": y, "partners": list(partners),
                        "provisional": 42 not in matched}}
    report["C1"] = c1(reps, all_counts, matched)
    print(f"C1: G {report['C1']['G']}; dG {report['C1']['dG']}; stage 144's 2 mm G again {report['C1']['replica144']['G']:.4f}",
          flush=True)
    save(report, out)
    values, _ = V.clinical(a.anchors, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse)
    report["C2"] = c2(reps, ids, values, all_counts, y)
    print(f"C2: {report['C2']['A']}", flush=True)
    save(report, out)
    report["C3"] = c3(reps, ids, a.anchors, a.freesurfer, a.manifest, matched)
    print(f"C3: {report['C3']['D']}", flush=True)
    save(report, out)
    tables = (a.demographics, a.apoe, a.plasma, a.mmse)
    report["C4_2mm"], _ = c4(reps, ids, a.bank2, code("2mm", y), AE["2mm"], [code("2mm", p) for p in partners],
                             a.anchors, a.freesurfer, a.manifest, tables, maps=False)
    save(report, out)
    report["C4"], boxes = c4(reps, ids, a.bank1, code("1mm", y), AE["1mm"], [code("1mm", p) for p in partners],
                             a.anchors, a.freesurfer, a.manifest, tables, maps=True)
    save(report, out)
    np.savez_compressed(Path(maps_out), **boxes)
    print("SCORE", out, flush=True)


# --- described (cluster): stage 154's both-scan gap, stage 148's swapped arm ---------------------------------------


def both_scans(reps, counts, matched, res):
    """Stage 154's part A at one resolution with one autoencoder: G with each partner and the autoencoder on the
    target's view (stage 141's) and with both views side by side."""
    import both_views as BV

    targets = [code(res, s) for s in matched]
    r = T.with_reduced(dict(reps), targets, k=WIDTH)
    same = {t: [f"{p}@pc{WIDTH}" for p in targets if p != t] for t in targets}
    for label in {p for ps in same.values() for p in ps} | {AE[res]}:
        r[label + BV.BOTH] = BV.both(r[label])
    partners = {"same": same, "both": {t: [p + BV.BOTH for p in ps] for t, ps in same.items()}}
    predictor = {"same": AE[res], "both": AE[res] + BV.BOTH}
    pairs, boots = {}, {}
    for m in partners:
        for t in targets:
            for x in partners[m][t] + [predictor[m]]:
                if (t, x) not in pairs:
                    pairs[(t, x)], boots[(t, x)] = T.read_pair(r, t, x, counts)
    return {m: T.gap_block(pairs, boots, targets, partners[m], predictor[m]) for m in partners}


def swapped(reps, ids, a, y):
    """Stage 148's swapped arm A1 at each resolution under the strong base with acquisition (1,000 permutations):
    the 20-unit autoencoder seed 42 against the contrastive code in seed 42's role cut to 20 components, with
    autoencoder seeds 1 and 2 as partners."""
    import biomarker_graph as G
    import leftover_tests as L
    import more_labels as M
    import swap_tests as S

    all_ids = np.concatenate(ids).astype(str)
    main = G.main_subjects(a.anchors, a.manifest)
    values, _ = M.targets(a.tables, main)
    clinical, _ = V.clinical(a.anchors, a.manifest, a.demographics, a.apoe, a.plasma, a.mmse)
    for s, row in clinical.items():
        values.setdefault(s, {}).update(row)
    prognosis = L.prognosis_data(a.tables, main)
    acq = S.acquisition_table(a.manifest, a.anchors, all_ids)
    reps = T.with_reduced(dict(reps), [code(res, y) for res in RES], k=WIDTH)
    out = {}
    for res in RES:
        arm = f"A1_{res}"
        S.ARMS[arm] = {"y": AE[res], "e": (f"{code(res, y)}@pc{WIDTH}",),
                       "partners": (f"{AE[res]}_s1", f"{AE[res]}_s2")}
        l, l_share, shares, other = S.arm_content(reps, arm, len(all_ids))
        out[res] = {"arm": {k: list(v) if isinstance(v, tuple) else v for k, v in S.ARMS[arm].items()},
                    "shares": shares, "l_share": l_share, "leak": S.leak(l, other),
                    "tests": S.arm_tests(arm, l, other, values, prognosis, acq, all_ids, kinds=("strong+acq",))}
        print(f"A1 at {res}: shares {shares}, leak {out[res]['leak']:.3f}, "
              f"{len(S.associated(out[res]['tests']['strong+acq']))} associated", flush=True)
    return out


def described(out, a):
    seeds1 = seeds_present(a.exports1)
    matched = tuple(s for s in SEEDS if s in seeds1)
    y, _ = roles(matched)
    extra = {f"{AE[res]}_s{s}": ae_path(a.ae_dir, res, s) for res in RES for s in (1, 2)}
    reps, ids = representations(a, seeds1, extra=extra, images=False)
    counts = T.counts_of(len(ids[1]), seed=BOOT_SEED)
    report = {"seeds": {"1mm": list(seeds1), "matched": list(matched), "y": y}, "both_scans": {}}
    for res in RES:
        report["both_scans"][res] = both_scans(reps, counts, matched, res)
        print(f"both scans at {res}: G same {report['both_scans'][res]['same']['G']}, both "
              f"{report['both_scans'][res]['both']['G']}", flush=True)
        save(report, out)
    report["swapped"] = swapped(reps, ids, a, y)
    save(report, out)
    print("DESCRIBED", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def stage131_rules():
    import importlib.util

    spec = importlib.util.spec_from_file_location("stage131_summary", Path(__file__).with_name("stage131_summary.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def anchor_value(report, label, view, target, readout="kernel", subset="same_visit"):
    return report["r2"][subset][label][view][readout][target]["r2"]


def anchor_cell(report, target, view, seeds, readout="kernel", subset="same_visit"):
    """Stage 131's cell with 1 mm as the new side and 2 mm as the reference: Δ = median(1 mm) - median(2 mm); apart
    if every 1 mm seed lies on the same side of every 2 mm seed."""
    import statistics

    new = [anchor_value(report, code("1mm", s), view, target, readout, subset) for s in seeds]
    ref = [anchor_value(report, code("2mm", s), view, target, readout, subset) for s in seeds]
    return {"2mm": ref, "1mm": new, "delta": statistics.median(new) - statistics.median(ref),
            "above": min(new) > max(ref), "below": max(new) < min(ref)}


def replica_anchors(report, stage131):
    old = json.loads(Path(stage131).read_text())
    gaps = []
    for s in SEEDS:
        for view in VIEWS:
            ours = report["r2"]["same_visit"][code("2mm", s)][view]["kernel"]
            theirs = old["r2"]["same_visit"][code("2mm", s)][view]["kernel"]
            gaps += [abs(ours[t]["r2"] - theirs[t]["r2"]) for t in theirs]
    return {"within": sum(g <= REPLICA for g in gaps), "of": len(gaps), "largest": max(gaps)}


def replicas_144(rep, stage144):
    old = json.loads(Path(stage144).read_text())
    out = {}
    g = abs(rep["C1"]["replica144"]["G"] - old["C1"]["G"]["2mm"]["point"])
    out["G"] = {"within": int(g <= REPLICA), "of": 1, "largest": g}
    gaps = []
    for t, block in old["C2"]["targets"].items():
        key = "2mm_s42 | ae96"
        if key not in block:
            continue
        for view in VIEWS:
            new = rep["C2"]["targets"].get(t, {}).get(key, {}).get(view, {}).get("kernel", {}).get("delta")
            gaps.append(np.inf if new is None else abs(new - block[key][view]["kernel"]["delta"]))
    out["J2"] = {"within": sum(x <= REPLICA for x in gaps), "of": len(gaps), "largest": max(gaps) if gaps else np.inf}
    gaps = []
    for label in [code("2mm", s) for s in SEEDS] + [AE14, IMAGE["2mm"]]:
        for view in VIEWS:
            for ro in A.READOUTS:
                for m, x in old["C3"]["r2"][label][view][ro].items():
                    new = rep["C3"]["r2"].get(label, {}).get(view, {}).get(ro, {}).get(m)
                    gaps.append(np.inf if new is None else abs(new - x))
    out["O2"] = {"within": sum(x <= REPLICA for x in gaps), "of": len(gaps), "largest": max(gaps) if gaps else np.inf}
    return out


def verdict_t1(cells, rule_t):
    text = rule_t(cells)
    return text.split(":")[0].replace("training at 2 mm", "training at 1 mm")


def fmt(s):
    return f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def fmt_cell(c):
    new = " ".join(f"{x:+.2f}" for x in c["1mm"])
    ref = " ".join(f"{x:+.2f}" for x in c["2mm"])
    mark = " apart↑" if c["above"] else " apart↓" if c["below"] else ""
    return f"Δ {c['delta']:+.3f}{mark} (1 mm {new}; 2 mm {ref})"


def rules(path, anchors_path, stage131, stage144, described_path=None, twonn_path=None, maps=None, summary_path=None,
          figures=None, logs1=(), logs2=()):
    s131 = stage131_rules()
    rep = json.loads(Path(path).read_text())
    anc = json.loads(Path(anchors_path).read_text())
    seeds = rep["seeds"]
    matched = tuple(seeds["matched"])
    r_anchor, r144 = replica_anchors(anc, stage131), replicas_144(rep, stage144)
    ok = all(r["within"] == r["of"] and r["of"] > 0 for r in [r_anchor, *r144.values()])
    lines = [f"== Stage 157 step 4: 2 mm against 1 mm (20-unit autoencoders; seeds at both resolutions "
             f"{', '.join(map(str, matched))}; seed {seeds['y']} in seed 42's role, partners "
             f"{', '.join(map(str, seeds['partners']))})",
             "   " + ("PROVISIONAL: seed 42 is missing at 1 mm; the three-seed reading follows its export (10 Dec "
                     "amendment 3)" if seeds["provisional"] else "all three seeds"),
             f"   replicas: stage 131's 2 mm anchors {r_anchor['within']}/{r_anchor['of']} (largest "
             f"{r_anchor['largest']:.4f}); stage 144's 2 mm G {r144['G']['within']}/1 ({r144['G']['largest']:.4f}), "
             f"J2 {r144['J2']['within']}/{r144['J2']['of']} ({r144['J2']['largest']:.4f}), O2 own parts "
             f"{r144['O2']['within']}/{r144['O2']['of']} ({r144['O2']['largest']:.4f})"]
    cells = {t: {v: anchor_cell(anc, t, v, matched) for v in VIEWS} for t in ORDER}
    c1_, c2_, c3_, c4_ = rep["C1"], rep["C2"], rep["C3"], rep["C4"]
    verdicts = {"T1": verdict_t1(cells, s131.rule_t), "K1": s131.rule_k(cells).split(":")[0],
                "G1": H.verdict_g2(c1_["dG"]), "J1": H.verdict_j2(c2_["A"]["1mm"]), "O1": H.verdict_o2(c3_["D"]["1mm"]),
                "D": N.verdict_d(c4_["T1"]["D"], c4_["FLAIR"]["D"]),
                "N": N.verdict_n({view: c4_[view]["directions"][0]["name"] for view in VIEWS})}
    if not ok:
        verdicts = {k: "not read" for k in verdicts}
    lines.append("   T1, the fine anatomy (kernel R², held-out same-visit subjects, adjusted for icv), T1 | FLAIR:")
    lines += [f"     {t:<12} {fmt_cell(cells[t]['T1'])} | {fmt_cell(cells[t]['FLAIR'])}" for t in FINE]
    lines.append(f"     -> T1: {verdicts['T1']}")
    lines.append("   K1, the other anchors, T1 | FLAIR:")
    lines += [f"     {t:<12} {fmt_cell(cells[t]['T1'])} | {fmt_cell(cells[t]['FLAIR'])}" for t in REST]
    lines.append(f"     -> K1: {verdicts['K1']}")
    for title, readout, subset, targets in (("linear, same-visit", "linear", "same_visit", ORDER),
                                            ("kernel, raw anchors", "kernel", "same_visit",
                                             tuple(f"raw:{t}" for t in ORDER if t != "icv")),
                                            ("kernel, all subjects", "kernel", "all", ORDER)):
        lines.append(f"     described, {title}, T1 | FLAIR:")
        for t in targets:
            try:
                row = [fmt_cell(anchor_cell(anc, t, v, matched, readout, subset)) for v in VIEWS]
            except KeyError:
                continue
            lines.append(f"       {t:<16} {row[0]} | {row[1]}")
    lines.append(f"   G1: G at 2 mm {fmt(c1_['G']['2mm'])}, at 1 mm {fmt(c1_['G']['1mm'])}; dG {fmt(c1_['dG'])} -> "
                 f"{verdicts['G1']}")
    lines.append("     per seed: " + "; ".join(f"{t} ceiling {r['ceiling']:.3f}, P {r['P']:.3f}, gap {r['gap']:+.3f}"
                                              for t, r in c1_["seeds"].items()))
    d3 = c1_["described"]["2mm_three_seeds"]
    lines.append(f"     described: 2 mm over stage 131's three seeds (20-unit autoencoder) G {fmt(d3)}; stage 144's "
                 f"2 mm G again (14-unit, three seeds) {c1_['replica144']['G']:+.3f}")
    lines.append(f"   J1: Ā (seed {c2_['y']} added to the autoencoder) at 1 mm {fmt(c2_['A']['1mm'])}; at 2 mm "
                 f"{fmt(c2_['A']['2mm'])}; difference {fmt(c2_['dA'])} -> {verdicts['J1']}")
    for t, block in c2_["targets"].items():
        lines.append(f"     {t}: " + "; ".join(
            f"{res} code adds {fmt(block[f'{code(res, c2_['y'])} | {AE[res]}']['delta'])}, autoencoder adds "
            f"{fmt(block[f'{AE[res]} | {code(res, c2_['y'])}']['delta'])}" for res in RES))
    lines.append(f"   O1 ({c3_['readable']} readable own parts of {c3_['measures']}): D at 1 mm {fmt(c3_['D']['1mm'])}, at "
                 f"2 mm {fmt(c3_['D']['2mm'])}; difference {fmt(c3_['dD'])} -> {verdicts['O1']}")
    lines.append(f"     described, whole measures (k = 0): D at 1 mm {fmt(c3_['whole']['D']['1mm'])}, at 2 mm "
                 f"{fmt(c3_['whole']['D']['2mm'])}")
    for key, title in (("C4", "1 mm"), ("C4_2mm", "2 mm, same construction (described)")):
        c = rep[key]
        lines.append(f"   {'D and N' if key == 'C4' else 'reference'} ({title}; Y {c['y']}, E {c['e']}, partners "
                     f"{', '.join(c['partners'])}): " + "; ".join(
                         f"{view} share {c[view]['share']:.3f}, top {N.TOP} {c[view]['D']:.2f}" for view in VIEWS)
                     + (f" -> D: {verdicts['D']}; N: {verdicts['N']}" if key == "C4" else ""))
        for view in VIEWS:
            for k, d in enumerate(c[view]["directions"]):
                lines.append(f"     {view} d{k + 1} ({d['variance']:.2f}): " + ", ".join(
                    f"{f} {N.fmt_r2(d['N'][f])}" for f in N.FAMILIES) + f"; plasma {N.fmt_r2(d['plasma'])} -> {d['name']}")
            for name, m in c[view].get("maps", {}).items():
                lines.append(f"     {name}: peak r {m['peak_r']:+.2f} at {tuple(m['peak'])}, threshold "
                             f"{m['threshold']:.2f}, {m['beyond']:.1%} of {c[view]['mask_voxels']} voxels beyond it")
    s144 = json.loads(Path(stage144).read_text())["C4"]
    lines.append("     stage 144's 2 mm reference (Y seed 42, E its 14-unit autoencoder, partners 1 and 2): " + "; ".join(
        f"{view} share {s144[view]['share']:.3f}, top {N.TOP} {s144[view]['D']:.2f}, first "
        f"{s144[view]['directions'][0]['name']}" for view in VIEWS))
    if described_path and Path(described_path).exists():
        d = json.loads(Path(described_path).read_text())
        for res, block in d.get("both_scans", {}).items():
            lines.append(f"   described, stage 154's both-scan gap at {res}: G with the target's view "
                         f"{fmt(block['same']['G'])}, with both views {fmt(block['both']['G'])}")
        for res, block in d.get("swapped", {}).items():
            import swap_tests as S

            cell = block["tests"]["strong+acq"]
            lines.append(f"   described, stage 148's swapped arm at {res} (strong + acquisition, 1,000 permutations): "
                         f"content shares T1 {block['shares']['T1']:.3f} / FLAIR {block['shares']['FLAIR']:.3f}; leak "
                         f"{block['leak']:.3f}; {len(S.associated(cell))} associated: "
                         + ", ".join(S.associated(cell)))
    if twonn_path and Path(twonn_path).exists():
        tw = json.loads(Path(twonn_path).read_text())
        rows = {k: v for k, v in tw.items() if isinstance(v, dict) and "twonn" in v}
        lines.append("   described, TwoNN (stage 109's estimator, no calibration): " + "; ".join(
            f"{k} {v['twonn']:.1f}" for k, v in sorted(rows.items())))
    if logs1 or logs2:
        for res, logs in (("1mm", logs1), ("2mm", logs2)):
            for seed, t in s131.training(logs).items():
                top = "no readout" if t["top1"] is None else f"step {t['step']}: top-1 {t['top1']:.3f}, @32 {t['top1_32']:.3f}"
                speed = "" if t["s_per_step"] is None else f"; {t['s_per_step']:.2f} s/step"
                lines.append(f"   described, training at {res}, seed {seed}: {'done' if t['done'] else 'NOT done'}; "
                             f"{top}{speed}")
    v = {"replicas": ok, "seeds": seeds, **verdicts}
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
    tables = ("anchors", "manifest", "demographics", "apoe", "plasma", "mmse")
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("maps", type=Path)
    for name in ("exports2", "exports1", "ae96", "ae_dir", "bank2", "bank1", "freesurfer") + tables:
        s.add_argument(f"--{name.replace('_', '-')}", dest=name, required=True)
    d = sub.add_parser("described")
    d.add_argument("out", type=Path)
    for name in ("exports2", "exports1", "ae_dir", "tables") + tables:
        d.add_argument(f"--{name.replace('_', '-')}", dest=name, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("anchors", type=Path)
    for name in ("stage131", "stage144"):
        r.add_argument(f"--{name}", required=True)
    for name in ("described", "twonn", "maps", "summary", "figures"):
        r.add_argument(f"--{name}")
    r.add_argument("--logs1", nargs="*", default=())
    r.add_argument("--logs2", nargs="*", default=())
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a.maps, a)
    elif a.cmd == "described":
        described(a.out, a)
    else:
        rules(a.score, a.anchors, a.stage131, a.stage144, a.described, a.twonn, a.maps, a.summary, a.figures,
              a.logs1, a.logs2)


if __name__ == "__main__":
    main()
