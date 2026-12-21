"""Stage 287 (rules in causal/stage287/NOTES.md, written 21 Dec 2026 before this code or any result): what R_stop's code
holds that ae512's does not, and where in the brain it sits. No training.

    python score287.py score OUT_DIR --adni DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV
        --demographics CSV --apoe CSV --plasma CSV --mmse CSV --tables146 DIR --tables173 DIR --ashs CSV   # cluster
    python score287.py rules --score score.json --sim sim.json [--maps maps.npz] [--out DIR]              # PC

score (cluster, CPU): stage 281's codes (stage 272's R_stop at its stops, stage 175's ae512, ae512's untrained twins,
the image's 64 components), stage 184's agreement through stage 222's seed_stability.py, G both ways (rule U), G's
directions (rule D), the top three directions of each code matched across seeds, the part of each the other code does
not predict, its checks (acquisition, image, twin, the other code's seeds joined), its correlations with FreeSurfer and
the clinical labels, and voxel-wise correlation maps over the bank's scans. Writes OUT_DIR/score.json and
OUT_DIR/maps.npz: aggregates only (no subject ID; maps over at least 431 people).

rules (PC): the gates, rule U, rule D, the reading and the described tables (rules.txt, rules.json), and the figures
(maps_R.png, maps_A.png, maps_pc1.png, spectrum.png, each with a CSV twin).

Run with PYTHONPATH=<stage287>:<stage222>:<stage281>:<stage260>:<stage251>:<stage187>:<stage208>:<stage90>:<stage root>:shim:.
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np

import core287 as C
import seed_stability as S

R_LABS = [f"Rstop_s{s}" for s in C.SEEDS]
A_LABS = [f"ae512_s{s}" for s in C.SEEDS]
TWINS = [f"ae512_s{s}@untrained" for s in C.SEEDS]  # adni_anchors.UNTRAINED
IMAGE = "image"
ARMS = {"R": R_LABS, "A": A_LABS}
JOINED = {"R": "Rstop_joined", "A": "ae512_joined"}
NAMES = {"R": "R_stop", "A": "ae512"}
STOPS = {42: 8000, 1: 16000, 2: 8000}  # stage 272's stopping points (gate T)
GATE_R, GATE_TOL = 0.968716, 0.002  # stage 272: R_stop's median top-20 kernel a over all people
MIN_HELD = 50
ONE_DIRECTION = 0.5  # matched |r| across seeds below this: "not one direction across seeds"
CHUNK = 64
ID_PATTERN = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")


def other(arm):
    return "A" if arm == "R" else "R"


def key(arm, v, d, kind):
    return f"{arm}_{C.VIEWS[v]}_d{d + 1}_{kind}"


# --- the scorer (cluster) ------------------------------------------------------------------------------------------


def load(a):
    import adni_anchors as A
    import score281 as P

    codes, floors = P.code_paths(a.adni)
    missing = sorted(str(p) for p in list(codes.values()) + list(floors.values()) if not p.exists())
    if missing:
        raise SystemExit(f"missing: {missing}")
    reps, ids = A.representations({k: str(p) for k, p in codes.items()}, {k: str(p) for k, p in floors.items()}, [],
                                  a.bank2)
    full = {lab: np.concatenate([r[3], r[4]], axis=1).astype(np.float64) for lab, r in reps.items()}
    for arm in ARMS:
        full[JOINED[arm]] = np.concatenate([full[lab] for lab in ARMS[arm]], axis=2)
    s272 = Path(a.adni) / "stage272" / "score.json"
    meta = {"subjects": {"train": int(len(ids[0])), "heldout": int(len(ids[1]))}, "steps": P.export_steps(codes),
            "units": {k: int(v.shape[2]) for k, v in full.items()},
            "stage272_stops": json.loads(s272.read_text())["stops"] if s272.exists() else None}
    return full, ids, meta


def plan_of():
    main = R_LABS + A_LABS
    plan = {p: [t for t in main if t != p] for p in main}
    plan.update({t: list(main) for t in TWINS + [IMAGE]})
    plan[JOINED["A"]] = list(R_LABS)
    plan[JOINED["R"]] = list(A_LABS)
    return plan


def agreement(ys, preds, train, new, counts):
    rows = np.arange(len(train) + len(new))
    out = {"a": {}, "G": {}}
    tabs = {("new", C.K, "kernel"): new, ("all", C.K, "kernel"): rows, ("new", C.K, "linear"): new,
            ("all", C.K, "linear"): rows, ("new", C.K_WIDE, "kernel"): new, ("all", C.K_WIDE, "kernel"): rows}
    means = {}
    for (where, k, ro), r in tabs.items():
        a = C.pair_a(ys, preds, r, k, ro)
        name = f"{where}_k{k}_{ro}"
        out["a"][name] = {f"{p}->{t}": v for (p, t), v in a.items()}
        means[name] = C.view_mean(a)
    for arm in ARMS:
        g, n_own, n_cross = C.g_point(means[f"new_k{C.K}_kernel"], ARMS[arm], ARMS[other(arm)])
        boots = C.g_boot(ys, preds, new, counts, ARMS[arm], ARMS[other(arm)], C.K)
        out["G"][arm] = dict(C.g_summary(g, boots), pairs=[n_own, n_cross])
        for name in means:
            if name != f"new_k{C.K}_kernel":
                out["G"][f"{arm}_{name}"] = C.g_point(means[name], ARMS[arm], ARMS[other(arm)])[0]
        wb = C.g_boot(ys, preds, new, counts, ARMS[arm], ARMS[other(arm)], C.K_WIDE)
        out["G"][f"{arm}_new_k{C.K_WIDE}_kernel_interval"] = [float(x) for x in np.percentile(wb, [2.5, 97.5])]
    own_all = [x for (p, t), x in means[f"all_k{C.K}_kernel"].items() if t in R_LABS and p in R_LABS]
    out["gate_r"] = {"median_a_all_R": float(np.median(own_all)), "reference": GATE_R}
    return out, means


def case_records(cases, preds, new):
    out = {}
    for (arm, t, v), c in cases.items():
        rec = {k: [float(x) for x in c[k]] for k in ("G", "eig", "r2_rep", "r2_other")}
        rec["trace_G"] = c["trace_G"]
        twin = [C.direction_r2(c, preds[(w, t)][v][C.MAIN][:, :C.K], new) for w in TWINS]
        rec["r2_twin"] = [float(x) for x in np.mean(twin, 0)]
        rec["r2_image"] = [float(x) for x in C.direction_r2(c, preds[(IMAGE, t)][v][C.MAIN][:, :C.K], new)]
        rec["r2_joined"] = [float(x) for x in C.direction_r2(c, preds[(JOINED[other(arm)], t)][v][C.MAIN][:, :C.K],
                                                             new)]
        out[f"{arm}|{t}|{v}"] = rec
    return out


def mapped(cases, records, tgts, new, acq_x, acq_rows, folds):
    """The top three directions of each code and view, matched across seeds: their consensus parts and whole scores
    (kept on the cluster for the maps and names) and their described checks."""
    scores, seed_cols, out = {}, {}, {}
    acq_folds = C.sub_folds(folds, acq_rows)
    acq_new = np.where(acq_rows >= new[0])[0]
    for arm in ARMS:
        out[arm] = {}
        for v in range(len(C.VIEWS)):
            cons = C.consensus(cases, arm, ARMS[arm], v, new)
            dirs = []
            for d in range(C.N_MAP):
                idx = {lab: cons["matches"][lab]["index"][d] for lab in ARMS[arm]}
                per = {f: [records[f"{arm}|{lab}|{v}"][f][idx[lab]] for lab in ARMS[arm]]
                       for f in ("G", "r2_rep", "r2_other", "r2_twin", "r2_image", "r2_joined")}
                part, whole = cons["part"][:, d], cons["whole"][:, d]
                acq = C.ridge_r2(acq_x, np.column_stack([part[acq_rows], whole[acq_rows]]), acq_folds, acq_new)
                dirs.append({"index": idx, "seed_r": {lab: cons["matches"][lab]["r"][d] for lab in ARMS[arm]},
                             "per_seed": per, "mean": {f: float(np.mean(x)) for f, x in per.items()},
                             "acq_r2_part": float(acq[0]), "acq_r2_whole": float(acq[1]),
                             "part_whole_r_new": float(np.corrcoef(part[new], whole[new])[0, 1])})
                scores[key(arm, v, d, "part")] = part
                scores[key(arm, v, d, "whole")] = whole
                for s, sp, sw in zip(C.SEEDS, cons["seed_parts"], cons["seed_whole"]):
                    seed_cols[f"{key(arm, v, d, 'part')}_s{s}"] = sp[:, d]
                    seed_cols[f"{key(arm, v, d, 'whole')}_s{s}"] = sw[:, d]
            out[arm][C.VIEWS[v]] = dirs
        # the T1 and FLAIR directions' agreement: T1's consensus scores matched to FLAIR's on the new people (the
        # rule); the same for the parts (described)
        for kind, name in (("whole", "cross_view"), ("part", "cross_view_part")):
            t1 = np.column_stack([scores[key(arm, 0, d, kind)] for d in range(C.N_MAP)])
            fl = np.column_stack([scores[key(arm, 1, d, kind)] for d in range(C.N_MAP)])
            j, sg, ar = C.match(t1, fl, new)
            out[arm][name] = {"flair_index": [int(x) for x in j], "r": [float(x) for x in ar]}
    for v in range(len(C.VIEWS)):
        scores[f"R_{C.VIEWS[v]}_pc1"] = C.pc1_consensus(tgts, R_LABS, v, new)
        ref = tgts[R_LABS[0]][v][:, 0]
        for s, lab in zip(C.SEEDS, R_LABS):
            x = tgts[lab][v][:, 0]
            seed_cols[f"R_{C.VIEWS[v]}_pc1_s{s}"] = C.zscore(x) * np.sign(np.corrcoef(ref[new], x[new])[0, 1])
    return scores, seed_cols, out


def freesurfer_targets(a, ids):
    import adni_anchors as A
    import own_parts as O
    import shared_measures as SM
    import width as W

    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    n_train = len(ids[0])
    rows = np.concatenate([rows_tr, n_train + rows_he])
    all_ids = np.concatenate(ids).astype(str)
    whole = np.vstack(O.own(x_tr, x_he, 0)[:2])
    own = np.vstack(O.own(x_tr, x_he, W.RULE_K)[:2])
    icv = np.log(np.array([raw[s][0] for s in all_ids[rows]], dtype=np.float64))
    readable = SM.names_of()
    return {"rows": rows, "names": list(names), "whole": whole, "own": own, "log_icv": icv, "readable": readable}


def label_correlations(scores, ids, a, n_train):
    """r of every score column with every FreeSurfer measure (whole, own part), log ICV and every clinical label with at
    least MIN_HELD held-out people: on the held-out people and on all people with the label."""
    import score281 as P

    cols = sorted(scores)
    u = np.column_stack([scores[c] for c in cols])
    out = {"columns": cols, "labels": [], "family": [], "n_held": [], "n_all": [], "r_held": [], "r_all": []}

    def add(name, fam, rows, y):
        held = rows >= n_train
        if held.sum() < MIN_HELD or np.std(y[held]) == 0:
            return
        for sel, tag in ((held, "r_held"), (np.ones(len(rows), bool), "r_all")):
            uu, yy = u[rows[sel]], y[sel]
            r = C.corr_matrix(uu, yy[:, None])[:, 0]
            out[tag].append([float(x) for x in r])
        out["labels"].append(name)
        out["family"].append(fam)
        out["n_held"].append(int(held.sum()))
        out["n_all"].append(int(len(rows)))

    fs = freesurfer_targets(a, ids)
    for j, n in enumerate(fs["names"]):
        add(n, "FreeSurfer whole", fs["rows"], fs["whole"][:, j])
        add(n, "FreeSurfer own part", fs["rows"], fs["own"][:, j])
    add("log ICV", "FreeSurfer whole", fs["rows"], fs["log_icv"])
    out["readable_names"] = {n: fs["readable"].get(n, n) for n in fs["names"]}
    all_ids = np.concatenate(ids).astype(str)
    values, family, _, counts = P.clinical_labels(a, all_ids, list(ids[0].astype(str)))
    for t in sorted(family):
        rows = np.array([i for i, s in enumerate(all_ids) if t in values[s]], dtype=int)
        add(t, family[t], rows, np.array([values[all_ids[i]][t] for i in rows], dtype=np.float64))
    out["clinical_counts"] = counts
    return out


def maps(bank, scores, seed_cols, ids, n_train, out_dir):
    """Voxel-wise r of each score column with each view's scans (residual.standard within the bank's population mask,
    as stage 187's image components), over all people and over the new people; summaries; maps.npz."""
    import residual

    sample = np.asarray(np.load(f"{bank}/train_flair.npy", mmap_mode="r")[:200], dtype=np.float32)
    mask = (sample != 0).mean(0) >= 0.5
    n_vox = int(mask.sum())
    all_ids = np.concatenate(ids).astype(str)
    arrays, summary = {"mask": mask}, {"voxels": n_vox}
    for v, view in enumerate(C.VIEWS):
        main = sorted(c for c in scores if f"_{view}_" in c)
        new_cols = [c for c in main if c.endswith("_part") or c.endswith("_pc1")]
        seeds = sorted(c for c in seed_cols if f"_{view}_" in c)
        cols = main + seeds
        u = np.column_stack([scores[c] if c in scores else seed_cols[c] for c in cols])
        u_new = np.column_stack([scores[c] for c in new_cols])
        acc, acc_new = C.MapAccumulator(n_vox, len(cols)), C.MapAccumulator(n_vox, len(new_cols))
        start = 0
        for split in ("train", "val", "test"):
            images = np.load(f"{bank}/{split}_{view.lower()}.npy", mmap_mode="r")
            split_ids = np.asarray(np.load(f"{bank}/{split}_ids.npy", allow_pickle=True)).astype(str)
            if not np.array_equal(split_ids, all_ids[start:start + len(split_ids)]):
                raise SystemExit(f"the bank's {split} people differ from the codes'")
            for i in range(0, len(images), CHUNK):
                x = np.stack([residual.standard(np.asarray(images[j], dtype=np.float32), mask)
                              for j in range(i, min(i + CHUNK, len(images)))])
                rows = np.arange(start + i, start + i + len(x))
                acc.add(x, u[rows])
                sel = rows >= n_train
                if sel.any():
                    acc_new.add(x[sel], u_new[rows[sel]])
            start += len(images)
        if start != len(all_ids):
            raise SystemExit("the bank's people do not cover the codes'")
        r_all, r_new = acc.r(), acc_new.r()
        vols = {c: C.to_volume(r_all[i], mask) for i, c in enumerate(cols)}
        vols_new = {c: C.to_volume(r_new[i], mask) for i, c in enumerate(new_cols)}
        arrays[f"mean_{view}"] = C.to_volume(acc.mean(), mask).astype(np.float16)
        for c in main:
            arrays[f"{c}_all"] = vols[c].astype(np.float16)
            es, shell = C.edge_share(vols[c], mask)
            rec = {"peaks": C.peaks(vols[c], mask), "edge_share": es, "shell_share": shell,
                   "spread": C.spread(vols[c], mask), "max_abs_r": float(np.abs(vols[c][mask]).max())}
            if c in vols_new:
                arrays[f"{c}_new"] = vols_new[c].astype(np.float16)
                rec["all_vs_new_r"] = C.spatial_r(vols[c], vols_new[c], mask)
                rec["new_max_abs_r"] = float(np.abs(vols_new[c][mask]).max())
            if all(f"{c}_s{s}" in vols for s in C.SEEDS):
                per = [vols[f"{c}_s{s}"] for s in C.SEEDS]
                rec["seed_spatial_r"] = [C.spatial_r(per[i], per[j], mask) for i, j in ((0, 1), (0, 2), (1, 2))]
            summary[c] = rec
        print(f"maps {view}: {len(cols)} columns over {acc.n} people ({acc_new.n} new)", flush=True)
    np.savez_compressed(Path(out_dir) / "maps.npz", **arrays)
    return summary


def score(out_dir, a):
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    full, ids, meta = load(a)
    n_train, n = len(ids[0]), len(ids[0]) + len(ids[1])
    train, new = np.arange(n_train), np.arange(n_train, n)
    folds = S.fold_list(n)
    counts = S.counts_of(len(new), C.BOOT, C.BOOT_SEED)
    out = dict(meta)
    print(f"codes {sorted(full)}; {meta['subjects']}; steps {meta['steps']}", flush=True)
    tgts = C.targets({lab: full[lab] for lab in R_LABS + A_LABS}, train, C.K_WIDE)
    ys, preds = C.cross_fits(full, plan_of(), tgts, folds, S.READOUTS, log=lambda m: print(m, flush=True))
    agr, _ = agreement(ys, preds, train, new, counts)
    out.update(agr)
    print(f"G: R {out['G']['R']}, A {out['G']['A']}; gate R {out['gate_r']}; {time.time() - t0:.0f} s", flush=True)
    cases = C.all_directions(ys, preds, ARMS, train, new, C.K)
    out["cases"] = case_records(cases, preds, new)
    import swap_tests as SW

    all_ids = np.concatenate(ids).astype(str)
    acq = SW.acquisition_table(a.manifest, a.anchors, all_ids)
    acq_rows = np.array([i for i, s in enumerate(all_ids) if s in acq], dtype=int)
    acq_x = np.array([acq[all_ids[i]] for i in acq_rows], dtype=np.float64)
    out["acquisition"] = {"people": int(len(acq_rows)), "new": int((acq_rows >= n_train).sum()),
                          "columns": int(acq_x.shape[1])}
    scores, seed_cols, out["mapped"] = mapped(cases, out["cases"], tgts, new, acq_x, acq_rows, folds)
    Path(out_dir / "score.json").write_text(json.dumps(out, indent=1))
    print(f"directions mapped; {time.time() - t0:.0f} s", flush=True)
    out["names"] = label_correlations(scores, ids, a, n_train)
    Path(out_dir / "score.json").write_text(json.dumps(out, indent=1))
    print(f"labels: {len(out['names']['labels'])}; {time.time() - t0:.0f} s", flush=True)
    out["maps"] = maps(a.bank2, scores, seed_cols, ids, n_train, out_dir)
    out["seconds"] = round(time.time() - t0, 1)
    Path(out_dir / "score.json").write_text(json.dumps(out, indent=1))
    print(f"SCORE {out_dir / 'score.json'}", flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def fmt(x, d=3, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("0.", ".", 1) if not sign else s.replace("+0.", "+.", 1).replace("-0.", "−.", 1)


def gate_r(sc):
    got = sc["gate_r"]["median_a_all_R"]
    return abs(got - GATE_R) <= GATE_TOL, got


def gate_t(sc):
    steps = sc.get("steps", {})
    ok_steps = all(steps.get(f"Rstop_s{s}") == STOPS[s] for s in C.SEEDS)
    ok_people = sc["subjects"] == {"train": 1121, "heldout": 431}
    ok_codes = all(lab in sc["units"] for lab in R_LABS + A_LABS)
    stops = sc.get("stage272_stops")
    ok_272 = stops is None or all(int(stops[str(s)]) == STOPS[s] for s in C.SEEDS)
    return ok_steps and ok_people and ok_codes and ok_272, {"steps": steps, "people": sc["subjects"]}


def gate_s(path):
    text = Path(path).read_text(errors="ignore")
    return not ID_PATTERN.search(text)


def gate_n(sim):
    return all(k in sim for k in ("m", "theta")) and bool(sim.get("P", {}).get("passes"))


def case_counts(sc, arm, theta):
    return [C.count(c["G"], theta) for k, c in sc["cases"].items() if k.startswith(arm + "|")]


def top_names(sc, column, n=6, family=None, where="r_held"):
    nm = sc["names"]
    j = nm["columns"].index(column)
    readable = nm.get("readable_names", {})
    rows = [(abs(r[j]), r[j], lab, fam, nh) for r, lab, fam, nh in zip(nm[where], nm["labels"], nm["family"],
                                                                        nm["n_held"])
            if family is None or fam in family]
    rows.sort(reverse=True)
    return [{"label": lab, "name": readable.get(lab, lab), "family": fam, "r": float(r), "n_held": nh}
            for _, r, lab, fam, nh in rows[:n]]


def reading_u(word, arm):
    me, them = NAMES[arm], NAMES[other(arm)]
    return {"holds": f"Yes: {me} holds content {them} does not predict",
            "no difference": f"No difference beyond seed noise: {them} predicts {me}'s top 20 as well as {me}'s own "
                             f"seeds do",
            "other predicts better": f"{them} predicts {me}'s top 20 better than {me}'s own seeds do",
            "unresolved": "Unresolved"}[word]


def reading_d(n, arm):
    me, them = NAMES[arm], NAMES[other(arm)]
    if n >= 1:
        return f"{me} holds {n:g} direction(s) {them} does not predict"
    return "No single direction beyond noise"


def rules(score_path, sim_path, maps_path=None, out_dir=None):
    sc = json.loads(Path(score_path).read_text())
    sim = json.loads(Path(sim_path).read_text())
    out_dir = Path(out_dir or Path(score_path).parent)
    m, theta = sim["m"], sim["theta"]
    gates = {"R": gate_r(sc), "T": gate_t(sc), "N": (gate_n(sim), {"m": m, "theta": theta}), "S": (gate_s(score_path),
                                                                                                  None)}
    res = {"gates": {k: {"passes": bool(v[0]), "value": v[1]} for k, v in gates.items()}, "m": m, "theta": theta}
    lines = ["== Stage 287: what R_stop's code holds that ae512's does not, and where (rules in NOTES.md)", ""]
    lines.append("Gates: " + "; ".join(f"{k} {'passes' if v['passes'] else 'FAILS'}" for k, v in res["gates"].items())
                 + f" (R: median top-20 a {fmt(gates['R'][1], 6)} against {GATE_R})")
    if not all(v["passes"] for v in res["gates"].values()):
        lines.append("A gate fails: nothing is read.")
        finish(lines, res, out_dir)
        return res
    lines.append(f"m = {fmt(m, 4)}, θ = {fmt(theta, 4)} (null check N)")
    lines.append("")
    for arm in ("R", "A"):
        g = sc["G"][arm]
        word = C.rule_u(g["G"], g["lo"], g["hi"], m)
        cc = case_counts(sc, arm, theta)
        n = C.n_of(cc)
        res[f"U_{arm}"] = {"G": g, "word": word, "reading": reading_u(word, arm)}
        res[f"D_{arm}"] = {"counts": cc, "n": n, "reading": reading_d(n, arm)}
        lines.append(f"Rule U, G_{arm} = {fmt(g['G'], 4, True)} [{fmt(g['lo'], 4, True)}, {fmt(g['hi'], 4, True)}] "
                     f"({g['pairs'][0]} own pairs, {g['pairs'][1]} cross pairs): {word}. {reading_u(word, arm)}.")
        lines.append(f"Rule D, n_{'C' if arm == 'R' else 'A'} = {n:g} (counts per seed and view {cc}): "
                     f"{reading_d(n, arm)}.")
    lines += ["", "Described:"]
    for arm in ("R", "A"):
        gg = sc["G"]
        lines.append(f"  G_{arm}: all people {fmt(gg[f'{arm}_all_k{C.K}_kernel'], 4, True)}; linear readout (new) "
                     f"{fmt(gg[f'{arm}_new_k{C.K}_linear'], 4, True)}; top 64 (new) "
                     f"{fmt(gg[f'{arm}_new_k{C.K_WIDE}_kernel'], 4, True)} "
                     f"[{', '.join(fmt(x, 4, True) for x in gg[f'{arm}_new_k{C.K_WIDE}_kernel_interval'])}]")
    a_new = sc["a"][f"new_k{C.K}_kernel"]
    for arm in ("R", "A"):
        own = [np.mean(v) for k, v in a_new.items() if k.split("->")[1] in ARMS[arm] and k.split("->")[0] in ARMS[arm]]
        cross = [np.mean(v) for k, v in a_new.items()
                 if k.split("->")[1] in ARMS[arm] and k.split("->")[0] in ARMS[other(arm)]]
        lines.append(f"  a_new of {NAMES[arm]}'s top 20: from its own seeds {fmt(np.median(own))} "
                     f"({fmt(min(own))}–{fmt(max(own))}); from {NAMES[other(arm)]} {fmt(np.median(cross))} "
                     f"({fmt(min(cross))}–{fmt(max(cross))})")
    res["mapped"] = described_directions(sc, theta, lines)
    finish(lines, res, out_dir)
    if maps_path is not None and Path(maps_path).exists():
        figures(sc, np.load(maps_path), theta, out_dir)
    spectrum_figure(sc, theta, out_dir)
    return res


def described_directions(sc, theta, lines):
    out = {}
    for arm in ("R", "A"):
        lines += ["", f"{NAMES[arm]}'s top three directions per view (matched across seeds; the part "
                      f"{NAMES[other(arm)]} does not predict is mapped):"]
        for view in C.VIEWS:
            for d, rec in enumerate(sc["mapped"][arm][view]):
                col = f"{arm}_{view}_d{d + 1}_part"
                mp = sc.get("maps", {}).get(col, {})
                counted = sum(g >= theta for g in rec["per_seed"]["G"])
                mean = rec["mean"]
                names = top_names(sc, col, n=10) if "names" in sc else []
                one = min(rec["seed_r"].values()) >= ONE_DIRECTION
                o = {"counted_seeds": int(counted), "mean": mean, "seed_r": rec["seed_r"], "names": names,
                     "one_direction": bool(one),
                     "acq_r2_part": rec["acq_r2_part"], "map": {k: mp.get(k) for k in (
                         "edge_share", "shell_share", "spread", "all_vs_new_r", "seed_spatial_r", "max_abs_r")},
                     "peaks": mp.get("peaks", [])[:3]}
                out[col] = o
                peak = mp.get("peaks", [[None, None, None]])[0] if mp.get("peaks") else None
                lines.append(
                    f"  {view} d{d + 1}: G_k {fmt(mean['G'], 3, True)} (R² from its own seeds {fmt(mean['r2_rep'])}, "
                    f"from {NAMES[other(arm)]} {fmt(mean['r2_other'])}; joined {fmt(mean['r2_joined'])}, twin "
                    f"{fmt(mean['r2_twin'])}, image {fmt(mean['r2_image'])}); counted in {counted} of 3 seeds; seeds "
                    f"match |r| {', '.join(fmt(x) for x in rec['seed_r'].values())}"
                    f"{'' if one else ' (not one direction across seeds)'}; acquisition R² "
                    f"{fmt(rec['acq_r2_part'])}")
                if mp:
                    lines.append(
                        f"     map: peak r {fmt(peak[2], 3, True) if peak else '–'} at MNI "
                        f"{tuple(round(x) for x in peak[1]) if peak else '–'}; edge share {fmt(mp['edge_share'])} "
                        f"(shell {fmt(mp['shell_share'])}); spread {fmt(mp['spread'])}; all vs new "
                        f"{fmt(mp.get('all_vs_new_r'))}; seeds' maps r "
                        f"{', '.join(fmt(x) for x in mp.get('seed_spatial_r', []))}")
                if names:
                    lines.append("     names (held out): " + "; ".join(
                        f"{x['name']} ({x['family']}) {fmt(x['r'], 2, True)}" for x in names))
        cv, cvp = sc["mapped"][arm]["cross_view"], sc["mapped"][arm]["cross_view_part"]
        lines.append(f"  T1–FLAIR agreement of the three directions (matched |r| of the consensus scores, new people): "
                     f"{', '.join(fmt(x) for x in cv['r'])}; of the parts: {', '.join(fmt(x) for x in cvp['r'])}")
    return out


def finish(lines, res, out_dir):
    (Path(out_dir) / "rules.txt").write_text("\n".join(lines) + "\n")
    (Path(out_dir) / "rules.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))


# --- figures (PC) --------------------------------------------------------------------------------------------------

BLUE, RED, GREY = "#257de0", "#ec4647", "#efefef"  # the dataviz palette's diverging pair and neutral midpoint
INK, MUTED = "#1f1f1f", "#6b6b6b"
R_SHOWN = 0.1  # the outline on the maps: |r| at about four times one voxel's chance SD over 1,552 people
VMAX_MAP, FADE, ALPHA_MAX = 0.3, 0.06, 0.85  # one colour scale for every map; colour fades out below FADE


def num(x, d=2, sign=True):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("0.", ".", 1).replace("-", "−")


def mni_text(t):
    return "(" + ", ".join(f"{int(round(x))}".replace("-", "−") for x in t) + ")"


def map_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    stops = [(-0.3, "#0b3d7a"), (-0.1, BLUE), (-0.05, "#9fc4ef"), (0.0, GREY), (0.05, "#f2a3a4"), (0.1, RED),
             (0.3, "#8c1112")]  # saturated from |r| = .1, so colour at the outline reads on the grey scan
    return LinearSegmentedColormap.from_list("div287", [((v + VMAX_MAP) / (2 * VMAX_MAP), c) for v, c in stops])


def crop_box(mask):
    ext = [np.where(mask.any(axis=tuple(a for a in range(3) if a != ax)))[0] for ax in range(3)]
    return [slice(max(int(e[0]) - 2, 0), min(int(e[-1]) + 3, mask.shape[i])) for i, e in enumerate(ext)]


def plane(vol, box, axis, idx):
    sl = list(box)
    sl[axis] = idx
    return vol[tuple(sl)].T  # sagittal and coronal: rows z; axial: rows y (shown with origin lower)


def overlay(r, cmap):
    rr = np.nan_to_num(r)
    c = cmap((np.clip(rr, -VMAX_MAP, VMAX_MAP) + VMAX_MAP) / (2 * VMAX_MAP))
    c[..., 3] = np.where(np.isfinite(r), ALPHA_MAX * np.clip((np.abs(rr) - FADE) / (R_SHOWN - FADE), 0, 1), 0)
    return c


def map_panel(ax, under, lims, vol, box, axis, idx, peak_ij, cmap):
    lo, hi = lims
    ax.imshow(plane(under, box, axis, idx), cmap="gray", origin="lower", vmin=lo - 0.15 * (hi - lo),
              vmax=hi + 0.25 * (hi - lo), interpolation="bilinear")
    r = plane(vol, box, axis, idx)
    ax.imshow(overlay(r, cmap), origin="lower", interpolation="nearest")
    rr = np.nan_to_num(np.abs(r))
    if (rr >= R_SHOWN).any() and min(rr.shape) > 1:
        ax.contour(rr, levels=[R_SHOWN], colors="#333333", linewidths=0.7)
    ax.plot(*peak_ij, marker="o", ms=24, mfc="none", mec="white", mew=2.0)
    ax.plot(*peak_ij, marker="o", ms=24, mfc="none", mec=INK, mew=0.9)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def z_names(sc, col, n=2):
    """Post hoc (21 Dec, after the results; NOTES.md): the labels with the largest |z| = |r| sqrt(n - 3) on the held-out
    people, so a label measured on few people cannot top the list by chance; * marks |z| beyond the Sidak 95% bound
    for the largest of all labels."""
    from scipy.stats import norm

    nm = sc["names"]
    j = nm["columns"].index(col)
    readable = nm.get("readable_names", {})
    bound = norm.ppf(1 - 0.05 / (2 * len(nm["labels"])))
    rows = sorted(((abs(r[j]) * np.sqrt(nh - 3), r[j], lab, nh) for r, lab, nh in zip(nm["r_held"], nm["labels"],
                                                                                        nm["n_held"])), reverse=True)
    return [(readable.get(lab, lab), r, z, nh, z >= bound) for z, r, lab, nh in rows[:n]], bound


MAP_LEGEND = ("Each panel: the correlation (r) between that content and the scan at each voxel, across all 1,552 people, "
              "drawn on the average scan. Blue: the scan is darker where the content is higher; red: brighter.\n"
              f"Colour fades out towards zero; the thin outline marks |r| ≥ {num(R_SHOWN, 1, False)} (about four times "
              "chance). The ring marks the strongest voxel, and the three slices pass through it:\nside view (front of "
              "the head on the right), front view and top view (left hemisphere on the left).")


class MapFigure:
    """Stage 287's maps (post hoc layout, 21 Dec, at the user's request after the results; NOTES.md): rows of T1 and
    FLAIR maps, three slices each at one height, cropped to the brain, one colour scale for every map."""

    def __init__(self, sc, mp, n_rows, height):
        import matplotlib.pyplot as plt

        self.plt, self.sc, self.mp = plt, sc, mp
        self.mask = mp["mask"].astype(bool)
        self.box = crop_box(self.mask)
        nx, ny, nz = (b.stop - b.start for b in self.box)
        widths = [ny / nz, nx / nz, nx / ny]  # sagittal, coronal, axial at one height
        self.cmap = map_cmap()
        self.under, self.lims = {}, {}
        for view in C.VIEWS:
            u = np.where(self.mask, mp[f"mean_{view}"].astype(np.float32), np.nan)
            self.under[view], self.lims[view] = u, tuple(np.nanpercentile(u, [1, 99]))
        self.h = height
        self.fig = plt.figure(figsize=(16, height))
        self.gs = self.fig.add_gridspec(n_rows, 7, width_ratios=widths + [0.16] + widths, hspace=0.42, wspace=0.03,
                                        left=0.01, right=0.925, top=1 - 2.55 / height, bottom=0.2 / height)
        self.peaks = []

    def row(self, row, cols, labels):
        for v, view in enumerate(C.VIEWS):
            col = cols[v]
            vol = np.where(self.mask, self.mp[f"{col}_all"].astype(np.float32), np.nan)
            (i, j, k), where, pr = self.sc["maps"][col]["peaks"][0]
            self.peaks.append((col, (i, j, k), where, pr))
            b = self.box
            axes = [self.fig.add_subplot(self.gs[row, 4 * v + c]) for c in range(3)]
            args = (self.under[view], self.lims[view], vol, b)
            map_panel(axes[0], *args, 0, i, (j - b[1].start, k - b[2].start), self.cmap)
            map_panel(axes[1], *args, 1, j, (i - b[0].start, k - b[2].start), self.cmap)
            map_panel(axes[2], *args, 2, k, (i - b[0].start, j - b[1].start), self.cmap)
            title, note = labels[v]
            pos = axes[0].get_position()
            self.fig.text(pos.x0, pos.y1 + 0.36 / self.h, title, fontsize=12.5, color=INK, fontweight="bold",
                          va="bottom")
            self.fig.text(pos.x0, pos.y1 + 0.10 / self.h, f"{note}strongest r {num(pr)} at MNI {mni_text(where)}",
                          fontsize=10.5, color=MUTED, va="bottom")

    def finish(self, title, headline, path):
        from matplotlib.ticker import FuncFormatter

        fig, h = self.fig, self.h
        fig.text(0.01, 1 - 0.18 / h, title, fontsize=16, color=INK, fontweight="bold", va="top")
        fig.text(0.01, 1 - 0.62 / h, headline, fontsize=12, color=INK, va="top")
        fig.text(0.01, 1 - 0.98 / h, MAP_LEGEND, fontsize=10, color=MUTED, va="top", linespacing=1.5)
        hh = min(0.5, 4.5 / h)
        top, bottom = 1 - 2.55 / h, 0.2 / h
        cax = fig.add_axes([0.945, (top + bottom) / 2 - hh / 2, 0.011, hh])
        sm = self.plt.cm.ScalarMappable(cmap=self.cmap, norm=self.plt.Normalize(-VMAX_MAP, VMAX_MAP))
        cb = fig.colorbar(sm, cax=cax, extend="both", ticks=[-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3])
        cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if abs(x) < 1e-9 else num(x, 1)))
        cb.ax.tick_params(colors=MUTED, labelsize=9)
        cb.outline.set_visible(False)
        for y in (R_SHOWN, -R_SHOWN):
            cb.ax.axhline(y, color="#333333", lw=0.9)
        cb.ax.set_title("r", color=MUTED, fontsize=10)
        fig.savefig(path, dpi=130)
        self.plt.close(fig)


def figures(sc, mp, theta, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    pc1 = max(abs(sc["maps"][f"R_{v}_pc1"]["peaks"][0][2]) for v in C.VIEWS)
    rows_csv = []
    for arm in ("R", "A"):
        f = MapFigure(sc, mp, C.N_MAP, 13.0)
        for d in range(C.N_MAP):
            labels = []
            for view in C.VIEWS:
                rec = sc["mapped"][arm][view][d]
                one = min(rec["seed_r"].values()) >= ONE_DIRECTION
                labels.append((f"{view} code, direction {d + 1}",
                               f"lead {num(rec['mean']['G'])}{'' if one else ' (seeds disagree)'};  "))
            f.row(d, [f"{arm}_{view}_d{d + 1}_part" for view in C.VIEWS], labels)
        strongest = [abs(p[3]) for p in f.peaks]
        f.finish(f"Where the part of {NAMES[arm]}'s code that {NAMES[other(arm)]} cannot predict shows in the scans",
                 f"Strongest correlation per map: {num(min(strongest), 2, False)} to {num(max(strongest), 2, False)}  "
                 f"(for comparison, R_stop's first principal component reaches {num(pc1, 2, False)})",
                 Path(out_dir) / f"maps_{arm}.png")
    f = MapFigure(sc, mp, 1, 5.5)
    f.row(0, [f"R_{view}_pc1" for view in C.VIEWS], [(f"{view} code", "") for view in C.VIEWS])
    f.finish("For comparison: where R_stop's first principal component shows in the scans",
             "The content R_stop's code varies with most (consensus of its three seeds)", Path(out_dir) / "maps_pc1.png")
    for arm, d_list in (("R", range(C.N_MAP)), ("A", range(C.N_MAP)), ("R_pc1", [None])):
        for view in C.VIEWS:
            for d in d_list:
                col = f"R_{view}_pc1" if d is None else f"{arm}_{view}_d{d + 1}_part"
                for rank, p in enumerate(sc["maps"][col]["peaks"]):
                    rows_csv.append([arm, view, 0 if d is None else d + 1, rank + 1, *p[0],
                                     *[round(x, 1) for x in p[1]], round(p[2], 4)])
    with open(Path(out_dir) / "maps_peaks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["code", "view", "direction", "rank", "i", "j", "k", "mni_x", "mni_y", "mni_z", "r"])
        w.writerows(rows_csv)


def spectrum_figure(sc, theta, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    rows_csv = []
    for ax, arm in zip(axes, ("R", "A")):
        for key_, c in sc["cases"].items():
            a_, t, v = key_.split("|")
            if a_ != arm:
                continue
            g = np.array(c["G"])
            ax.plot(np.arange(1, len(g) + 1), g, marker="o", ms=3, lw=1.2,
                    color=BLUE if int(v) == 0 else RED, alpha=0.75)
            rows_csv += [[arm, t, C.VIEWS[int(v)], k + 1, x] for k, x in enumerate(g)]
        ax.axhline(theta, color=INK, lw=1, ls="--")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.text(len(g), theta, f" θ {fmt(theta, 3)}", va="bottom", ha="right", color=INK, fontsize=9)
        ax.set_title(f"{NAMES[arm]}'s 20 directions per seed and view", loc="left", fontsize=10)
        ax.set_xlabel("direction (in the training people's order)")
        ax.set_xticks([1, 5, 10, 15, 20])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("G_k on the 431 new people")
    fig.suptitle("How much better a code's own other seeds predict each of its directions than the other code does",
                 x=0.01, ha="left", fontsize=11)
    axes[1].plot([], [], color=BLUE, label="T1 code")
    axes[1].plot([], [], color=RED, label="FLAIR code")
    axes[1].legend(frameon=False, loc="upper right")
    fig.savefig(Path(out_dir) / "spectrum.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    with open(Path(out_dir) / "spectrum.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["code", "seed", "view", "direction", "G_k"])
        w.writerows(rows_csv)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out_dir")
    for flag in ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma",
                 "--mmse", "--tables146", "--tables173", "--ashs"):
        s.add_argument(flag, required=True)
    r = sub.add_parser("rules")
    r.add_argument("--score", required=True)
    r.add_argument("--sim", required=True)
    r.add_argument("--maps")
    r.add_argument("--out")
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out_dir, a)
    else:
        rules(a.score, a.sim, a.maps, a.out)


if __name__ == "__main__":
    main()
