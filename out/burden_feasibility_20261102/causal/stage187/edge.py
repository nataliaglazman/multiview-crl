"""Stage 186 (rules in causal/stage186/NOTES.md, written 11 Dec about 13:15; amendments A1 13:18 and A2 13:20, before any
of this stage's D): is stage 185's contrastive deficit at the box edge (rule E) or where TailCode's tails cannot look
(rule E2)? Per-measure D from stage 185's pipeline, against exposures from SPM's atlas (`edge_map.py`, on the PC).

    python edge.py score OUT.json --exposure JSON --labels NPZ --exports20 DIR --exports150 DIR --ae-dir157 DIR
        --ae-wide DIR --bank2 DIR --anchors CSV --freesurfer CSV --manifest CSV                 # cluster, CPU
    python edge.py rules SCORE.json --s185 JSON [--summary TXT]                                 # PC

Everything written is an aggregate over subjects (per-measure R2 and D, a cell occupancy map's summary). Run from the
repo root with PYTHONPATH=<stage186>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import code_to_code as T
import recross as RC
import width as W

VIEWS = ("T1", "FLAIR")
SEED = 181
EXPOSED, UNEXPOSED, MIN_GROUP = 0.05, 0.01, 10
OCCUPANCY, CELL, SAMPLE = 0.9, 4, 300  # warm.py's interior_cells
REPLICA = 0.002
FOSSA = ("CerebellumCortex", "CerebellumWM", "Brainstem", "FourthVentricle")


def summary(point, samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def interior_voxels(train_flair, occupancy=OCCUPANCY, cell=CELL, sample=SAMPLE):
    """warm.interior_cells as a voxel map: the cells (cell^3 voxels) whose mean brain occupancy over the first
    ``sample`` training subjects (FLAIR != 0) reaches ``occupancy``, each cell's verdict repeated over its voxels."""
    x = np.asarray(np.load(train_flair, mmap_mode="r")[:sample]) != 0
    occ = x.mean(0)
    n = occ.shape[0] // cell
    cells = occ[: n * cell, : n * cell, : n * cell].reshape(n, cell, n, cell, n, cell).mean((1, 3, 5))
    keep = cells >= occupancy
    return np.repeat(np.repeat(np.repeat(keep, cell, 0), cell, 1), cell, 2), cells


def pooling_exposure(exposure, labels, interior):
    """Per placed measure: the share of its structure's voxels outside the interior cells."""
    out = {}
    for code, m in exposure["measures"].items():
        mask = np.isin(labels, m["ids"])
        out[code] = float(1.0 - interior[mask].mean()) if mask.any() else None
    return out


def groups_of(names, readable, values, kind):
    """Masks over measures: box exposure (rule E) or pooling-exposure thirds (rule E2), among readable placed ones."""
    v = np.array([np.nan if values.get(n) is None else values[n] for n in names], dtype=float)
    ok = readable & np.isfinite(v)
    if kind == "box":
        return {"exposed": ok & (v >= EXPOSED), "unexposed": ok & (v < UNEXPOSED)}
    if ok.sum() < 3:
        return {"top": np.zeros_like(ok), "bottom": np.zeros_like(ok)}
    lo, hi = np.nanpercentile(v[ok], [100 / 3, 200 / 3])
    return {"top": ok & (v >= hi), "bottom": ok & (v <= lo)}


def group_stats(d, ds, groups, a, b):
    out = {g: ({"n": int(m.sum()), **summary(d[m].mean(), ds[:, m].mean(1))} if m.sum() else {"n": 0})
           for g, m in groups.items()}
    if groups[a].sum() and groups[b].sum():
        out["difference"] = summary(d[groups[a]].mean() - d[groups[b]].mean(),
                                    ds[:, groups[a]].mean(1) - ds[:, groups[b]].mean(1))
    return out


def per_key(r2, boot, names, box, pool, fossa_codes):
    from scipy.stats import spearmanr

    readable = np.maximum(r2["image"]["T1"]["kernel"], r2["image"]["FLAIR"]["kernel"]) >= W.READABLE
    g_box, g_pool = groups_of(names, readable, box, "box"), groups_of(names, readable, pool, "pool")
    fossa = readable & np.array([n in fossa_codes for n in names])
    placed = readable & np.array([pool.get(n) is not None for n in names])
    out = {"readable": int(readable.sum()), "placed": int(placed.sum()), "fossa": [n for n, f in zip(names, fossa) if f],
           "E": {}, "E2": {}, "fossa_vs_rest": {}, "spearman_pool": {}, "d": {}}
    for w in W.WIDTHS:
        pa, sa = W.per_measure(r2, boot, W.labels("ae", w))
        pc, sc = W.per_measure(r2, boot, W.labels("c", w))
        d, ds = pa - pc, sa - sc
        out["d"][str(w)] = {n: float(x) for n, x, r in zip(names, d, readable) if r}
        out["E"][str(w)] = group_stats(d, ds, g_box, "exposed", "unexposed")
        out["E2"][str(w)] = group_stats(d, ds, g_pool, "top", "bottom")
        out["fossa_vs_rest"][str(w)] = group_stats(d, ds, {"fossa": fossa, "rest": placed & ~fossa}, "fossa", "rest")
        pv = np.array([pool.get(n) if pool.get(n) is not None else np.nan for n in names], dtype=float)
        rho = spearmanr(d[placed], pv[placed]) if placed.sum() > 2 else None
        out["spearman_pool"][str(w)] = {"rho": float(rho.correlation) if rho else float("nan"),
                                        "p": float(rho.pvalue) if rho else float("nan")}
        if w == 512 and readable.any():
            out["readable_d512"] = summary(d[readable].mean(), ds[:, readable].mean(1))
    out["exposed_box"] = {n: out["d"]["512"].get(n) for n in names if box.get(n) is not None and box[n] >= EXPOSED}
    return out


def score(path, a):
    import own_parts as O
    import shared_measures as SM

    exposure = json.loads(Path(a.exposure).read_text())
    labels = np.load(a.labels)["labels"]
    interior, cells = interior_voxels(f"{a.bank2}/train_flair.npy")
    if interior.shape != labels.shape:
        raise SystemExit(f"interior map {interior.shape} and labels {labels.shape} differ")
    pool = pooling_exposure(exposure, labels, interior)
    box = {c: m["exposure"] for c, m in exposure["measures"].items()}
    fossa_codes = {c for c, m in exposure["measures"].items()
                   if any(m["name"].replace("Left", "").replace("Right", "").startswith(f) for f in FOSSA)}
    report = {"interior_cells": int((cells >= OCCUPANCY).sum()), "cells": int(cells.size), "pooling_exposure": pool,
              "fossa_codes": sorted(fossa_codes)}
    print(f"interior cells {report['interior_cells']} of {report['cells']}; fossa {sorted(fossa_codes)}", flush=True)
    reps, ids = A.representations(W.code_paths(a), {}, [], a.bank2)
    values, near, _ = A.load_anchors(a.anchors, manifest=a.manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(a.anchors, a.freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, ids[0], ids[1], main)
    n = len(rows_tr) + len(rows_he)
    folds, idx = T.fold_list(n), A.boot_indices(n, seed=SEED)
    for k in (0, W.RULE_K):
        y_tr, y_he, _, _ = O.own(x_tr, x_he, k)
        y = np.vstack([y_tr, y_he])
        r2, boot = {}, {}
        for label, rep in reps.items():
            for v, view in enumerate(VIEWS):
                x = np.concatenate([np.asarray(rep[3][v], dtype=np.float64)[rows_tr],
                                    np.asarray(rep[4][v], dtype=np.float64)[rows_he]])
                _, pred = RC.cross_predict(x, y, folds, standardize_y=False)
                r2.setdefault(label, {})[view] = {ro: A.r2(y, pred[ro]) for ro in T.READOUTS}
                boot[(label, view)] = A.boot_r2(y, pred["kernel"], idx)
        key = "whole" if k == 0 else "own"
        report[key] = per_key(r2, boot, names, box, pool, fossa_codes)
        print(f"{key}: E2 512 {json.dumps(report[key]['E2']['512'])}", flush=True)
        Path(path).write_text(json.dumps(report, indent=1))
    print("SCORE", path, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def verdict(block, a, b):
    if block[a]["n"] < MIN_GROUP or block[b]["n"] < MIN_GROUP:
        return f"not read (groups {block[a]['n']} and {block[b]['n']}, under {MIN_GROUP})"
    diff, low = block["difference"], block[b]
    if diff["point"] >= 0.05 and diff["lo"] > 0 and low["point"] <= 0.02 and low["hi"] <= 0.04:
        return "explains it"
    if diff["point"] >= 0.03 and diff["lo"] > 0:
        return "contributes"
    if abs(diff["point"]) <= 0.01 and diff["lo"] >= -0.03 and diff["hi"] <= 0.03:
        return "not it"
    return "unresolved"


def fmt(s):
    return "n/a" if "point" not in s else f"{s['point']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def rules(path, s185, summary_path=None):
    rep = json.loads(Path(path).read_text())
    old = json.loads(Path(s185).read_text())["whole"]["D"]["512"]["readable"]["point"]
    gap = abs(rep["whole"]["readable_d512"]["point"] - old)
    v = {"replica": "holds" if gap <= REPLICA else "fails"}
    lines = ["== Stage 186: is the contrastive deficit at the box edge (E) or where TailCode's tails cannot look (E2)?",
             f"   replica of stage 185's readable D512: {v['replica']} (gap {gap:.4f}, limit {REPLICA})",
             f"   interior cells {rep['interior_cells']} of {rep['cells']}; posterior fossa measures {rep['fossa_codes']}"]
    if v["replica"] == "holds":
        e, e2 = rep["whole"]["E"]["512"], rep["whole"]["E2"]["512"]
        v["E"] = "box edge " + verdict(e, "exposed", "unexposed")
        v["E2"] = "pooling " + verdict(e2, "top", "bottom")
        lines += [f"   E: {v['E']}", f"   E2: {v['E2']}"]
    for key in ("whole", "own"):
        b = rep[key]
        lines.append(f"   {key}: {b['readable']} readable, {b['placed']} placed; posterior fossa {b['fossa']}")
        for w in W.WIDTHS:
            w = str(w)
            lines.append(
                f"     {w:>3} units: E exposed (n {b['E'][w]['exposed']['n']}) {fmt(b['E'][w]['exposed'])}, unexposed "
                f"(n {b['E'][w]['unexposed']['n']}) {fmt(b['E'][w]['unexposed'])}; E2 top third {fmt(b['E2'][w]['top'])}, "
                f"bottom {fmt(b['E2'][w]['bottom'])}, difference {fmt(b['E2'][w].get('difference', {}))}; fossa "
                f"{fmt(b['fossa_vs_rest'][w]['fossa'])} vs rest {fmt(b['fossa_vs_rest'][w]['rest'])}; Spearman(D, pooling) "
                f"{b['spearman_pool'][w]['rho']:+.2f} (p {b['spearman_pool'][w]['p']:.3f})")
        lines.append("     frontal poles (box-exposed), D512: " + "; ".join(
            f"{n} {x:+.3f}" for n, x in b["exposed_box"].items() if x is not None))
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
    for name in ("exposure", "labels", "exports20", "exports150", "ae_dir157", "ae_wide", "bank2", "anchors",
                 "freesurfer", "manifest"):
        s.add_argument(f"--{name.replace('_', '-')}", dest=name, required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--s185", required=True)
    r.add_argument("--summary")
    a = ap.parse_args()
    if a.cmd == "score":
        a.ae20 = a.ae_dir157
        score(a.out, a)
    else:
        rules(a.score, a.s185, a.summary)


if __name__ == "__main__":
    main()
