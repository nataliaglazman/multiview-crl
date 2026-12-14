"""Stage 143 (rules in HANDOFF section 6, written 7 Dec about 10:08 and amended about 10:09, before this code ran and
before any result): what is the contrastive content the autoencoders lack on ADNI?

    python name_content.py score OUT.json MAPS.npz --exports DIR --ae64 NPZ --ae16 NPZ --anchors CSV --freesurfer CSV
        --manifest CSV --demographics CSV --apoe CSV --plasma CSV --mmse CSV --bank DIR --stage141 JSON   # cluster
    python name_content.py rules SCORE.json [--maps MAPS.npz] [--summary TXT] [--figures DIR]          # PC

score builds the content without labels: per view, the part of seed 42's 20-unit code that the two autoencoders cannot
predict and seeds 1 and 2 can (stage 142's base_and_added, cross-fitted over stage 141's five folds). It then reads
that content's top three principal directions against five label families and correlates them with the bank's voxels.
Everything it writes is an aggregate over subjects: no IDs, codes, scores or labels. Pinned copies beside this file:
stage 139's adni_anchors, shared_measures, adni_confounding and own_parts; stage 141's code_to_code; stage 142's
added_value and stage 117's biomarker_graph; stage 125's adni_audit and nuisance. Run from the repo root with
PYTHONPATH=<stage143>[:<stage90>]:out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import adni_anchors as A
import added_value as V
import code_to_code as T

VIEWS = ("T1", "FLAIR")
BANK_VIEWS = ("t1", "flair")
P3 = "adni_codebatch_predict1_c20_20k"
Y, PARTNERS = f"{P3}_s42", (f"{P3}_s1", f"{P3}_s2")
AES = ("ae64", "ae16")
TOP = 3
FAMILIES = ("anatomy", "clinical", "acquisition", "scan statistics", "geometry")
ADJUSTED = ("scan statistics", "geometry")  # read by their gain over anatomy (the 10:09 amendment)
ACQUISITION = ("site", "t1_protocol", "flair_protocol", "adni4_protocol", "phase", "field_strength")
CONCENTRATED, DIFFUSE = 0.60, 0.40  # rule D
NAMED, MARGIN, WEAK = 0.30, 0.10, 0.20  # rule N
REPLICA = 0.005
PERMUTATIONS, FAMILY_SEED, PERMUTATION_SEED = 20, 143, 143
ALPHAS = np.logspace(-3, 5, 17)


# --- the content -------------------------------------------------------------------------------------------------


def stacked(rep):
    """(2 views, all subjects, units): training rows, then validation and test."""
    return np.concatenate([np.asarray(rep[3], dtype=np.float64), np.asarray(rep[4], dtype=np.float64)], axis=1)


def content(y, e, partners, folds):
    """Per subject (each read in its fold): y standardized on the other folds (yz), E's prediction of it (pb), and E's
    then the partners' prediction of E's residual (pa). R-hat = pa - pb."""
    yz, pb, pa = (np.zeros(y.shape) for _ in range(3))
    for held in folds:
        fit = np.setdiff1d(np.arange(len(y)), held)
        y_tr, y_he = T.standardize(y[fit], y[held])
        e_tr, e_he = T.standardize(e[fit], e[held])
        p_tr, p_he = T.standardize(partners[fit], partners[held])
        res = V.base_and_added(e_tr, e_he, p_tr, p_he, y_tr)
        yz[held], pb[held], pa[held] = y_he, res["kernel"][0], res["kernel"][1]
    return yz, pb, pa


def directions(r_hat, top=TOP):
    """R-hat's principal directions: each one's share of R-hat's variance and every subject's score on the top ones."""
    rc = r_hat - r_hat.mean(0)
    _, s, vt = np.linalg.svd(rc, full_matrices=False)
    var = s**2 / (s**2).sum()
    return var, rc @ vt[:top].T


def build(reps, folds, es=(AES, ("ae64",))):
    """Per view and choice of E: R-hat's share of y, its directions' variance shares and the top scores."""
    y, partners = stacked(reps[Y]), np.concatenate([stacked(reps[p]) for p in PARTNERS], axis=2)
    out = {}
    for which in es:
        e = np.concatenate([stacked(reps[a]) for a in which], axis=2)
        key = "+".join(which)
        out[key] = {}
        for v, view in enumerate(VIEWS):
            yz, pb, pa = content(y[v], e[v], partners[v], folds)
            var, scores = directions(pa - pb)
            out[key][view] = {"P_E": T.pooled(yz, pb), "P_E_then_partners": T.pooled(yz, pa),
                              "share": T.pooled(yz, pa) - T.pooled(yz, pb), "variance": var.tolist(),
                              "D": float(var[:TOP].sum()), "scores": scores}
            print(f"{key}, {view}: P(y | E) {out[key][view]['P_E']:.3f}, the partners add {out[key][view]['share']:.3f}; "
                  f"top {TOP} directions {out[key][view]['D']:.2f} of it", flush=True)
    return out


# --- labels ------------------------------------------------------------------------------------------------------


def family_r2(s, x, seed=FAMILY_SEED):
    """s's pooled out-of-fold R2 from x: ridge on x standardized on the fitting folds, penalty by leave-one-out."""
    from sklearn.linear_model import RidgeCV

    pred = np.zeros(len(s))
    for held in T.fold_list(len(s), seed=seed):
        fit = np.setdiff1d(np.arange(len(s)), held)
        mean, sd = x[fit].mean(0), x[fit].std(0)
        sd[sd < 1e-8] = 1.0
        model = RidgeCV(alphas=ALPHAS).fit((x[fit] - mean) / sd, s[fit])
        pred[held] = model.predict((x[held] - mean) / sd)
    return T.pooled(s[:, None], pred[:, None])


def aligned(table, ids):
    """(row indices into ids, matrix) for the subjects table holds."""
    rows = [i for i, s in enumerate(ids) if s in table]
    return np.array(rows, dtype=int), np.array([table[ids[i]] for i in rows], dtype=np.float64).reshape(len(rows), -1)


def read_families(score, families):
    """N's numbers for one score: each family's R2, and for scan statistics and geometry their gain over anatomy on
    the subjects both hold."""
    out, raw = {}, {}
    for name, (rows, x) in families.items():
        raw[name] = family_r2(score[rows], x) if len(rows) >= 50 else None
    a_rows, a_x = families["anatomy"]
    at = {r: i for i, r in enumerate(a_rows.tolist())}
    for name in FAMILIES:
        if name not in ADJUSTED:
            out[name] = raw[name]
            continue
        rows, x = families[name]
        both = [i for i, r in enumerate(rows.tolist()) if r in at]
        if len(both) < 50:
            out[name] = None
            continue
        r_both = rows[both]
        ax = a_x[[at[r] for r in r_both.tolist()]]
        out[name] = family_r2(score[r_both], np.hstack([ax, x[both]])) - family_r2(score[r_both], ax)
    return out, raw


def name_of(r2s):
    """Rule N for one direction and view, from the five families' numbers."""
    have = {k: v for k, v in r2s.items() if v is not None}
    best = max(have, key=have.get)
    top = have[best]
    if top < WEAK:
        return "unnamed"
    others = [v for k, v in have.items() if k != best]
    if top >= NAMED and all(top - v >= MARGIN for v in others):
        return f"named by {best}"
    close = sorted(k for k, v in have.items() if k != best and v >= NAMED and top - v < MARGIN)
    if top >= NAMED and close:
        return "shared (" + ", ".join(sorted([best] + close)) + ")"
    return f"weakly named ({best})"


def verdict_n(per_view):
    a, b = (per_view[v] for v in VIEWS)
    return a if a == b else f"views differ (T1: {a}; FLAIR: {b})"


def verdict_d(d_t1, d_flair):
    d = (d_t1 + d_flair) / 2
    return "concentrated" if d >= CONCENTRATED else "diffuse" if d < DIFFUSE else "partly"


def reading(verdict):
    if any(f"named by {f}" in verdict for f in ("acquisition", "scan statistics", "geometry")):
        return "nuisance"
    if any(f"named by {f}" in verdict for f in ("anatomy", "clinical")):
        return "content"
    return "neither"


def label_families(ids, anchors, freesurfer, manifest, tables, stats, geometry):
    """name -> (rows into ids, matrix), and plasma (described)."""
    import adni_audit as AU
    import own_parts as O
    import shared_measures as SM

    n_train = ids["n_train"]
    all_ids = ids["all"]
    values, near, _ = A.load_anchors(anchors, manifest=manifest)
    main = {s for s in values if s in near}
    raw, cols, _ = SM.raw_measures(anchors, freesurfer)
    names, rows_tr, rows_he, x_tr, x_he, _, _ = O.table(raw, cols, all_ids[:n_train], all_ids[n_train:], main)
    anatomy = {}
    for rows, x, offset in ((rows_tr, x_tr, 0), (rows_he, x_he, n_train)):
        for r, row in zip(rows.tolist(), x):
            s = all_ids[offset + r]
            anatomy[s] = np.concatenate([row, [np.log(raw[s][0])]])
    clinical, plasma = {}, {}
    vals, _ = V.clinical(anchors, manifest, *tables)
    for s, row in vals.items():
        if all(k in row for k in ("age", "male", "education", "apoe4", "diagnosis", "mmse")):
            dx = [float(row["diagnosis"] == d) for d in (0.0, 1.0, 2.0)]
            clinical[s] = [row["age"], row["male"], row["education"], row["apoe4"], *dx, row["mmse"]]
        if all(k in row for k in ("ptau217", "ab42_40", "nfl", "gfap")):
            plasma[s] = [row["ptau217"], row["ab42_40"], row["nfl"], row["gfap"]]
    info, _ = AU.subjects(manifest, anchors)
    present = [s for s in all_ids if s in info]
    lab = AU.label_codes(info, present)
    onehot = np.concatenate([AU.one_hot(*lab[k]) for k in ACQUISITION], 1)
    acquisition = dict(zip(present, onehot))
    fams = {"anatomy": aligned(anatomy, all_ids), "clinical": aligned(clinical, all_ids),
            "acquisition": aligned(acquisition, all_ids), "scan statistics": aligned(stats, all_ids),
            "geometry": aligned(geometry, all_ids)}
    return fams, aligned(plasma, all_ids), {k: int(len(v[0])) for k, v in fams.items()} | {"plasma": len(plasma)}


# --- the bank: scan statistics, geometry and the maps --------------------------------------------------------------


def bank_volumes(bank, all_ids):
    """Per view: the subjects' volumes in all_ids' order (a list of memory-mapped rows), from the bank's splits."""
    where = {}
    arrays = {}
    for split in ("train", "val", "test"):
        ids = np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)
        for i, s in enumerate(ids):
            where[s] = (split, i)
        for key in BANK_VIEWS:
            arrays[(split, key)] = np.load(Path(bank) / f"{split}_{key}.npy", mmap_mode="r")
    missing = [s for s in all_ids if s not in where]
    if missing:
        raise SystemExit(f"{len(missing)} subjects are not in the bank")
    return {key: [arrays[(where[s][0], key)][where[s][1]] for s in all_ids] for key in BANK_VIEWS}


def geometry_of(volume):
    """The brain mask's (non-zero voxels') size and centroid in the box."""
    mask = np.asarray(volume) != 0
    n = mask.sum()
    if n == 0:
        return [0.0, np.nan, np.nan, np.nan]
    return [float(n)] + [float(c.mean()) for c in np.nonzero(mask)]


def standardized_voxels(volumes):
    """The population brain mask (non-zero in at least half of the subjects) and every subject's voxels inside it,
    standardized over subjects."""
    shape = np.asarray(volumes[0]).shape
    count = np.zeros(shape)
    for vol in volumes:
        count += np.asarray(vol) != 0
    mask = count >= len(volumes) / 2
    x = np.stack([np.asarray(vol, dtype=np.float32)[mask] for vol in volumes])
    return (x - x.mean(0)) / (x.std(0) + 1e-6), mask


def correlation_maps(x, mask, scores, permutations=PERMUTATIONS, seed=PERMUTATION_SEED):
    """Per score column: its correlation over subjects with every masked voxel, as a box with NaN outside, and the
    95th percentile of the largest |r| over shuffles of the score."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(scores.shape[1]):
        s = (scores[:, k] - scores[:, k].mean()) / scores[:, k].std()
        r = x.T @ s / len(s)
        null = [np.abs(x.T @ rng.permutation(s) / len(s)).max() for _ in range(permutations)]
        box = np.full(mask.shape, np.nan, dtype=np.float32)
        box[mask] = r
        peak = np.unravel_index(np.nanargmax(np.abs(box)), mask.shape)
        threshold = float(np.percentile(null, 95))
        out.append({"map": box, "threshold": threshold, "peak": [int(i) for i in peak], "peak_r": float(box[peak]),
                    "beyond": float((np.abs(r) > threshold).mean())})
    return out


# --- score (cluster) -----------------------------------------------------------------------------------------------


def replica(reps, stage141):
    old = json.loads(Path(stage141).read_text())["P"]
    counts = T.counts_of(reps[Y][4].shape[1], boot_n=1)
    gaps = {}
    for ae in AES:
        point, _ = T.read_pair(reps, Y, ae, counts)
        for view in VIEWS:
            gaps[f"{ae}/{view}"] = abs(point[view]["kernel"] - old[f"{Y} <- {ae}"][view]["kernel"])
    return {"within": sum(g <= REPLICA for g in gaps.values()), "of": len(gaps), "largest": max(gaps.values()),
            "gaps": gaps}


def score(out, maps_out, exports, ae64, ae16, anchors, freesurfer, manifest, tables, bank, stage141):
    codes = {lab: f"{exports}/{lab}.npz" for lab in (Y,) + PARTNERS}
    codes.update({"ae64": ae64, "ae16": ae16})
    reps, (ids_tr, ids_he) = A.representations(codes, {}, [], None)
    all_ids = np.concatenate([ids_tr, ids_he]).astype(str)
    report = {"settings": {"top": TOP, "concentrated": CONCENTRATED, "diffuse": DIFFUSE, "named": NAMED,
                           "margin": MARGIN, "weak": WEAK, "permutations": PERMUTATIONS, "folds": T.FOLDS,
                           "fold_seed": T.FOLD_SEED},
              "subjects": {"train": len(ids_tr), "heldout": len(ids_he), "all": len(all_ids)}}
    report["replica"] = rep = replica(reps, stage141)
    print(f"replica of stage 141: {rep['within']} of {rep['of']} within {REPLICA} (largest {rep['largest']:.4f})",
          flush=True)
    built = build(reps, T.fold_list(len(all_ids)))
    volumes = bank_volumes(bank, all_ids)
    geometry = {s: sum((geometry_of(volumes[key][i]) for key in BANK_VIEWS), []) for i, s in enumerate(all_ids)}
    geometry = {s: g for s, g in geometry.items() if np.isfinite(g).all()}
    import nuisance as NU

    stats = {s: v.reshape(-1) for s, v in NU.bank_stats(bank, set(all_ids)).items() if np.isfinite(v).all()}
    fams, plasma, counts = label_families({"all": all_ids, "n_train": len(ids_tr)}, anchors, freesurfer, manifest,
                                          tables, stats, geometry)
    report["family_subjects"] = counts
    print(f"family subjects: {counts}", flush=True)
    common = sorted(set.intersection(*(set(f[0].tolist()) for f in fams.values())))
    at = {name: {r: j for j, r in enumerate(f[0].tolist())} for name, f in fams.items()}
    x_all = np.hstack([fams[name][1][[at[name][r] for r in common]] for name in FAMILIES]) if len(common) >= 50 else None
    report["family_subjects"]["all families"] = len(common)
    voxels = {key: standardized_voxels(volumes[key]) for key in BANK_VIEWS}
    maps = {}
    for key, block in built.items():
        report[key] = {}
        for v, view in enumerate(VIEWS):
            b = block[view]
            entry = {k: b[k] for k in ("P_E", "P_E_then_partners", "share", "variance", "D")}
            entry["directions"] = []
            for k in range(TOP if key == "+".join(AES) else 1):
                s = b["scores"][:, k]
                n_r2, raw = read_families(s, fams)
                entry["directions"].append({
                    "variance": b["variance"][k], "N": n_r2, "raw": raw,
                    "together": family_r2(s[common], x_all) if x_all is not None else None,
                    "plasma": family_r2(s[plasma[0]], plasma[1]) if len(plasma[0]) >= 50 else None,
                    "name": name_of(n_r2)})
            if key == "+".join(AES):
                for scan_v, scan_key in enumerate(BANK_VIEWS):
                    which = list(range(TOP)) if scan_v == v else [0]
                    x, mask = voxels[scan_key]
                    for k, r in zip(which, correlation_maps(x, mask, b["scores"][:, which])):
                        name = f"{view}_d{k + 1}_on_{VIEWS[scan_v]}"
                        maps[name] = r.pop("map").astype(np.float16)
                        entry.setdefault("maps", {})[name] = r
                    entry["mask_voxels"] = int(mask.sum())
            report[key][view] = entry
        if key == "+".join(AES):
            names = {view: report[key][view]["directions"][0]["name"] for view in VIEWS}
            print(f"N, first direction: {names}", flush=True)
    out, maps_out = Path(out), Path(maps_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    np.savez_compressed(maps_out, **maps)
    print("SCORE", out, flush=True)


# --- the rules (PC) ------------------------------------------------------------------------------------------------


def fmt_r2(x):
    return "n/a" if x is None else f"{x:+.2f}"


def rules(path, maps_path=None, summary_path=None, figures=None):
    rep = json.loads(Path(path).read_text())
    key = "+".join(AES)
    r = rep["replica"]
    ok = r["within"] == r["of"]
    lines = ["== Stage 143: what is the contrastive content the autoencoders lack? (seed 42's 20-unit code; all "
             f"{rep['subjects']['all']} subjects, five folds)",
             f"   replica of stage 141: {r['within']} of {r['of']} within {REPLICA} (largest {r['largest']:.4f})",
             "   family subjects: " + ", ".join(f"{k} {v}" for k, v in rep["family_subjects"].items())]
    v = {"replica": ok}
    for which in (key, "ae64"):
        blk = rep[which]
        lines.append(f"   E = {which}: " + "; ".join(
            f"{view} P(y | E) {blk[view]['P_E']:.3f}, the other seeds add {blk[view]['share']:.3f}, top {TOP} "
            f"directions {blk[view]['D']:.2f} ({', '.join(f'{x:.2f}' for x in blk[view]['variance'][:TOP])})"
            for view in VIEWS))
    blk = rep[key]
    d = verdict_d(blk["T1"]["D"], blk["FLAIR"]["D"]) if ok else "not read"
    lines.append(f"   D: {d}")
    first = {view: blk[view]["directions"][0]["name"] for view in VIEWS}
    n = verdict_n(first) if ok else "not read"
    lines.append(f"   N, the first direction: {n}" + (f" (reads as {reading(n)})" if ok else ""))
    v.update({"D": d, "N": n, "reading": reading(n) if ok else "not read"})
    lines.append("   each direction's numbers (N's: anatomy, clinical, acquisition, scan statistics and geometry over "
                 "anatomy; raw scan statistics and geometry; all together; plasma):")
    for view in VIEWS:
        for k, dirn in enumerate(blk[view]["directions"]):
            nn, raw = dirn["N"], dirn["raw"]
            lines.append(f"     {view} d{k + 1} ({dirn['variance']:.2f} of the content): " + ", ".join(
                f"{f} {fmt_r2(nn[f])}" for f in FAMILIES) + f"; raw stats {fmt_r2(raw['scan statistics'])}, raw geometry "
                f"{fmt_r2(raw['geometry'])}; together {fmt_r2(dirn['together'])}; plasma {fmt_r2(dirn['plasma'])} "
                f"-> {dirn['name']}")
    lines.append("   E = ae64 alone, first direction: " + "; ".join(
        f"{view} {rep['ae64'][view]['directions'][0]['name']}" for view in VIEWS))
    lines.append("   where in the image (correlation with the scans' voxels; threshold from 20 shuffles):")
    for view in VIEWS:
        for name, m in blk[view].get("maps", {}).items():
            lines.append(f"     {name}: peak r {m['peak_r']:+.2f} at {tuple(m['peak'])}, threshold {m['threshold']:.2f}, "
                         f"{m['beyond']:.1%} of {blk[view]['mask_voxels']} brain voxels beyond it")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if summary_path:
        Path(summary_path).write_text(text)
        Path(summary_path).with_suffix(".json").write_text(json.dumps(v, indent=1))
    if maps_path and figures and Path(maps_path).exists():
        draw(maps_path, rep, figures)
    return v


def draw(maps_path, rep, out_dir):
    """Three orthogonal slices through each map's largest |r|, thresholded maps beside the raw ones."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    maps = np.load(maps_path)
    key = "+".join(AES)
    for name in maps.files:
        view = name.split("_")[0]
        meta = rep[key][view]["maps"][name]
        box = maps[name].astype(np.float32)
        i, j, k = meta["peak"]
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for ax, sl, title in zip(axes, (box[i, :, :], box[:, j, :], box[:, :, k]), ("axis 0", "axis 1", "axis 2")):
            im = ax.imshow(np.rot90(sl), cmap="RdBu_r", vmin=-0.5, vmax=0.5)
            ax.set_title(f"{title} through the peak")
            ax.axis("off")
        fig.colorbar(im, ax=axes, shrink=0.8, label="r (subjects)")
        fig.suptitle(f"{name}: peak r {meta['peak_r']:+.2f}, threshold |r| {meta['threshold']:.2f}")
        fig.savefig(out_dir / f"{name}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("maps", type=Path)
    for name in ("exports", "ae64", "ae16", "anchors", "freesurfer", "manifest", "demographics", "apoe", "plasma",
                 "mmse", "bank", "stage141"):
        s.add_argument(f"--{name}", required=True)
    r = sub.add_parser("rules")
    r.add_argument("score", type=Path)
    r.add_argument("--maps", type=Path)
    r.add_argument("--summary", type=Path)
    r.add_argument("--figures", type=Path)
    a = ap.parse_args()
    if a.cmd == "score":
        score(a.out, a.maps, a.exports, a.ae64, a.ae16, a.anchors, a.freesurfer, a.manifest,
              (a.demographics, a.apoe, a.plasma, a.mmse), a.bank, a.stage141)
    else:
        rules(a.score, a.maps, a.summary, a.figures)


if __name__ == "__main__":
    main()
