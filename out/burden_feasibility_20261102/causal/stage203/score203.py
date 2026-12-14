"""Stage 203 (rules in causal/stage203/NOTES.md, written 14 Dec 09:05 before any code or result): on ADNI, do stage
197's stretch maps read the medial temporal and deep grey own parts better when several grids are read together than
when one 64-box grid is read alone at the same width (R203)?

Sets, each read as one block: P = GEO8 + GEO16 + GEO64 at 8 components per box (704 features) against W704 = GEO64 at
11; S = three 64-box grids (k-means seeds 156, 157, 158) at 8 per box (1,536) against W1536 = GEO64 at 24; G512 =
GEO64 at 8, described. The readout is stage 156's kernel ridge with its width grid scaled by 64 / d; a linear ridge is
described beside it. Out-of-fold predictions stay in memory and give paired subject-resample intervals for the gains.

Reused unchanged: stage 156's region_adni (load_work, column_groups, unique_parts, read_crop, geometric, bank_index,
weighted) and crop_gate (GRID, standardized), stage 179's score179 (subjects_156) and stage 197's score197 (same_ids,
stretch_features).

    python score203.py OUT.json --work WORK --bank BANK --maps MAPS --cached200 SCORE200.json
        [--exports156 ... --freesurfer ...] [--jobs 16] [--subjects-from-bank]
    python score203.py rules OUT.json [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

GAIN = 0.05
RULE_GROUPS = ("MTL", "DGM")
GRIDS = {"GEO8": (8, None), "GEO16": (16, None), "GEO64": (64, 156), "GEO64b": (64, 157), "GEO64c": (64, 158)}
CACHED = ("GEO8", "GEO16")  # stage 156's grids, checked against its parcels.npz
SETS = {"P": (("GEO8", 8), ("GEO16", 8), ("GEO64", 8)),
        "S": (("GEO64", 8), ("GEO64b", 8), ("GEO64c", 8)),
        "W704": (("GEO64", 11),),
        "W1536": (("GEO64", 24),),
        "G512": (("GEO64", 8),)}
RULES = {"P": ("W704", "the pyramid"), "S": ("W1536", "several grids")}
PARITY = (("GEO64_35", "DGM"), ("GEO64_03", "MTL"))  # stage 200's best parcels
PARITY_TOL = 0.02
DIFFER = 0.9  # largest adjusted Rand index allowed between two of the 64-box grids
BASE_WIDTH = 64  # the width stage 156's kernel grid was set for
RESAMPLES, RESAMPLE_SEED = 1000, 203
RIDGE_ALPHAS = np.logspace(-2, 5, 15)
STRETCH_197 = {"MTL": 0.167, "DGM": 0.391}  # stage 197's anatomical-crop stretch reads (MT, DG)
CEILING_191 = {"MTL": 0.32, "DGM": 0.51}  # stage 191: group-median agreement of two segmenters


def geometric_seed(domain, k, seed):
    """stage 156's geometric with another k-means seed."""
    from sklearn.cluster import KMeans

    xyz = np.argwhere(domain).astype(np.float64)
    labels = KMeans(k, n_init=10, random_state=seed).fit_predict(xyz)
    out = np.full(domain.shape, -1, np.int16)
    out[domain] = labels
    return out


def grid_masks(labels, name):
    return {f"{name}_{i:02d}": labels == i for i in range(GRIDS[name][0])}


def grids_differ(labels, domain, names=("GEO64", "GEO64b", "GEO64c")):
    """Each pair's adjusted Rand index over the domain's voxels, and whether every pair is below DIFFER."""
    from itertools import combinations

    from sklearn.metrics import adjusted_rand_score

    ari = {f"{a}-{b}": float(adjusted_rand_score(labels[a][domain], labels[b][domain]))
           for a, b in combinations(names, 2)}
    return ari, all(v < DIFFER for v in ari.values())


def block(feats, masks, spec):
    """One set's features: each box's first m components, boxes in grid order."""
    return np.hstack([feats[c][:, :m] for name, m in spec for c in masks[name]])


def kernel_pred(features, target, scale=1.0, seed=0):
    """crop_gate.kernel_r2's cross-fitted kernel ridge, with its width grid multiplied by `scale`; the standardized
    target and its out-of-fold prediction."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict

    import crop_gate as G

    t = G.standardized(target.reshape(-1, 1))[:, 0]
    grid = {"alpha": list(G.GRID["alpha"]), "gamma": [g * scale for g in G.GRID["gamma"]]}
    folds = KFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(GridSearchCV(KernelRidge(kernel="rbf"), grid, cv=3), G.standardized(features), t, cv=folds)
    return t, p


def ridge_pred(features, target, seed=0):
    """A linear ridge on the same outer folds, its strength chosen inside each training fold."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_predict

    import crop_gate as G

    t = G.standardized(target.reshape(-1, 1))[:, 0]
    folds = KFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(RidgeCV(alphas=RIDGE_ALPHAS), G.standardized(features), t, cv=folds)
    return t, p


def r2(t, p, idx=None):
    if idx is not None:
        t, p = t[idx], p[idx]
    return float(1 - np.mean((t - p) ** 2) / t.var())


def predict(task):
    set_name, readout, kind, j, x, y = task
    scale = BASE_WIDTH / x.shape[1]
    t, p = kernel_pred(x, y, scale) if readout == "kernel" else ridge_pred(x, y)
    return set_name, readout, kind, j, t, p


def group_reads(preds, groups, weights, idx=None):
    """{kind: {g: read}} from {(kind, j): (t, p)}, columns weighted by their variance as read_crop does."""
    import region_adni as R

    out = {}
    for kind in ("raw", "unique"):
        out[kind] = {}
        for g, cols in groups.items():
            vals = [r2(*preds[(kind, j)], idx) for j in cols]
            out[kind][g] = R.weighted(vals, weights[kind][cols]) if len(cols) > 1 else vals[0]
    return out


def gain_interval(preds_a, preds_b, groups, weights, n, g):
    rng = np.random.default_rng(RESAMPLE_SEED)
    draws = []
    sub = {g: groups[g]}
    for _ in range(RESAMPLES):
        idx = rng.integers(0, n, n)
        draws.append(group_reads(preds_a, sub, weights, idx)["unique"][g]
                     - group_reads(preds_b, sub, weights, idx)["unique"][g])
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def verdicts(reads):
    """R203 from the kernel reads: {remedy: {...}}."""
    out = {}
    for s, (w, label) in RULES.items():
        gains = {g: reads[s]["unique"][g] - reads[w]["unique"][g] for g in RULE_GROUPS}
        up = [g for g in RULE_GROUPS if gains[g] >= GAIN]
        out[s] = {"against": w, "label": label, "gains": gains,
                  "verdict": f"helps ({', '.join(up)})" if up else "does not"}
    return out


def score(out, a):
    from joblib import Parallel, delayed

    import region_adni as R
    import score179 as S
    import score197 as SC

    report = {"stage": 203, "part": "adni"}

    def stop(reason):
        report["stopped"] = reason
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
        raise SystemExit(f"stage 203 stops: {reason}")

    work = Path(a.work)
    z, _, _, _ = R.load_work(work)
    groups = R.column_groups()
    if a.subjects_from_bank:  # the PC stand-in test only: every bank subject, in split order
        subjects = np.array(list(R.bank_index(a.bank)))
        z_re = z
    else:
        subjects, z_re, _ = S.subjects_156(a)
    if len(subjects) != len(z) or not np.allclose(z_re, z, atol=1e-9):
        stop(f"stage 156's subjects could not be rebuilt ({len(subjects)} against {len(z)} rows)")
    print(f"subjects: {len(subjects)}, stage 156's targets rebuilt exactly", flush=True)
    if not SC.same_ids(a.bank, a.maps):
        stop("the stretch maps do not hold the bank's subjects in the bank's order")
    unique = R.unique_parts(z, groups, a.jobs)

    parcels = dict(np.load(work / "parcels.npz"))
    domain = parcels["domain"].astype(bool)
    labels = {}
    for name, (k, seed) in GRIDS.items():
        labels[name] = R.geometric(domain, k) if seed in (None, R.SEED) else geometric_seed(domain, k, seed)
        if name in CACHED and not np.array_equal(labels[name], parcels[name]):
            stop(f"geometric(domain, {k}) does not reproduce stage 156's {name} parcels")
    ari, differ = grids_differ(labels, domain)
    report["ari"] = ari
    if not differ:
        stop(f"two of the 64-box grids are nearly the same (adjusted Rand index {max(ari.values()):.2f})")
    print("parcels: GEO8 and GEO16 reproduce stage 156's; three 64-box grids made, adjusted Rand index "
          + ", ".join(f"{k} {v:.2f}" for k, v in ari.items()), flush=True)
    masks = {name: grid_masks(labels[name], name) for name in GRIDS}
    sizes = {name: {c: int(m.sum()) for c, m in masks[name].items()} for name in GRIDS}
    if min(min(s.values()) for s in sizes.values()) == 0:
        stop("an empty box")

    all_masks = {c: m for name in GRIDS for c, m in masks[name].items()}
    where = R.bank_index(a.maps)
    feats, finite = SC.stretch_features(R, a.maps, all_masks, subjects, where)
    if not all(finite.values()):
        stop(f"a stretch map is not finite inside a box: {[c for c, ok in finite.items() if not ok][:5]}")
    print("stretch maps: 64 components for every box of every grid", flush=True)

    cached200 = json.loads(Path(a.cached200).read_text())
    parity = Parallel(n_jobs=min(a.jobs, len(PARITY)), backend="loky")(
        delayed(R.read_crop)(c, "STRETCH", feats[c], z, unique, groups, sizes["GEO64"][c]) for c, _ in PARITY)
    report["parity"] = {}
    for (c, g), (_, _, row) in zip(PARITY, parity):
        then = cached200["stretch"]["GEO64"][c]["unique"][g]
        report["parity"][c] = {"group": g, "now": row["unique"][g], "stage200": then}
        if abs(row["unique"][g] - then) > PARITY_TOL:
            stop(f"stage 200's {c} read of {g} does not recompute: {row['unique'][g]:.3f} against {then:.3f}")
    print("stretch maps: stage 200's GEO64_35 and GEO64_03 reads recomputed within .02", flush=True)

    blocks = {s: block(feats, masks, spec) for s, spec in SETS.items()}
    del feats
    report["widths"] = {s: int(x.shape[1]) for s, x in blocks.items()}
    cols = [j for g in groups.values() for j in g]
    tasks = [(s, readout, kind, j, x, (z if kind == "raw" else unique)[:, j])
             for s, x in blocks.items() for readout in ("kernel", "linear") for kind in ("raw", "unique")
             for j in cols]
    done = Parallel(n_jobs=a.jobs, backend="loky")(delayed(predict)(t) for t in tasks)
    preds = {}
    for s, readout, kind, j, t, p in done:
        preds.setdefault((s, readout), {})[(kind, j)] = (t, p)
    print("every set read (kernel and linear)", flush=True)

    weights = {"raw": z.var(0), "unique": unique.var(0)}
    reads = {readout: {s: group_reads(preds[(s, readout)], groups, weights) for s in SETS}
             for readout in ("kernel", "linear")}
    r203 = verdicts(reads["kernel"])
    for s, (w, _) in RULES.items():
        r203[s]["intervals"] = {g: gain_interval(preds[(s, "kernel")], preds[(w, "kernel")], groups, weights,
                                                 len(z), g) for g in RULE_GROUPS}
        r203[s]["linear_gains"] = {g: reads["linear"][s]["unique"][g] - reads["linear"][w]["unique"][g]
                                   for g in RULE_GROUPS}
    best200 = {g: max(v["unique"][g] for v in cached200["stretch"]["GEO64"].values()) for g in RULE_GROUPS}
    report.update(groups=list(groups), subjects=int(len(subjects)),
                  sizes={n: [min(s.values()), max(s.values())] for n, s in sizes.items()},
                  reads=reads, r203=r203, best200=best200, stretch_197=STRETCH_197, ceiling_191=CEILING_191)
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print("R203: " + "; ".join(f"{v['label']} {v['verdict']}" for v in r203.values()), flush=True)


def rules(path, summary=None):
    rep = json.loads(Path(path).read_text())
    if "stopped" in rep:
        text = f"== Stage 203: stopped: {rep['stopped']}\n"
    else:
        groups = rep["groups"]
        lines = [f"== Stage 203, ADNI: stage 197's stretch maps read through several grids together against one "
                 f"64-box grid at the same width; {rep['subjects']} subjects",
                 "-- checks: subjects rebuilt; GEO8 and GEO16 reproduce stage 156's parcels; every map finite; "
                 "stage 200's reads recomputed (" + ", ".join(
                     f"{c} {p['group']} {p['now']:+.3f} vs {p['stage200']:+.3f}" for c, p in rep["parity"].items())
                 + "); 64-box grids differ (adjusted Rand index " + ", ".join(
                     f"{k} {v:.2f}" for k, v in rep["ari"].items()) + ")",
                 "-- box sizes (voxels): " + "; ".join(f"{n} {a}-{b}" for n, (a, b) in rep["sizes"].items()),
                 "-- widths: " + ", ".join(f"{s} {w}" for s, w in rep["widths"].items())]
        for readout in ("kernel", "linear"):
            for kind in ("unique", "raw"):
                lines.append(f"-- {kind}, {readout} readout")
                lines.append(f"   {'set':8s}" + "".join(f"{g:>8s}" for g in groups))
                for s, r in rep["reads"][readout].items():
                    lines.append(f"   {s:8s}" + "".join(f"{r[kind][g]:+8.2f}" for g in groups))
        g512 = rep["reads"]["kernel"]["G512"]["unique"]
        lines.append("-- every GEO64 box together (G512, kernel) against stage 200's best single box: " + ", ".join(
            f"{g} {g512[g]:+.2f} vs {rep['best200'][g]:+.2f}" for g in RULE_GROUPS)
                     + "; anatomical crops (stage 197) " + ", ".join(
            f"{g} {v:.2f}" for g, v in rep["stretch_197"].items()) + "; two segmenters (stage 191) " + ", ".join(
            f"{g} {v:.2f}" for g, v in rep["ceiling_191"].items()))
        for s, v in rep["r203"].items():
            for g in RULE_GROUPS:
                lo, hi = v["intervals"][g]
                lines.append(f"rule R203 {v['label']} ({s} vs {v['against']}) {g}: gain {v['gains'][g]:+.3f} "
                             f"[{lo:+.3f}, {hi:+.3f}] -> {'helps' if v['gains'][g] >= GAIN else 'no'}; linear "
                             f"readout's gain {v['linear_gains'][g]:+.3f}")
            lines.append(f"rule R203 {v['label']}: {v['verdict']}")
        text = "\n".join(lines) + "\n"
    if summary:
        Path(summary).write_text(text)
    print(text, end="")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "rules":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("out")
        p.add_argument("--summary")
        a = p.parse_args(argv)
        rules(a.out, a.summary)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    p.add_argument("--work", required=True)
    p.add_argument("--bank", required=True)
    p.add_argument("--maps", required=True)
    p.add_argument("--cached200", required=True)
    for k in ("exports156", "ae96", "ae96-untrained", "floors", "stage150", "manifest", "anchors", "freesurfer"):
        p.add_argument(f"--{k}")
    p.add_argument("--jobs", type=int, default=16)
    p.add_argument("--subjects-from-bank", action="store_true", help="PC stand-in test only")
    a = p.parse_args(argv)
    score(a.out, a)


if __name__ == "__main__":
    main()
