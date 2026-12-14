"""Stage 161 (rules in HANDOFF section 6, written 8 Dec 15:07, before this code ran): without labels, how many
dimensions each pair of crops shares, image to image. r's features in one scan read s's top 16 principal components
(whitened) in the other scan through stage 149's read_subspace (kernel ridge, cross-fitted); d(r -> s) counts the
directions of s at held-out R2 >= .10. Raw, and after removing a label-free global direction (amended 15:23, before
any result: for each pair, the first principal component of the OTHER crops, removed on a cubic B-spline basis).

    python pair_share.py synthetic OUT.json [--jobs 6]                    PC: stage 145's four crops (reference)
    python pair_share.py adni OUT.json WORK156 [--jobs 16]                cluster: stage 156's cached crop features
    python pair_share.py rules [--synthetic OUT.json] [--adni OUT.json] [--summary TXT]

Everything written to OUT.json is an aggregate over subjects.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import region_adni as RA  # noqa: E402

G, M = RA.G, RA.M
VIEWS = RA.VIEWS
TARGET_PCS = 16
LINES = (0.10, 0.30)
SEED = 161


def standardized(x):
    x = np.asarray(x, np.float64)
    return (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1.0)


def residualized(x, base):
    """x minus its least-squares fit on base (with an intercept)."""
    b = np.column_stack([np.ones(len(x)), np.asarray(base, np.float64)])
    return x - b @ np.linalg.lstsq(b, x, rcond=None)[0]


def whitened_pcs(x, k=TARGET_PCS):
    x = standardized(x)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    k = min(k, int(np.sum(s > 1e-9 * s[0])))
    return u[:, :k] * np.sqrt(len(x) - 1)


def global_direction(feats, crops):
    """The first principal component of the given crops' standardized features, both scans (label-free)."""
    x = np.column_stack([standardized(feats[f"{c}_{v}"]) for c in crops for v in VIEWS])
    u, s, _ = np.linalg.svd(x - x.mean(0), full_matrices=False)
    return u[:, :1] * s[:1]


def spline_removed(x, g):
    """x (standardized) minus its least-squares fit on a cubic B-spline basis of g (6 knots)."""
    from sklearn.preprocessing import SplineTransformer

    basis = SplineTransformer(n_knots=6, degree=3).fit_transform(standardized(g))
    return residualized(standardized(x), basis)


def pair_removed(feats, crops, r, s):
    """r's and s's features, both scans, with the global direction of the other crops removed."""
    g = global_direction(feats, [c for c in crops if c not in (r, s)])
    return {f"{c}_{v}": spline_removed(feats[f"{c}_{v}"], g) for c in {r, s} for v in VIEWS}


def read_counts(src, target, permute=False, seed=SEED):
    """R2 of every whitened direction of target read from src (held out), and the counts at each line."""
    y = whitened_pcs(target)
    if permute:
        y = y[np.random.default_rng(seed).permutation(len(y))]
    _, r2, _, _ = M.read_subspace(src, y, line=LINES[0])
    r2 = sorted((float(x) for x in r2), reverse=True)
    return r2, [int(sum(x >= line for x in r2)) for line in LINES]


def directional(feats, r, s, permute=False):
    """d(r -> s): r in one scan reads s in the other, both orders averaged and rounded down."""
    rows = [read_counts(feats[f"{r}_{a}"], feats[f"{s}_{b}"], permute) for a, b in (("T1", "FLAIR"), ("FLAIR", "T1"))]
    counts = [int(np.floor(np.mean([row[1][i] for row in rows]))) for i in range(len(LINES))]
    return {"r2": [row[0] for row in rows], "counts": counts}


def named(feats, r, s, z, groups):
    """Which measure groups s's directions shared with r read: s's whitened PCs projected on the directions r reads at
    R2 >= .10 (stage 149's basis), each group's kernel R2 (variance-weighted over its columns), the lower scan."""
    out = {}
    for a, b in (("T1", "FLAIR"), ("FLAIR", "T1")):
        y = whitened_pcs(feats[f"{s}_{b}"])
        basis, _, _, _ = M.read_subspace(feats[f"{r}_{a}"], y, line=LINES[0])
        if basis.shape[1] == 0:
            return None
        code = y @ basis
        for g, cols in groups.items():
            vals = [G.kernel_r2(code, z[:, j]) for j in cols]
            x = RA.weighted(vals, z[:, cols].var(0)) if len(cols) > 1 else vals[0]
            out[g] = min(out.get(g, np.inf), float(x))
    return out


def pair_rows(feats, crops, r, s, remove):
    """d(r -> s), d(s -> r) and their nulls (r != s), or d(r -> r), on raw or pair-removed features."""
    fs = pair_removed(feats, crops, r, s) if remove else feats
    if r == s:
        return {f"{r}>{r}": directional(fs, r, r)}
    return {f"{r}>{s}": directional(fs, r, s), f"{s}>{r}": directional(fs, s, r),
            f"{r}>{s}|null": directional(fs, r, s, True), f"{s}>{r}|null": directional(fs, s, r, True)}


def analyse(feats, crops, jobs, z=None, groups=None):
    from joblib import Parallel, delayed

    report = {"crops": crops, "passes": {}}
    pairs = [(r, s) for i, r in enumerate(crops) for s in crops[i:]]
    for name, remove in (("raw", False), ("global_removed", True)):
        res = Parallel(n_jobs=jobs, backend="loky")(delayed(pair_rows)(feats, crops, r, s, remove) for r, s in pairs)
        d = {k: v for row in res for k, v in row.items()}
        shared = {}
        for r, s in pairs:
            if r == s:
                shared[f"{r}-{r}"] = {"counts": d[f"{r}>{r}"]["counts"], "null": None}
                continue
            shared[f"{r}-{s}"] = {
                "counts": [min(d[f"{r}>{s}"]["counts"][k], d[f"{s}>{r}"]["counts"][k]) for k in range(len(LINES))],
                "null": max(d[f"{r}>{s}|null"]["counts"][0], d[f"{s}>{r}|null"]["counts"][0])}
        report["passes"][name] = {"directional": d, "shared": shared}
    if z is not None:
        named_pairs = [k for k, v in report["passes"]["global_removed"]["shared"].items()
                       if v["counts"][0] >= 1 and k.split("-")[0] != k.split("-")[1]]
        res = Parallel(n_jobs=jobs, backend="loky")(
            delayed(named)(pair_removed(feats, crops, *k.split("-")), *k.split("-"), z, groups) for k in named_pairs)
        report["named"] = {k: v for k, v in zip(named_pairs, res)}
    return report


def verdict_k161(shared, crops):
    counts = [v["counts"][0] for k, v in shared.items() if k.split("-")[0] != k.split("-")[1]]
    if all(c == 0 for c in counts):
        return "they do not"
    if any(c == 0 for c in counts):
        return "the crops hold subset-shared structure, found without labels"
    if len(set(counts)) == 1:
        return "unresolved (sharing that looks global)"
    return "the crops hold subset-shared structure, found without labels"


# --- runs ----------------------------------------------------------------------------------------------------------------


def synthetic(out, jobs):
    z, groups, feats, _ = RA.synthetic_problem()
    crops = list(RA.F.CROPS)
    report = dict(stage=161, part="synthetic", **analyse(feats, crops, jobs, z, groups))
    Path(out).write_text(json.dumps(report, indent=1) + "\n")


def adni(out, work156, jobs):
    z, _, feats, d = RA.load_work(work156)
    groups = RA.column_groups()
    acq = np.asarray(d["acq"], np.float64)
    report = {"stage": 161, "part": "ADNI", "subjects": int(len(z)), "sets": {}}
    for set_name in ("ANAT", "GEO8"):
        crops = RA.set_crops(set_name, feats)
        fs = {f"{c}_{v}": residualized(feats[f"{c}_{v}"], acq) for c in crops for v in VIEWS}
        report["sets"][set_name] = analyse(fs, crops, jobs, z if set_name == "ANAT" else None, groups)
        print(set_name, "done", flush=True)
    text = json.dumps(report, indent=1)
    if RA.SUBJECT_ID.search(text):
        raise SystemExit("the report holds something shaped like a subject ID")
    Path(out).write_text(text + "\n")
    print("PAIRS", out, flush=True)


def describe(rep, label, lines, ruled):
    crops = rep["crops"]
    for name in ("raw", "global_removed"):
        sh = rep["passes"][name]["shared"]
        lines.append(f"-- {label}, {name.replace('_', ' ')}: shared dimensions at R2 >= .10 (at .30), across scans")
        lines.append("        " + "".join(f"{c[-7:]:>9s}" for c in crops))
        for i, r in enumerate(crops):
            cells = []
            for j, s in enumerate(crops):
                key = f"{r}-{s}" if i <= j else f"{s}-{r}"
                v = sh[key]
                flag = "!" if v["null"] else " "
                cells.append(f"{v['counts'][0]:>4d} ({v['counts'][1]:>1d}){flag}")
            lines.append(f"   {r[-7:]:>7s}" + "".join(cells))
        flagged = [k for k, v in sh.items() if v["null"]]
        if flagged:
            lines.append(f"   null above 0 (!): {', '.join(flagged)}")
    if ruled is not None:
        lines.append(f"{ruled}: {verdict_k161(rep['passes']['global_removed']['shared'], crops)}")
    for k, v in (rep.get("named") or {}).items():
        if v:
            top = sorted(v.items(), key=lambda kv: -kv[1])[:3]
            lines.append(f"   {k} (after the global removal) reads " + ", ".join(f"{g} {x:+.2f}" for g, x in top))


def rules(synthetic_path=None, adni_path=None, summary=None):
    lines = ["== Stage 161: label-free crop-pair sharing, image to image (across scans)"]
    if synthetic_path and Path(synthetic_path).exists():
        describe(json.loads(Path(synthetic_path).read_text()), "synthetic (described)", lines, None)
    if adni_path and Path(adni_path).exists():
        rep = json.loads(Path(adni_path).read_text())
        lines.append(f"-- ADNI: {rep['subjects']} subjects; features residualized on acquisition")
        describe(rep["sets"]["ANAT"], "ANAT", lines, "rule K161 (ANAT)")
        describe(rep["sets"]["GEO8"], "GEO8 (described)", lines, None)
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("out", type=Path)
    s.add_argument("--jobs", type=int, default=6)
    a_ = sub.add_parser("adni")
    a_.add_argument("out", type=Path)
    a_.add_argument("work156", type=Path)
    a_.add_argument("--jobs", type=int, default=16)
    r = sub.add_parser("rules")
    r.add_argument("--synthetic", type=Path)
    r.add_argument("--adni", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "synthetic":
        synthetic(a.out, a.jobs)
    elif a.cmd == "adni":
        adni(a.out, a.work156, a.jobs)
    else:
        rules(a.synthetic, a.adni, a.summary)


if __name__ == "__main__":
    main()
