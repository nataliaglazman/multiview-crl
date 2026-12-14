"""Stage 149: the region map read the other way (rules in HANDOFF section 6, written 7 Dec about 14:20).

Each crop reads the code: a kernel ridge regression from the other view's crop features (step A's) to the whitened
code, cross-fitted over 5 folds, one hyperparameter setting shared by every code direction. A crop's subspace U_r is
the span of the code directions it reads at held-out R2 >= .10 (eigenvectors of the residual covariance, relative to
the code's). Step A's pieces and stage 145 step B's intersections, peeling and scores follow unchanged.

  python read_map.py ceiling OUT.json [--jobs 6]       the gate: (a) the true factors, (b) a perfect 10-unit code;
                                                       described: (c) (b) through tanh, step B's map on (b)
  python read_map.py score OUT.json BUNDLE... [--jobs 6]   refuses unless the ceiling passed
  python read_map.py rules CEILING.json OUT.json... [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE145 = HERE.parent / "stage145"
sys.path.insert(0, str(STAGE145))
sys.path.insert(0, str(HERE.parent / "stage137"))

import region_map as R  # noqa: E402

F, G = R.F, R.G
READ_LINE = 0.10
GATE = 4
CARRIED = 8
CARRIED_CROP = 4
SEED = 149


def read_subspace(features, code, line=READ_LINE, seed=0):
    """The code directions the features read at held-out R2 >= line: (basis, R2 of every eigen-direction, residual
    covariance, code covariance). `code` is whitened."""
    from scipy.linalg import eigh
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold

    x = G.standardized(features)
    y = np.asarray(code, np.float64)
    y = y - y.mean(0)
    pred = np.zeros_like(y)
    for train, test in KFold(5, shuffle=True, random_state=seed).split(x):
        fit = GridSearchCV(KernelRidge(kernel="rbf"), G.GRID, cv=3).fit(x[train], y[train])
        pred[test] = fit.predict(x[test])
    resid = y - pred
    e = resid.T @ resid / (len(y) - 1)
    c = np.cov(y, rowvar=False)
    vals, vecs = eigh(e, c)  # vals: the residual share along each direction; ascending
    r2 = 1 - vals
    keep = r2 >= line
    basis = np.linalg.qr(vecs[:, keep])[0] if keep.any() else np.zeros((y.shape[1], 0))
    return basis, r2, e, c


def read_r2(direction, e, c):
    """Held-out R2 at which a crop reads one code direction."""
    return float(1 - direction @ e @ direction / (direction @ c @ direction))


def score_pieces(zw, z, bases, pieces, above, targets):
    rows = []
    for i, (p, d) in enumerate(zip(pieces, R.find_pieces(bases, pieces))):
        t = targets[f"piece{i}"]
        whole = float(np.mean([G.kernel_r2(zw, t[:, j]) for j in range(t.shape[1])]))
        row = {"factors": p["factors"], "dims": int(d.shape[1]), "whole": whole, "part": None, "coverage": None,
               "own": None, "full": None, "purity": None, "recovered": False, "directions": d.tolist()}
        if d.shape[1]:
            code = zw @ d
            part = float(np.mean([G.kernel_r2(code, t[:, j]) for j in range(t.shape[1])]))
            allowed = [G.NAMES.index(f) for f in p["factors"] + above[i]]
            own = float(np.mean([G.kernel_r2(z[:, allowed], code[:, k]) for k in range(code.shape[1])]))
            full = float(np.mean([G.kernel_r2(z, code[:, k]) for k in range(code.shape[1])]))
            row.update(part=part, own=own, full=full, coverage=part / whole if whole >= R.READ else None,
                       purity=own / full if full >= R.READ else None)
            row["recovered"] = R.is_recovered(row)
        rows.append(row)
    return rows


def score_view(zw, z, view, pcs, step_a, targets):
    bases, crops, cov = {}, {}, {}
    for c in F.CROPS:
        basis, r2, e, cc = read_subspace(pcs[f"{c}_{R.OTHER[view]}"], zw)
        bases[c] = basis
        cov[c] = (e, cc)
        crops[c] = {"rank": int(basis.shape[1]), "r2": sorted((float(x) for x in r2), reverse=True)}
    pieces = score_pieces(zw, z, bases, step_a["pieces"], step_a["above"], targets)
    for p in pieces:  # the region-to-code table: the R2 each crop reads the piece's directions at
        d = np.asarray(p["directions"]).reshape(zw.shape[1], -1)
        p["read"] = {c: (float(np.mean([read_r2(d[:, k], *cov[c]) for k in range(d.shape[1])]))
                         if d.shape[1] else None) for c in F.CROPS}
    return {"units": int(zw.shape[1]), "crops": crops, "overlaps": R.overlaps(bases), "pieces": pieces}


def finish(record):
    record["recovered"] = [all(record["views"][v]["pieces"][i]["recovered"] for v in F.VIEWS)
                           for i in range(len(record["views"]["T1"]["pieces"]))]
    return record


def inputs():
    return (F.factors("test"), dict(np.load(R.PCS)), json.loads(R.STEP_A.read_text()),
            dict(np.load(R.TARGETS, allow_pickle=True)))


def score_code(name, family, seed, emb):
    """emb: {view: code} (the same array for both views in the ceiling)."""
    z, pcs, step_a, targets = inputs()
    record = {"bundle": name, "family": family, "seed": seed, "views": {}}
    for view in F.VIEWS:
        zw = R.whiten(emb[view], R.REVISIONS[1])
        record["views"][view] = score_view(zw, z, view, pcs, step_a, targets)
    return finish(record)


def score_bundle(path):
    bundle = np.load(path, allow_pickle=True)
    z = F.factors("test")
    if not np.allclose(np.asarray(bundle["z_content"], np.float64), z, atol=1e-3):
        raise ValueError(f"{path}: its factors are not the bank's test subjects in order")
    name = Path(path).name
    return score_code(name, R.family(name), R.seed_of(Path(path).stem), {v: bundle[R.EMB[v]] for v in F.VIEWS})


def ceiling_codes():
    z = F.factors("test")
    rng = np.random.default_rng(SEED)
    wide = np.column_stack([G.standardized(z), rng.standard_normal((len(z), 3))])
    q = np.linalg.qr(rng.standard_normal((10, 10)))[0]
    b = wide @ q
    return {"a": z, "b": b, "c": np.tanh(G.standardized(b))}


def ceiling_job(key, code):
    if key == "stepB_b":
        z, pcs, step_a, targets = inputs()
        zw = R.whiten(code, R.REVISIONS[1])
        record = {"bundle": "step B's map on (b)", "family": "CEILING_STEPB", "seed": None,
                  "views": {v: R.score_view(zw, z, v, pcs, step_a["pieces"], step_a["above"], targets, False)
                            for v in F.VIEWS}}
        return finish(record)
    return score_code(f"ceiling ({key})", f"CEILING_{key.upper()}", None, {v: code for v in F.VIEWS})


def gate(ceiling):
    """Pieces recovered by both (a) and (b), and whether the gate passes."""
    by = {c["family"]: c for c in ceiling["codes"]}
    a, b = by["CEILING_A"]["recovered"], by["CEILING_B"]["recovered"]
    kept = [x and y for x, y in zip(a, b)]
    return kept, sum(a) >= GATE and sum(b) >= GATE


def run(out, jobs, tasks, fn):
    from joblib import Parallel, delayed

    records = Parallel(n_jobs=jobs, backend="loky")(delayed(fn)(*t) for t in tasks)
    Path(out).write_text(json.dumps({"stage": 149, "codes": records}, indent=1) + "\n")
    return records


def outcome(carried, n, crop=False):
    if n and carried == n:
        return "crop training gives the pieces" if crop else \
            "the whole-view code carries the pieces, found from the images without labels"
    if carried <= n / 2:
        return "it does not"
    return "unresolved"


def rules(ceiling_path, paths, summary=None):
    step_a = json.loads(R.STEP_A.read_text())
    names = [" + ".join(p["factors"]) for p in step_a["pieces"]]
    ceiling = json.loads(Path(ceiling_path).read_text())
    kept, passed = gate(ceiling)
    lines = ["== Stage 149: the region map read the other way (each crop reads the whitened code; held-out R2 >= .10)",
             f"-- step A's pieces: {' | '.join(names)}", "-- the ceiling (gate: at least 4 of 5 in both (a) and (b))"]
    for c in ceiling["codes"]:
        lines.append(f"   {c['bundle']:22s} recovered: "
                     + ", ".join(f"{n} {'yes' if r else 'no'}" for n, r in zip(names, c["recovered"])))
        for v in F.VIEWS:
            if "pieces" not in c["views"][v]:
                continue
            ranks = " ".join(f"{k}{c['views'][v]['crops'][k]['rank']}" for k in F.CROPS)
            dims = " ".join(str(p["dims"]) for p in c["views"][v]["pieces"])
            cov = " ".join("-" if p["coverage"] is None else f"{p['coverage']:.2f}" for p in c["views"][v]["pieces"])
            pur = " ".join("-" if p["purity"] is None else f"{p['purity']:.2f}" for p in c["views"][v]["pieces"])
            lines.append(f"      reading {R.OTHER[v]:5s} crops: ranks {ranks} | dims {dims} | coverage {cov} | "
                         f"purity {pur}")
    lines.append(f"gate: {'passes' if passed else 'fails'}; pieces kept for the rules: "
                 + (", ".join(n for n, k in zip(names, kept) if k) or "none"))
    codes = [c for p in paths for c in json.loads(Path(p).read_text())["codes"]]
    if codes and not passed:
        raise SystemExit("the ceiling failed: no code is read")
    by = {}
    for c in codes:
        by.setdefault(c["family"], []).append(c)
    n = sum(kept)
    if by:
        lines.append("-- pieces recovered (both views), per family")
    for fam in ("M10", "C8", "AE10", "FLOOR", "CROP", "CROP_FLOOR"):
        if fam in by:
            counts = [sum(c["recovered"][i] for c in by[fam]) for i in range(len(names))]
            lines.append(f"   {fam:10s} ({len(by[fam]):2d} codes): " + ", ".join(f"{k} {x}" for k, x in zip(names, counts)))
    for fam, need, label, crop in (("M10", CARRIED, "B2", False), ("CROP", CARRIED_CROP, "C3", True)):
        if fam in by:
            counts = [sum(c["recovered"][i] for c in by[fam]) for i in range(len(names))]
            carried = sum(k >= need for k, keep in zip(counts, kept) if keep)
            lines.append(f"rule {label}: {carried} of {n} pieces the ceiling recovers carried (recovered in at least "
                         f"{need} of {len(by[fam])} {fam} codes): {outcome(carried, n, crop)}")
    per, pair = R.factor_count(step_a)
    if by:
        lines.append("-- per piece, median over codes and views: dims, coverage, purity, whole")
    for fam in by:
        lines.append(f"   {fam}")
        for i, nm in enumerate(names):
            vals = [c["views"][v]["pieces"][i] for c in by[fam] for v in F.VIEWS]
            med = lambda k: np.nanmedian([np.nan if x[k] is None else x[k] for x in vals])  # noqa: E731
            lines.append(f"      {nm:26s} dims {med('dims'):.0f}  coverage {med('coverage'):.2f}  purity "
                         f"{med('purity'):.2f}  whole {med('whole'):.2f}")
    lines.append("-- each crop's rank (median over codes and views) against the factors that show in it (step A)")
    groups = {c["bundle"]: [c] for c in ceiling["codes"]}
    groups.update(by)
    for fam, cs in groups.items():
        ranks = {k: np.median([x["views"][v]["crops"][k]["rank"] for x in cs for v in F.VIEWS]) for k in F.CROPS}
        ov = {k: np.median([x["views"][v]["overlaps"][k] for x in cs for v in F.VIEWS]) for k in pair}
        lines.append(f"   {fam:22s} " + "  ".join(f"{k} {ranks[k]:.0f} ({per[k]})" for k in F.CROPS) + " | "
                     + "  ".join(f"{k} {ov[k]:.0f} ({pair[k]})" for k in pair))
    lines.append("-- the region-to-code table: held-out R2 at which each crop reads the piece's directions "
                 "(median over codes and views; - where the piece has none)")
    for fam, cs in groups.items():
        if "read" not in cs[0]["views"]["T1"]["pieces"][0]:
            continue
        lines.append(f"   {fam}")
        for i, nm in enumerate(names):
            cells = []
            for k in F.CROPS:
                x = [c["views"][v]["pieces"][i]["read"][k] for c in cs for v in F.VIEWS]
                x = [y for y in x if y is not None]
                cells.append(f"{k} {np.median(x):.2f}" if x else f"{k}  -  ")
            lines.append(f"      {nm:26s} " + "  ".join(cells))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("ceiling")
    c.add_argument("out", type=Path)
    c.add_argument("--jobs", type=int, default=6)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("bundles", nargs="+", type=Path)
    s.add_argument("--jobs", type=int, default=6)
    s.add_argument("--ceiling", type=Path, default=HERE / "ceiling.json")
    r = sub.add_parser("rules")
    r.add_argument("ceiling", type=Path)
    r.add_argument("outs", nargs="*", type=Path)
    r.add_argument("--summary", type=Path)
    args = parser.parse_args()
    if args.cmd == "ceiling":
        codes = ceiling_codes()
        tasks = [("a", codes["a"]), ("b", codes["b"]), ("c", codes["c"]), ("stepB_b", codes["b"])]
        run(args.out, args.jobs, tasks, ceiling_job)
    elif args.cmd == "score":
        _, passed = gate(json.loads(args.ceiling.read_text()))
        if not passed:
            sys.exit("the ceiling failed: no code is read (stage 149's rules)")
        run(args.out, args.jobs, [(b,) for b in args.bundles], score_bundle)
    else:
        rules(args.ceiling, args.outs, args.summary)


if __name__ == "__main__":
    main()
