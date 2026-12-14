"""Stage 152 (rules in HANDOFF section 6, written 7 Dec about 18:20, before this code ran): the conditional read map.

Each of step A's pieces is the set of code directions that every crop in its signature reads beyond the crops outside
it, narrowest signature first; each piece then loses the directions of every piece whose signature its own strictly
contains. A read is stage 149's (kernel ridge from the other view's crop features to the whitened code, cross-fitted),
from one crop or from several side by side, with gamma divided by the number of crops. What crop r reads beyond a set B
is the code directions whose held-out R2 rises by .10 or more when r joins B. Scores are stages 145 and 149's.

Crop sets: hand (stage 137's four crops, stage 145's step A) and geometric (stage 151's 16 parcels: part B).

    python cond_map.py parity [--jobs 3]                       stage 149's ceiling records from this code's reads
    python cond_map.py ceiling SET [--jobs 3]                  SET/ceiling.json (rule D1 for hand)
    python cond_map.py score SET OUT BUNDLE... [--jobs 6]      refuses unless the gates passed
    python cond_map.py rules [--summary TXT] [--figure PNG]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE149 = HERE.parent / "stage149"
STAGE151 = HERE.parent / "stage151"
for p in (HERE.parent / "stage137", HERE.parent / "stage145", STAGE149, STAGE151):
    sys.path.insert(0, str(p))

import parcel_map as P  # noqa: E402
import read_map as M  # noqa: E402

R, F, G = M.R, M.F, M.G
LINE = M.READ_LINE
SETS = ("hand", "geometric")
STAGE149_CODES = ("read_map_codes.json", "read_map_c8.json", "read_map_crops.json")
FAMILIES = ("M10", "C8", "AE10", "FLOOR", "CROP", "CROP_FLOOR")


def inputs(name):
    """(test factors, crop features, step A, lattice targets, crop names) of a crop set."""
    z = F.factors("test")
    if name == "hand":
        return (z, dict(np.load(R.PCS)), json.loads(R.STEP_A.read_text()),
                dict(np.load(R.TARGETS, allow_pickle=True)), list(F.CROPS))
    d = STAGE151 / name
    step = json.loads((d / "step_a.json").read_text())
    return (z, dict(np.load(d / "features.npz")), step, dict(np.load(d / "targets.npz", allow_pickle=True)),
            list(step["crops"]))


# ---- reads ----

def grid(k):
    """crop_gate's GRID with gamma divided by the number of crops read side by side (one crop: GRID unchanged)."""
    return {"alpha": list(G.GRID["alpha"]), "gamma": [g / k for g in G.GRID["gamma"]]}


def read(parts, code, seed=0):
    """read_map.read_subspace's fit from one or more crops' features side by side: (residual covariance, code
    covariance)."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV, KFold

    x = np.concatenate([G.standardized(p) for p in parts], 1)
    y = np.asarray(code, np.float64)
    y = y - y.mean(0)
    pred = np.zeros_like(y)
    for train, test in KFold(5, shuffle=True, random_state=seed).split(x):
        fit = GridSearchCV(KernelRidge(kernel="rbf"), grid(len(parts)), cv=3).fit(x[train], y[train])
        pred[test] = fit.predict(x[test])
    resid = y - pred
    return resid.T @ resid / (len(y) - 1), np.cov(y, rowvar=False)


def plain(e, c, line=LINE):
    """read_map.read_subspace's subspace: the directions read at held-out R2 >= line, and every direction's R2."""
    from scipy.linalg import eigh

    vals, vecs = eigh(e, c)
    r2 = 1 - vals
    keep = r2 >= line
    basis = np.linalg.qr(vecs[:, keep])[0] if keep.any() else np.zeros((e.shape[0], 0))
    return basis, r2


def beyond(e_out, e_with, c, line=LINE):
    """The directions whose held-out R2 rises by `line` or more from the read without r (e_out) to the read with r
    (e_with), and every direction's rise, largest first."""
    from scipy.linalg import eigh

    gain, vecs = eigh(e_out - e_with, c)
    keep = gain >= line
    basis = np.linalg.qr(vecs[:, keep])[0] if keep.any() else np.zeros((c.shape[0], 0))
    return basis, gain[::-1]


def needed_sets(crops, pieces):
    """Every crop alone, and for each piece the crops outside its signature, without and with each crop inside it."""
    sets = {frozenset([c]) for c in crops}
    for p in pieces:
        out = frozenset(crops) - set(p["signature"])
        if out:
            sets.add(out)
            sets |= {out | {r} for r in p["signature"]}
    return sets


def label(crops, s):
    return "+".join(c for c in crops if c in s)


def all_reads(zw, feats, view, crops, pieces):
    other = R.OTHER[view]
    order = sorted(needed_sets(crops, pieces), key=lambda s: (len(s), [crops.index(c) for c in crops if c in s]))
    return {s: read([feats[f"{c}_{other}"] for c in crops if c in s], zw) for s in order}


# ---- pieces ----

def outside(crops, piece):
    return frozenset(crops) - set(piece["signature"])


def candidate(reads, crops, piece, line=LINE):
    """The directions common (cos >= .9) to what every crop in the piece's signature reads beyond the crops outside it."""
    out = outside(crops, piece)
    subs = []
    for r in piece["signature"]:
        if out:
            subs.append(beyond(reads[out][0], reads[out | {r}][0], reads[out][1], line)[0])
        else:
            subs.append(plain(*reads[frozenset([r])], line)[0])
    return R.common(subs)


def conditional_pieces(reads, crops, pieces, line=LINE):
    """Per piece (step A's order), its directions: narrowest signature first, each candidate minus the directions of the
    pieces whose signatures its own strictly contains (keeping >= .5 of a direction's length)."""
    found = {}
    for i in sorted(range(len(pieces)), key=lambda i: (len(pieces[i]["signature"]), i)):
        inter = candidate(reads, crops, pieces[i], line)
        mine = set(pieces[i]["signature"])
        narrower = [found[j] for j in found if set(pieces[j]["signature"]) < mine]
        found[i] = R.peel(inter, np.concatenate(narrower, 1) if narrower else np.zeros((inter.shape[0], 0)))
    return [found[i] for i in range(len(pieces))]


def score_rows(zw, z, directions, pieces, above, targets):
    """read_map.score_pieces' rows for given directions."""
    rows = []
    for i, (p, d) in enumerate(zip(pieces, directions)):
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


def mean_gain(d, e_out, e_with, c):
    return float(np.mean([(d[:, k] @ (e_out - e_with) @ d[:, k]) / (d[:, k] @ c @ d[:, k]) for k in range(d.shape[1])]))


def profile(d, reads, crops, piece):
    """What each crop of the signature adds beyond the crops outside it along the piece's directions, and the plain
    read of every crop (stage 149's table)."""
    if not d.shape[1]:
        return None, None
    out = outside(crops, piece)
    added = {}
    for r in piece["signature"]:
        if out:
            added[r] = mean_gain(d, reads[out][0], reads[out | {r}][0], reads[out][1])
        else:
            added[r] = float(np.mean([M.read_r2(d[:, k], *reads[frozenset([r])]) for k in range(d.shape[1])]))
    read_all = {c: float(np.mean([M.read_r2(d[:, k], *reads[frozenset([c])]) for k in range(d.shape[1])]))
                for c in crops}
    return added, read_all


def view_record(zw, z, view, feats, step, targets, crops, mode):
    """mode 'conditional' (this stage's map) or 'stage149' (read_map.score_view from this code's reads)."""
    reads = all_reads(zw, feats, view, crops, step["pieces"] if mode == "conditional" else [])
    singles = {c: plain(*reads[frozenset([c])]) for c in crops}
    bases = {c: singles[c][0] for c in crops}
    record = {"units": int(zw.shape[1]),
              "crops": {c: {"rank": int(singles[c][0].shape[1]), "r2": sorted((float(x) for x in singles[c][1]),
                                                                            reverse=True)} for c in crops},
              "overlaps": R.overlaps(bases)}
    if mode == "stage149":
        pieces = M.score_pieces(zw, z, bases, step["pieces"], step["above"], targets)
        for p in pieces:
            d = np.asarray(p["directions"]).reshape(zw.shape[1], -1)
            p["read"] = {c: (float(np.mean([M.read_r2(d[:, k], *reads[frozenset([c])]) for k in range(d.shape[1])]))
                             if d.shape[1] else None) for c in crops}
        record["pieces"] = pieces
        return record
    directions = conditional_pieces(reads, crops, step["pieces"])
    rows = score_rows(zw, z, directions, step["pieces"], step["above"], targets)
    for row, p, d in zip(rows, step["pieces"], directions):
        row["added"], row["read"] = profile(d, reads, crops, p)
    record["pieces"] = rows
    record["reads"] = {label(crops, s): sorted((float(x) for x in plain(e, c)[1]), reverse=True)
                       for s, (e, c) in reads.items()}
    return record


def mechanism(zw, step, targets, rows, previous):
    """Kernel R2 of ventricle's lattice target from brain's piece, stage 149's against this map's."""
    names = [p["factors"] for p in step["pieces"]]
    ib, iv = names.index(["brain"]), names.index(["ventricle"])
    t = targets[f"piece{iv}"][:, 0]
    out = {}
    for key, rws in (("stage149", previous), ("conditional", rows)):
        d = np.asarray(rws[ib]["directions"]).reshape(zw.shape[1], -1)
        out[key] = {"dims": int(d.shape[1]), "r2": G.kernel_r2(zw @ d, t) if d.shape[1] else None}
    return out


def score_code(name, family, seed, emb, crop_set, mode="conditional", previous=None):
    z, feats, step, targets, crops = inputs(crop_set)
    record = {"bundle": name, "family": family, "seed": seed, "set": crop_set, "mode": mode, "views": {}}
    for view in F.VIEWS:
        zw = R.whiten(emb[view], R.REVISIONS[1])
        v = view_record(zw, z, view, feats, step, targets, crops, mode)
        if previous is not None:
            v["mechanism"] = mechanism(zw, step, targets, v["pieces"], previous["views"][view]["pieces"])
        record["views"][view] = v
    return M.finish(record)


def score_bundle(path, crop_set, previous):
    bundle = np.load(path, allow_pickle=True)
    if not np.allclose(np.asarray(bundle["z_content"], np.float64), F.factors("test"), atol=1e-3):
        raise ValueError(f"{path}: its factors are not the bank's test subjects in order")
    name = Path(path).name
    return score_code(name, R.family(name), R.seed_of(Path(path).stem), {v: bundle[R.EMB[v]] for v in F.VIEWS},
                      crop_set, previous=previous)


def ceiling_job(key, code, crop_set, mode):
    return score_code(f"ceiling ({key})", f"CEILING_{key.upper()}", None, {v: code for v in F.VIEWS}, crop_set, mode)


def run(out, jobs, tasks, fn):
    from joblib import Parallel, delayed

    records = Parallel(n_jobs=jobs, backend="loky")(delayed(fn)(*t) for t in tasks)
    Path(out).parent.mkdir(exist_ok=True)
    Path(out).write_text(json.dumps({"stage": 152, "codes": records}, indent=1) + "\n")
    return records


# ---- gates and rules ----

def gate(ceiling):
    """(pieces both (a) and (b) recover, the gate passes, every piece recovered in both)."""
    by = {c["family"]: c for c in ceiling["codes"]}
    a, b = by["CEILING_A"]["recovered"], by["CEILING_B"]["recovered"]
    need = P.needed(len(a))
    return [x and y for x, y in zip(a, b)], sum(a) >= need and sum(b) >= need, all(a) and all(b)


def rule_d1(passed, fixed):
    if fixed:
        return "conditioning fixes the map"
    if passed:
        return "it passes the gate as stage 149's map did, but does not fix it"
    return "the conditional map fails its ceiling: no code is read"


def passed_file(path, marker):
    """The file's last non-empty line starts with `marker`."""
    lines = path.read_text().strip().splitlines() if path.exists() else []
    return bool(lines) and lines[-1].startswith(marker)


def ceiling_path(crop_set):
    return HERE / crop_set / "ceiling.json"


def check_gates(crop_set):
    if not passed_file(HERE / "hand" / "parity.txt", "parity: passes"):
        sys.exit("the parity check has not passed: nothing is scored (stage 152 rules)")
    if not passed_file(HERE / "test.txt", "OK"):
        sys.exit("the toy test has not passed: nothing is scored (stage 152 rules)")
    if crop_set != "hand" and not gate(json.loads(ceiling_path("hand").read_text()))[1]:
        sys.exit("part A's gate did not pass: part B does not run (stage 152 rules)")


def parity(jobs):
    """This code's reads must give stage 149's single-crop reads and, with stage 149's pieces and peeling, its ceiling
    records."""
    codes = M.ceiling_codes()
    records = run(HERE / "hand" / "parity.json", jobs, [(k, codes[k], "hand", "stage149") for k in ("a", "b", "c")],
                  ceiling_job)
    old = {c["family"]: c for c in json.loads((STAGE149 / "ceiling.json").read_text())["codes"]}
    lines = []
    for rec in records:
        ref = old[rec["family"]]
        for v in F.VIEWS:
            bad = P.compare(rec["views"][v]["crops"], ref["views"][v]["crops"], f"{rec['family']}.{v}.crops")
            lines.append(f"{rec['family']} {v} single-crop reads: "
                         + ("match" if not bad else f"{len(bad)} mismatches, first {bad[:3]}"))
        bad = P.compare({k: rec[k] for k in ("recovered", "views")}, {k: ref[k] for k in ("recovered", "views")},
                        rec["family"])
        lines.append(f"{rec['family']} stage 149's records: " + ("match" if not bad else
                                                                  f"{len(bad)} mismatches, first {bad[:3]}"))
    ok = all(line.endswith("match") for line in lines)
    lines.append(f"parity: {'passes' if ok else 'FAILS: nothing is scored until it passes (stage 152 rules)'}")
    text = "\n".join(lines)
    print(text)
    (HERE / "hand" / "parity.txt").write_text(text + "\n")
    return ok


def previous_records():
    """Stage 149's records by bundle name (its codes, C8 and crop codes)."""
    out = {}
    for f in STAGE149_CODES:
        if (STAGE149 / f).exists():
            out.update({c["bundle"]: c for c in json.loads((STAGE149 / f).read_text())["codes"]})
    return out


def counts(codes, n):
    by = {}
    for c in codes:
        by.setdefault(c["family"], []).append(c)
    return by, {fam: [sum(c["recovered"][i] for c in cs) for i in range(n)] for fam, cs in by.items()}


def med(rows, key):
    x = [np.nan if r[key] is None else r[key] for r in rows]
    return float(np.nanmedian(x)) if not np.all(np.isnan(x)) else float("nan")


def cell(cs, i, key, crop):
    """'crop median' of piece i's `key` table over codes and views, or 'crop  -  ' where no code has it."""
    x = [c["views"][v]["pieces"][i][key][crop] for c in cs for v in F.VIEWS
         if c["views"][v]["pieces"][i].get(key) and c["views"][v]["pieces"][i][key].get(crop) is not None]
    return f"{crop} {np.median(x):.2f}" if x else f"{crop}  -  "


def ceiling_lines(ceiling, names, lines, previous=None):
    prev = {c["family"]: c for c in previous["codes"]} if previous else {}
    for c in ceiling["codes"]:
        old = prev.get(c["family"])
        lines.append(f"   {c['bundle']:14s} recovered: " + ", ".join(
            f"{n} {'yes' if r else 'no'}" + (f" [{'yes' if o else 'no'}]" if old else "")
            for n, r, o in zip(names, c["recovered"], old["recovered"] if old else c["recovered"])))
        for v in F.VIEWS:
            ps = c["views"][v]["pieces"]
            dims = " ".join(str(p["dims"]) for p in ps)
            cov = " ".join("-" if p["coverage"] is None else f"{p['coverage']:.2f}" for p in ps)
            pur = " ".join("-" if p["purity"] is None else f"{p['purity']:.2f}" for p in ps)
            lines.append(f"      reading {R.OTHER[v]:5s} crops: dims {dims} | coverage {cov} | purity {pur}")


def part_a(lines):
    step = json.loads(R.STEP_A.read_text())
    names = [" + ".join(p["factors"]) for p in step["pieces"]]
    lines.append(f"-- step A's pieces: {' | '.join(names)}")
    if not ceiling_path("hand").exists():
        lines.append("-- the ceiling has not run")
        return
    ceiling = json.loads(ceiling_path("hand").read_text())
    kept, passed, fixed = gate(ceiling)
    lines.append("-- the ceiling (gate: at least 4 of 5 in both views, in both (a) and (b)); stage 149's map in brackets")
    ceiling_lines(ceiling, names, lines, json.loads((STAGE149 / "ceiling.json").read_text()))
    lines.append(f"rule D1: {rule_d1(passed, fixed)}; pieces kept for rule D2: "
                 + (", ".join(n for n, k in zip(names, kept) if k) or "none"))
    if not passed:
        return
    codes = [c for f in ("codes.json", "crops.json") if (HERE / "hand" / f).exists()
             for c in json.loads((HERE / "hand" / f).read_text())["codes"]]
    if not codes:
        return
    old = list(previous_records().values())
    by, now = counts(codes, len(names))
    _, then = counts(old, len(names))
    lines.append("-- pieces recovered (both views), per family; stage 149's map in brackets")
    for fam in FAMILIES:
        if fam in by:
            lines.append(f"   {fam:10s} ({len(by[fam]):2d} codes): " + ", ".join(
                f"{n} {x} [{y}]" for n, x, y in zip(names, now[fam], then.get(fam, ["-"] * len(names)))))
    if "M10" in by:
        n = sum(kept)
        carried = [i for i, (k, x) in enumerate(zip(kept, now["M10"])) if k and x >= M.CARRIED]
        marked = [names[i] for i in carried if now.get("FLOOR", [0] * len(names))[i] >= 2]
        lines.append(f"rule D2: {len(carried)} of {n} pieces the ceiling recovers carried (recovered in at least "
                     f"{M.CARRIED} of {len(by['M10'])} M10 codes): {M.outcome(len(carried), n)}"
                     + (f"; marked (the floor also recovers it, no evidence of training): {', '.join(marked)}"
                        if marked else ""))
    if "CROP" in by:
        n = sum(kept)
        carried = sum(1 for k, x in zip(kept, now["CROP"]) if k and x >= M.CARRIED_CROP)
        lines.append(f"described: C3's count under this map: {carried} of {n} carried (recovered in at least "
                     f"{M.CARRIED_CROP} of {len(by['CROP'])} crop codes): {M.outcome(carried, n, crop=True)}")
    old_by, _ = counts(old, len(names))
    lines.append("-- per piece, median over codes and views: dims, coverage, purity (stage 149's map in brackets)")
    for fam in FAMILIES:
        if fam not in by:
            continue
        lines.append(f"   {fam}")
        for i, nm in enumerate(names):
            rows = [c["views"][v]["pieces"][i] for c in by[fam] for v in F.VIEWS]
            prev = [c["views"][v]["pieces"][i] for c in old_by.get(fam, []) for v in F.VIEWS]
            cells = [f"{k[:3] if k != 'coverage' else 'cov'} {med(rows, k):.2f}" + (f" [{med(prev, k):.2f}]" if prev else "")
                     for k in ("dims", "coverage", "purity")]
            lines.append(f"      {nm:26s} " + "  ".join(cells))
    if "M10" in by:
        lines.append("-- M10 codes that change (pieces recovered: this map | stage 149's)")
        prev = previous_records()
        for c in sorted(by["M10"], key=lambda c: c["seed"]):
            p = prev.get(c["bundle"])
            if p and p["recovered"] != c["recovered"]:
                lines.append(f"   s{c['seed']}: " + ", ".join(f"{n} {'yes' if x else 'no'}|{'yes' if y else 'no'}"
                                                         for n, x, y in zip(names, c["recovered"], p["recovered"])
                                                         if x != y))
    crops = list(F.CROPS)
    lines.append("-- the conditional region-to-code table: per piece, the R2 each crop of its signature adds beyond the "
                 "crops outside it | the plain read of every crop (median over codes and views)")
    groups = {c["bundle"]: [c] for c in ceiling["codes"]}
    groups.update(by)
    for fam, cs in groups.items():
        lines.append(f"   {fam}")
        for i, nm in enumerate(names):
            added = "  ".join(cell(cs, i, "added", r) for r in step["pieces"][i]["signature"])
            reads = "  ".join(cell(cs, i, "read", k) for k in crops)
            lines.append(f"      {nm:26s} adds: {added:30s} | reads: {reads}")
    mech = [c["views"][v]["mechanism"] for c in by.get("M10", []) for v in F.VIEWS
            if "mechanism" in c["views"][v] and c["views"][v]["mechanism"]["stage149"]["dims"] == 2]
    if mech:
        old_r2 = [m["stage149"]["r2"] for m in mech]
        new_r2 = [m["conditional"]["r2"] for m in mech if m["conditional"]["r2"] is not None]
        lines.append(f"-- the mechanism check: in the {len(mech)} M10 code-views where stage 149's brain piece has 2 "
                     f"directions, ventricle's target is read from it at median {np.median(old_r2):.2f}; from this "
                     f"map's brain piece at median {np.median(new_r2) if new_r2 else float('nan'):.2f} "
                     f"(dims {np.median([m['conditional']['dims'] for m in mech]):.0f})")


def part_b(lines, figure_path=None):
    step = json.loads((STAGE151 / "geometric" / "step_a.json").read_text())
    names = [" + ".join(p["factors"]) for p in step["pieces"]]
    lines.append(f"== Part B: stage 151's 16 geometric parcels; step A's pieces: {' | '.join(names)}")
    if not ceiling_path("geometric").exists():
        lines.append("-- not run (part A's gate did not pass, or not yet)")
        return
    ceiling = json.loads(ceiling_path("geometric").read_text())
    kept, passed, _ = gate(ceiling)
    lines.append(f"-- the ceiling (gate: at least {P.needed(len(names))} of {len(names)} in both views, in both (a) and "
                 "(b)); stage 151's map in brackets")
    old = STAGE151 / "geometric" / "ceiling.json"
    ceiling_lines(ceiling, names, lines, json.loads(old.read_text()) if old.exists() else None)
    lines.append("gate: " + ("passes" if passed else "fails: the conditional map fails its ceiling on these parcels")
                 + "; pieces kept for rule D2p: " + (", ".join(n for n, k in zip(names, kept) if k) or "none"))
    codes = json.loads((HERE / "geometric" / "codes.json").read_text())["codes"] \
        if (HERE / "geometric" / "codes.json").exists() else []
    by, now = counts(codes, len(names))
    for fam in ("M10", "FLOOR"):
        if fam in by:
            lines.append(f"   {fam:10s} ({len(by[fam]):2d} codes): " + ", ".join(f"{n} {x}" for n, x in zip(names, now[fam])))
    if "M10" in by:
        n = sum(kept)
        carried = [i for i, (k, x) in enumerate(zip(kept, now["M10"])) if k and x >= M.CARRIED]
        marked = [names[i] for i in carried if now.get("FLOOR", [0] * len(names))[i] >= 2]
        lines.append(f"rule D2p: {len(carried)} of {n} pieces the ceiling recovers carried (recovered in at least "
                     f"{M.CARRIED} of {len(by['M10'])} M10 codes): {M.outcome(len(carried), n)}"
                     + (f"; marked (the floor also recovers it, no evidence of training): {', '.join(marked)}"
                        if marked else ""))
    if figure_path:
        sig = {nm: p["signature"] for nm, p in zip(names, step["pieces"])}

        def table(cs):
            out = {}
            for i, nm in enumerate(names):
                out[nm] = {}
                for c in step["crops"]:
                    x = [k["views"][v]["pieces"][i]["read"][c] for k in cs for v in F.VIEWS
                         if k["views"][v]["pieces"][i]["read"]
                         and k["views"][v]["pieces"][i]["read"][c] is not None]
                    out[nm][c] = float(np.median(x)) if x else np.nan
            return out

        sources = [("step A: unique R2 (lower view)",
                    {nm: {c: float(np.mean([P.lower(step["regions"], c, f) for f in p["factors"]])) for c in step["crops"]}
                     for nm, p in zip(names, step["pieces"])}, sig),
                   ("ceiling (a): parcel reads piece", table([c for c in ceiling["codes"] if c["family"] == "CEILING_A"]),
                    sig)]
        if "M10" in by:
            sources.append(("M10, median of 10: parcel reads piece", table(by["M10"]), sig))
        P.figure(step, sources, Path(figure_path))


def rules(summary=None, figure_path=None):
    lines = ["== Stage 152: the conditional read map (each piece = what every crop in its signature reads beyond the "
             "crops outside it; narrower pieces peeled out of wider ones)"]
    for path, label_ in ((HERE / "test.txt", "toy test: "), (HERE / "hand" / "parity.txt", "")):
        if path.exists():
            lines.append(f"-- {label_}{path.read_text().strip().splitlines()[-1]}")
    part_a(lines)
    part_b(lines, figure_path)
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parity")
    p.add_argument("--jobs", type=int, default=3)
    c = sub.add_parser("ceiling")
    c.add_argument("set", choices=SETS)
    c.add_argument("--jobs", type=int, default=3)
    s = sub.add_parser("score")
    s.add_argument("set", choices=SETS)
    s.add_argument("out", type=Path)
    s.add_argument("bundles", nargs="+", type=Path)
    s.add_argument("--jobs", type=int, default=6)
    r = sub.add_parser("rules")
    r.add_argument("--summary", type=Path)
    r.add_argument("--figure", type=Path)
    args = parser.parse_args()
    if args.cmd == "parity":
        sys.exit(0 if parity(args.jobs) else 1)
    elif args.cmd == "ceiling":
        check_gates(args.set)
        codes = M.ceiling_codes()
        run(ceiling_path(args.set), args.jobs, [(k, codes[k], args.set, "conditional") for k in ("a", "b", "c")],
            ceiling_job)
    elif args.cmd == "score":
        check_gates(args.set)
        if not gate(json.loads(ceiling_path(args.set).read_text()))[1]:
            sys.exit("the ceiling failed: no code is read (stage 152 rules)")
        prev = previous_records() if args.set == "hand" else {}
        run(args.out, args.jobs, [(b, args.set, prev.get(Path(b).name)) for b in args.bundles], score_bundle)
    else:
        rules(args.summary, args.figure)


if __name__ == "__main__":
    main()
