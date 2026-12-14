"""Stage 145, step B (rules in HANDOFF section 6, written 7 Dec about 11:10, before this code ran): the code's region
map. Which part of a trained code does each of stage 137's crops depend on, and do the overlaps of those parts give the
pieces step A predicts? No training; labels only score.

Per code and view, the code is reduced to its principal components above 1% of its variance and whitened. For each
crop, a reduced-rank regression from the T1 code to the FLAIR crop's 64 components (from the FLAIR code to the T1
crop's), so only what the two views share can be predicted. Its rank is the smallest whose held-out R2 (5 folds,
variance-weighted over the 64 components) is within .005 of the best rank's; U_r is that fit's row space in the code.

Pieces without labels: for each of step A's pieces, widest signature first, the directions common to U_r of every crop
in its signature (principal cosines >= .9), minus their projection onto the pieces above it (signatures strictly
containing its own); directions keeping at least half their length stay, and the piece's code is the code on them.

Scores, the only place labels enter, per piece and view:
  coverage  kernel R2 of the piece's lattice targets (step A) from the piece's code, over the same from the whole code;
            at least .70. A piece the whole code reads below .10 counts as not recovered.
  purity    kernel R2 of the piece's code from its own factors and those of the pieces above it, over the same from
            all seven; at least .80.
A piece is recovered in a code when both hold in both views. Rule B: a piece is carried if recovered in at least 8 of
the 10 M10 codes; every piece carried works, half or fewer fails.

    python region_map.py pcs
    python region_map.py score OUT_JSON BUNDLE... [--jobs 6] [--map-only]
    python region_map.py rules OUT_JSON... [--summary TXT]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage137"))
import crop_gate as G  # noqa: E402
import factor_map as F  # noqa: E402

PCS = HERE / "crop_pcs.npz"
STEP_A = HERE / "factor_map.json"
TARGETS = HERE / "targets.npz"
VARIANCE, TOLERANCE, COSINE, KEEP = 0.01, 0.005, 0.9, 0.5
# Revision 1 (HANDOFF section 6, after the as-written result): every component above numerical zero, since the 1% cut
# dropped components that hold own parts the codes carry.
NUMERICAL = 1e-9
REVISIONS = {0: VARIANCE, 1: NUMERICAL}
COVERAGE, PURITY, READ = 0.70, 0.80, 0.10
CARRIED = 8
CARRIED_CROP = 4  # rule C2: of the five crop-trained runs
OTHER = {"T1": "FLAIR", "FLAIR": "T1"}
EMB = {"T1": "emb_view1", "FLAIR": "emb_view2"}
# Stage 111's summary.txt: the 8-unit recipe (stage 76 B) fails the linear hold rule at these seeds.
C8_FAILS = (7, 8, 9, 14, 15)


def crop_pcs(path=PCS):
    masks = G.masks(revision=1)
    np.savez(path, **{f"{c}_{v}": G.crop_features(G.VIEWS[v], masks[c], "test") for c in F.CROPS for v in F.VIEWS})


def whiten(z, variance=VARIANCE):
    z = np.asarray(z, np.float64)
    z = z - z.mean(0)
    vals, vecs = np.linalg.eigh(np.cov(z, rowvar=False))
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    keep = vals >= variance * vals.sum()
    return z @ vecs[:, keep] / np.sqrt(vals[keep])


def rrr_fit(z, y):
    """Ordinary least squares and the right singular vectors of its fitted values (both centred)."""
    b, *_ = np.linalg.lstsq(z, y, rcond=None)
    _, _, vt = np.linalg.svd(z @ b, full_matrices=False)
    return b, vt


def rrr_rank(z, y, folds=5, seed=0, tolerance=TOLERANCE):
    """Held-out R2 (variance-weighted over y's columns) at every rank, and the smallest rank within `tolerance` of
    the best."""
    from sklearn.model_selection import KFold

    k = z.shape[1]
    sse, sst = np.zeros(k), 0.0
    for train, held in KFold(folds, shuffle=True, random_state=seed).split(z):
        mz, my = z[train].mean(0), y[train].mean(0)
        b, vt = rrr_fit(z[train] - mz, y[train] - my)
        base = y[held] - my
        sst += float((base ** 2).sum())
        fitted = (z[held] - mz) @ b
        for q in range(1, k + 1):
            v = vt[:q].T
            sse[q - 1] += float(((base - fitted @ v @ v.T) ** 2).sum())
    r2 = 1 - sse / sst
    rank = int(np.argmax(r2 >= r2.max() - tolerance)) + 1
    return r2, rank


def subspace(z, y, rank):
    """An orthonormal basis of the code directions a rank-`rank` fit of y on z uses."""
    b, vt = rrr_fit(z - z.mean(0), y - y.mean(0))
    u, s, _ = np.linalg.svd(b @ vt[:rank].T, full_matrices=False)
    return u[:, s > 1e-9 * max(s.max(), 1e-300)]


def common(bases, cosine=COSINE):
    """The directions common to every subspace, by principal angles, one subspace at a time."""
    current = bases[0]
    for other in bases[1:]:
        if current.shape[1] == 0 or other.shape[1] == 0:
            return np.zeros((current.shape[0], 0))
        p, s, _ = np.linalg.svd(current.T @ other, full_matrices=False)
        current = current @ p[:, s >= cosine]
    return current


def peel(directions, above, keep=KEEP):
    """The directions minus their projection on span(above); those keeping at least `keep` of their length."""
    if directions.shape[1] == 0:
        return directions
    if above.shape[1]:
        u, s, _ = np.linalg.svd(above, full_matrices=False)
        a = u[:, s > 1e-9]
        directions = directions - a @ (a.T @ directions)
    u, s, _ = np.linalg.svd(directions, full_matrices=False)
    return u[:, s >= keep]


def find_pieces(bases, pieces):
    """Per step A piece (widest signature first), its directions in the code."""
    found = []
    for i, p in enumerate(pieces):
        inter = common([bases[c] for c in p["signature"]])
        mine = set(p["signature"])
        up = [found[j] for j, q in enumerate(pieces[:i]) if set(q["signature"]) > mine]
        found.append(peel(inter, np.concatenate(up, 1) if up else np.zeros((inter.shape[0], 0))))
    return found


def overlaps(bases, cosine=COSINE):
    names = list(bases)
    out = {}
    for i, r in enumerate(names):
        for s in names[i + 1:]:
            if bases[r].shape[1] and bases[s].shape[1]:
                cos = np.linalg.svd(bases[r].T @ bases[s], compute_uv=False)
                out[f"{r}-{s}"] = int((cos >= cosine).sum())
            else:
                out[f"{r}-{s}"] = 0
    return out


def family(name):
    if "crop" in name:
        return "CROP_FLOOR" if "floor" in name else "CROP"
    for key, label in (("floor", "FLOOR"), ("ae_recon", "AE10"), ("_c32_", "C32"), ("_c10_", "M10"), ("_c8_", "C8")):
        if key in name:
            return label
    return "other"


def seed_of(name):
    m = re.search(r"_s(\d+)(?:\.npz)?$", name)
    return int(m.group(1)) if m else None


def is_recovered(row):
    """Coverage and purity both reached, each defined only where its denominator (the whole code's reading of the
    targets, and the seven factors' reading of the piece's code) is at least READ."""
    return bool(row["coverage"] is not None and row["coverage"] >= COVERAGE and row["full"] is not None
                and row["full"] >= READ and row["purity"] is not None and row["purity"] >= PURITY)


def score_view(zw, z, view, pcs, pieces, above, targets, map_only):
    bases, crops = {}, {}
    for c in F.CROPS:
        y = pcs[f"{c}_{OTHER[view]}"]
        r2, rank = rrr_rank(zw, y)
        bases[c] = subspace(zw, y, rank)
        crops[c] = {"r2": [float(x) for x in r2], "rank": rank, "r2_at_rank": float(r2[rank - 1])}
    out = {"units": int(zw.shape[1]), "crops": crops, "overlaps": overlaps(bases)}
    if map_only:
        return out
    rows = []
    for i, (p, d) in enumerate(zip(pieces, find_pieces(bases, pieces))):
        t = targets[f"piece{i}"]
        whole = float(np.mean([G.kernel_r2(zw, t[:, j]) for j in range(t.shape[1])]))
        row = {"factors": p["factors"], "dims": int(d.shape[1]), "whole": whole, "part": None, "coverage": None,
               "own": None, "full": None, "purity": None, "recovered": False}
        if d.shape[1]:
            code = zw @ d
            part = float(np.mean([G.kernel_r2(code, t[:, j]) for j in range(t.shape[1])]))
            allowed = [G.NAMES.index(f) for f in p["factors"] + above[i]]
            own = float(np.mean([G.kernel_r2(z[:, allowed], code[:, k]) for k in range(code.shape[1])]))
            full = float(np.mean([G.kernel_r2(z, code[:, k]) for k in range(code.shape[1])]))
            coverage = part / whole if whole >= READ else None
            purity = own / full if full >= READ else None
            row.update(part=part, coverage=coverage, own=own, full=full, purity=purity)
            row["recovered"] = is_recovered(row)
        rows.append(row)
    out["pieces"] = rows
    return out


def score_one(path, map_only, revision=0):
    bundle = np.load(path, allow_pickle=True)
    z = F.factors("test")
    if not np.allclose(np.asarray(bundle["z_content"], np.float64), z, atol=1e-3):
        raise ValueError(f"{path}: its factors are not the bank's test subjects in order")
    pcs = dict(np.load(PCS))
    step_a = json.loads(STEP_A.read_text())
    targets = dict(np.load(TARGETS, allow_pickle=True))
    name = Path(path).name
    record = {"bundle": name, "family": family(name), "seed": seed_of(Path(path).stem), "revision": revision,
              "views": {}}
    for view in F.VIEWS:
        zw = whiten(bundle[EMB[view]], REVISIONS[revision])
        v = score_view(zw, z, view, pcs, step_a["pieces"], step_a["above"], targets, map_only)
        if not map_only:
            own = np.asarray(bundle["z_own"], np.float64)
            v["own_parts"] = {f: G.kernel_r2(zw, own[:, j]) for j, f in enumerate(G.NAMES)}
        record["views"][view] = v
    if not map_only:
        record["recovered"] = [all(record["views"][v]["pieces"][i]["recovered"] for v in F.VIEWS)
                               for i in range(len(step_a["pieces"]))]
    return record


def run(out, bundles, jobs, map_only, revision=0):
    from joblib import Parallel, delayed

    records = Parallel(n_jobs=jobs, backend="loky")(delayed(score_one)(b, map_only, revision) for b in bundles)
    Path(out).write_text(json.dumps({"map_only": map_only, "revision": revision, "codes": records}, indent=1) + "\n")


def rule_b(carried, n_pieces):
    if carried == n_pieces:
        return "the whole-view code carries the pieces, found from the image without labels"
    if carried <= n_pieces / 2:
        return "it does not"
    return "unresolved"


def factor_count(step_a):
    """Per crop, the number of factors that show in it; per pair of crops, the number that show in both."""
    sig = step_a["signatures"]
    per = {c: sum(c in sig[f] for f in G.NAMES) for c in F.CROPS}
    pair = {}
    for i, r in enumerate(F.CROPS):
        for s in F.CROPS[i + 1:]:
            pair[f"{r}-{s}"] = sum(r in sig[f] and s in sig[f] for f in G.NAMES)
    return per, pair


def rules(paths, summary=None):
    step_a = json.loads(STEP_A.read_text())
    pieces = step_a["pieces"]
    revisions = {json.loads(Path(p).read_text()).get("revision", 0) for p in paths}
    if len(revisions) != 1:
        raise SystemExit(f"these scores mix revisions {sorted(revisions)}: read each revision on its own")
    revision = revisions.pop()
    codes = [c for p in paths for c in json.loads(Path(p).read_text())["codes"]]
    for c in codes:  # the recovery rule applied here too, so every JSON is read by the same rule
        if "pieces" in c["views"]["T1"]:
            c["recovered"] = [all(is_recovered(c["views"][v]["pieces"][i]) for v in F.VIEWS)
                              for i in range(len(pieces))]
    by = {}
    for c in codes:
        by.setdefault(c["family"], []).append(c)
    for fam in by:
        by[fam].sort(key=lambda c: c["seed"] if c["seed"] is not None else -1)
    names = [" + ".join(p["factors"]) for p in pieces]
    cut = "components above 1% of the variance (as written)" if revision == 0 else \
        "every component above numerical zero (revision 1)"
    lines = ["== Stage 145, step B: the code's region map (test subjects; each crop of the other view regressed on "
             f"the whole code, whitened on {cut})", f"-- step A's pieces: {' | '.join(names)}"]
    lines.append("-- pieces recovered (both views), per family")
    for fam in ("M10", "C8", "AE10", "FLOOR", "CROP", "CROP_FLOOR"):
        if fam not in by or "recovered" not in by[fam][0]:
            continue
        counts = [sum(c["recovered"][i] for c in by[fam]) for i in range(len(pieces))]
        lines.append(f"   {fam:6s} ({len(by[fam]):2d} codes): "
                     + ", ".join(f"{n} {k}" for n, k in zip(names, counts)))
    if "M10" in by:
        counts = [sum(c["recovered"][i] for c in by["M10"]) for i in range(len(pieces))]
        carried = sum(k >= CARRIED for k in counts)
        lines.append(f"rule B: {carried} of {len(pieces)} pieces carried (recovered in at least {CARRIED} of "
                     f"{len(by['M10'])} M10 codes): {rule_b(carried, len(pieces))}")
    if "CROP" in by and "recovered" in by["CROP"][0]:
        counts = [sum(c["recovered"][i] for c in by["CROP"]) for i in range(len(pieces))]
        carried = sum(k >= CARRIED_CROP for k in counts)
        lines.append(f"rule C2: {carried} of {len(pieces)} pieces carried (recovered in at least {CARRIED_CROP} of "
                     f"{len(by['CROP'])} crop codes): {rule_b(carried, len(pieces))}")
    lines.append("-- per piece, median over codes and views: dims, coverage, purity (M10)")
    if "M10" in by:
        for i, n in enumerate(names):
            vals = [c["views"][v]["pieces"][i] for c in by["M10"] for v in F.VIEWS]
            med = lambda k: np.nanmedian([np.nan if x[k] is None else x[k] for x in vals])  # noqa: E731
            lines.append(f"   {n:28s} dims {med('dims'):.0f}  coverage {med('coverage'):.2f}  "
                         f"purity {med('purity'):.2f}  whole {med('whole'):.2f}")
    per, pair = factor_count(step_a)
    lines.append("-- each crop's rank (median over codes and views) against the factors that show in it (step A)")
    for fam in sorted(by):
        ranks = {c: np.median([x["views"][v]["crops"][c]["rank"] for x in by[fam] for v in F.VIEWS])
                 for c in F.CROPS}
        lines.append(f"   {fam:6s} " + "  ".join(f"{c} {ranks[c]:.0f} ({per[c]})" for c in F.CROPS))
    lines.append("-- overlaps of the crops' subspaces (median dims) against step A's shared factors")
    for fam in sorted(by):
        ov = {k: np.median([x["views"][v]["overlaps"][k] for x in by[fam] for v in F.VIEWS]) for k in pair}
        lines.append(f"   {fam:6s} " + "  ".join(f"{k} {ov[k]:.0f} ({pair[k]})" for k in pair))
    if "C32" in by:
        ref = {(c, v): max(x["views"][v]["crops"][c]["r2_at_rank"] for x in by["C32"]) for c in F.CROPS
               for v in F.VIEWS}
        lines.append("-- the regional deficit: 1 - held-out R2 over the best 32-unit code's, mean of the two views")
        sig_u = {f: {c: min(step_a["regions"][c][v]["unique"][f] for v in F.VIEWS) for c in F.CROPS}
                 for f in G.NAMES}
        hits = {}
        for fam in ("M10", "C8", "AE10", "FLOOR", "CROP"):
            for x in by.get(fam, []):
                deficit = {c: float(np.mean([1 - x["views"][v]["crops"][c]["r2_at_rank"] / ref[(c, v)]
                                             for v in F.VIEWS])) for c in F.CROPS}
                text = "  ".join(f"{c} {deficit[c]:+.2f}" for c in F.CROPS)
                extra = ""
                if "own_parts" in x["views"]["T1"]:
                    own = {f: np.mean([x["views"][v]["own_parts"][f] for v in F.VIEWS]) for f in G.NAMES}
                    weakest = min(own, key=own.get)
                    where = max(F.CROPS, key=lambda c: sig_u[weakest][c])
                    worst = max(deficit, key=deficit.get)
                    failing = fam == "AE10" or (fam == "C8" and x["seed"] in C8_FAILS)
                    extra = (f" | weakest own part {weakest} {own[weakest]:.2f} (shows most in {where}); "
                             f"largest deficit {worst}{' (failing)' if failing else ''}")
                    if failing:
                        hits.setdefault(fam, []).append(worst == where)
                lines.append(f"   {fam:6s} s{x['seed']}: {text}{extra}")
        for fam, h in hits.items():
            lines.append(f"   {fam}: the largest deficit in the weakest own part's crop for {sum(h)} of {len(h)} "
                         "failing codes")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pcs")
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("bundles", nargs="+", type=Path)
    s.add_argument("--jobs", type=int, default=6)
    s.add_argument("--map-only", action="store_true")
    s.add_argument("--revision", type=int, choices=sorted(REVISIONS), default=0,
                   help="0: the rules as written (the 1%% cut); 1: every component above numerical zero")
    r = sub.add_parser("rules")
    r.add_argument("outs", nargs="+", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "pcs":
        crop_pcs()
    elif a.cmd == "score":
        run(a.out, a.bundles, a.jobs, a.map_only, a.revision)
    else:
        rules(a.outs, a.summary)


if __name__ == "__main__":
    main()
