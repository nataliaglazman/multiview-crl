"""Stage 151 (rules in HANDOFF section 6, written 7 Dec about 17:55, before this code ran): crops placed without the
factors. Stage 145's step A and stage 149's read map, unchanged, on a set of crops given as masks, so the same code runs
on stage 137's four hand-drawn crops (the parity check) and on label-free parcels.

Crop sets (each writes into its own folder here):
  hand         stage 137's crops at revision 1 (V L T C): the parity check against stages 145 and 149
  geometric    16 parcels from parcels.npz: the primary set (rules A151, the gate, B151)
  covary       16 parcels from parcels.npz: described, step A only
  geometric32  32 geometric parcels (parcels_k32.npz, built here the same way): described, step A only

    python parcel_map.py parcels32
    python parcel_map.py stepa SET [--jobs 6]                SET/step_a.json, SET/targets.npz, SET/features.npz
    python parcel_map.py parity [--jobs 6]                   hand against stage 145's step A and stage 149's ceiling
    python parcel_map.py ceiling SET [--jobs 6]              SET/ceiling.json; refuses with fewer than 3 pieces
    python parcel_map.py score SET OUT BUNDLE... [--jobs 6]  refuses unless SET's ceiling passed
    python parcel_map.py rules [--summary TXT] [--figure PNG]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE145 = HERE.parent / "stage145"
STAGE149 = HERE.parent / "stage149"
sys.path.insert(0, str(STAGE149))
sys.path.insert(0, str(STAGE145))
sys.path.insert(0, str(HERE.parent / "stage137"))

import read_map as M  # noqa: E402

R, F, G = M.R, M.F, M.G
PARCELS = HERE / "parcels.npz"
PARCELS32 = HERE / "parcels_k32.npz"
PARCELS_SHA = "51c60fb303c7e580df99a0eec526f829d90b10d753948b2444f302c062a2738e"  # fixed in the rules
PREFIX = {"geometric": "g", "covary": "c", "geometric32": "k"}
MIN_PIECES = 3
PRIMARY = "geometric"
NEAR = 0.03
LINES = (0.08, 0.12)
TOLERANCE = 1e-6
PLANES = (("axial", 2, 39), ("coronal", 1, 26), ("sagittal", 0, 40))
SUBJECT = 850


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def crop_set(name):
    """{crop name: boolean mask}, in a fixed order."""
    if name == "hand":
        masks = G.masks(revision=1)
        return {c: masks[c] for c in F.CROPS}
    if name in ("geometric", "covary"):
        if sha256(PARCELS) != PARCELS_SHA:
            raise SystemExit(f"{PARCELS} is not the file the rules fixed")
        labels = np.load(PARCELS)[name]
    elif name == "geometric32":
        labels = np.load(PARCELS32)["geometric"]
    else:
        raise SystemExit(f"unknown crop set {name}")
    return {f"{PREFIX[name]}{i:02d}": labels == i for i in range(int(labels.max()) + 1)}


def labels_of(name):
    """The integer parcel map of a parcel set (-1 outside), for drawing."""
    return np.load(PARCELS32)["geometric"] if name == "geometric32" else np.load(PARCELS)[name]


def build32():
    import parcels as P

    dom = np.load(PARCELS)["domain"]
    np.savez(PARCELS32, domain=dom, geometric=P.geometric(dom, 32))
    sizes = np.bincount(np.load(PARCELS32)["geometric"][dom])
    print(f"geometric32: {len(sizes)} parcels, voxels {sizes.min()}-{sizes.max()} (median {int(np.median(sizes))})")


# ---- step A (stage 145's factor_map, with the crops as an argument) ----

def read_crop(name, view, mask, z, unique):
    """factor_map.read_region, also returning the features (the read map's inputs)."""
    feats = G.crop_features(G.VIEWS[view], mask, "test")
    row = {"voxels": int(mask.sum()), "raw": {}, "unique": {}}
    for j, factor in enumerate(G.NAMES):
        row["raw"][factor] = G.kernel_r2(feats, z[:, j])
        row["unique"][factor] = G.kernel_r2(feats, unique[:, j])
    return name, view, row, feats


def step_a(name, jobs):
    from joblib import Parallel, delayed

    crops = crop_set(name)
    z = F.factors("test")
    unique = F.unique_parts(z)
    rows = Parallel(n_jobs=jobs, backend="loky")(
        delayed(read_crop)(c, v, m, z, unique) for c, m in crops.items() for v in F.VIEWS)
    regions = {c: {} for c in crops}
    feats = {}
    for c, v, row, x in rows:
        regions[c][v] = row
        feats[f"{c}_{v}"] = x
    sig = F.signatures(regions, list(crops))
    pieces = F.pieces_from(sig)
    report = {"set": name, "split": "test", "shows": F.SHOWS, "crops": list(crops), "regions": regions,
              "signatures": sig, "pieces": pieces, "above": F.above(pieces), "unseen": F.unseen(sig)}
    out = HERE / name
    out.mkdir(exist_ok=True)
    (out / "step_a.json").write_text(json.dumps(report, indent=1) + "\n")
    np.savez(out / "features.npz", **feats)
    np.savez(out / "targets.npz", unique=unique, z=z, names=np.array(G.NAMES), pieces=np.array(json.dumps(pieces)),
             **F.lattice_targets(z, pieces))
    print(f"{name}: {len(pieces)} pieces: " + " | ".join(" + ".join(p["factors"]) for p in pieces)
          + (f"; shows nowhere: {', '.join(report['unseen'])}" if report["unseen"] else ""))
    return report


# ---- the read map (stage 149's, with the crops as an argument) ----

def inputs(name):
    d = HERE / name
    return (F.factors("test"), dict(np.load(d / "features.npz")), json.loads((d / "step_a.json").read_text()),
            dict(np.load(d / "targets.npz", allow_pickle=True)))


def score_view(zw, z, view, feats, step_a_, targets):
    """read_map.score_view over the set's crops."""
    bases, crops, cov = {}, {}, {}
    for c in step_a_["crops"]:
        basis, r2, e, cc = M.read_subspace(feats[f"{c}_{R.OTHER[view]}"], zw)
        bases[c] = basis
        cov[c] = (e, cc)
        crops[c] = {"rank": int(basis.shape[1]), "r2": sorted((float(x) for x in r2), reverse=True)}
    pieces = M.score_pieces(zw, z, bases, step_a_["pieces"], step_a_["above"], targets)
    for p in pieces:
        d = np.asarray(p["directions"]).reshape(zw.shape[1], -1)
        p["read"] = {c: (float(np.mean([M.read_r2(d[:, k], *cov[c]) for k in range(d.shape[1])]))
                         if d.shape[1] else None) for c in step_a_["crops"]}
    return {"units": int(zw.shape[1]), "crops": crops, "overlaps": R.overlaps(bases), "pieces": pieces}


def score_code(name, family, seed, emb, crop_set_name):
    z, feats, step_a_, targets = inputs(crop_set_name)
    record = {"bundle": name, "family": family, "seed": seed, "set": crop_set_name, "views": {}}
    for view in F.VIEWS:
        zw = R.whiten(emb[view], R.REVISIONS[1])
        record["views"][view] = score_view(zw, z, view, feats, step_a_, targets)
    return M.finish(record)


def score_bundle(path, crop_set_name):
    bundle = np.load(path, allow_pickle=True)
    if not np.allclose(np.asarray(bundle["z_content"], np.float64), F.factors("test"), atol=1e-3):
        raise ValueError(f"{path}: its factors are not the bank's test subjects in order")
    name = Path(path).name
    return score_code(name, R.family(name), R.seed_of(Path(path).stem), {v: bundle[R.EMB[v]] for v in F.VIEWS},
                      crop_set_name)


def ceiling_job(key, code, crop_set_name):
    return score_code(f"ceiling ({key})", f"CEILING_{key.upper()}", None, {v: code for v in F.VIEWS}, crop_set_name)


def needed(n):
    """At least 80% of n, rounded up: 3 of 3, 4 of 4, 4 of 5, 5 of 6, 6 of 7."""
    return -(-4 * n // 5)


def gate(ceiling):
    by = {c["family"]: c for c in ceiling["codes"]}
    a, b = by["CEILING_A"]["recovered"], by["CEILING_B"]["recovered"]
    need = needed(len(a))
    return [x and y for x, y in zip(a, b)], sum(a) >= need and sum(b) >= need


def run(out, jobs, tasks, fn, extra):
    from joblib import Parallel, delayed

    records = Parallel(n_jobs=jobs, backend="loky")(delayed(fn)(*t, extra) for t in tasks)
    Path(out).write_text(json.dumps({"stage": 151, "set": extra, "codes": records}, indent=1) + "\n")
    return records


def ceiling(name, jobs):
    step = json.loads((HERE / name / "step_a.json").read_text())
    if name != "hand" and len(step["pieces"]) < MIN_PIECES:
        raise SystemExit(f"{name}: {len(step['pieces'])} pieces, fewer than {MIN_PIECES}: the stage ends at step A")
    codes = M.ceiling_codes()
    return run(HERE / name / "ceiling.json", jobs, [(k, codes[k]) for k in ("a", "b", "c")], ceiling_job, name)


# ---- parity: the hand-drawn crops must give stage 145's step A and stage 149's ceiling ----

def compare(new, old, path=""):
    """Every mismatch between two JSON-like values: numbers beyond TOLERANCE, anything else unequal."""
    if isinstance(old, dict):
        out = [f"{path}: keys {sorted(set(old) ^ set(new))}"] if set(old) - set(new) else []
        for k in old:
            if k in new:
                out += compare(new[k], old[k], f"{path}.{k}")
        return out
    if isinstance(old, list):
        if len(old) != len(new):
            return [f"{path}: length {len(new)} vs {len(old)}"]
        return [m for i, (x, y) in enumerate(zip(new, old)) for m in compare(x, y, f"{path}[{i}]")]
    if isinstance(old, (int, float)) and not isinstance(old, bool) and old is not None:
        return [] if new is not None and abs(float(new) - float(old)) <= TOLERANCE else [f"{path}: {new} vs {old}"]
    return [] if new == old else [f"{path}: {new} vs {old}"]


def parity(jobs):
    step_a(name="hand", jobs=jobs)
    ceiling("hand", jobs)
    lines = []
    new = json.loads((HERE / "hand" / "step_a.json").read_text())
    old = json.loads(R.STEP_A.read_text())
    for key in ("regions", "signatures", "pieces", "above", "unseen"):
        bad = compare(new[key], old[key], key)
        lines.append(f"step A {key}: {'matches' if not bad else f'{len(bad)} mismatches, first {bad[:3]}'}")
    for path, ref in (("features.npz", R.PCS), ("targets.npz", R.TARGETS)):
        a, b = np.load(HERE / "hand" / path, allow_pickle=True), np.load(ref, allow_pickle=True)
        keys = [k for k in b.files if b[k].dtype.kind == "f"]
        worst = max(float(np.max(np.abs(a[k] - b[k]))) for k in keys)
        ok = set(a.files) >= set(keys) and worst <= TOLERANCE
        lines.append(f"{path}: {'matches' if ok else 'differs'} (largest difference {worst:.1e} over {len(keys)} arrays)")
    new = {c["family"]: c for c in json.loads((HERE / "hand" / "ceiling.json").read_text())["codes"]}
    old = {c["family"]: c for c in json.loads((STAGE149 / "ceiling.json").read_text())["codes"]}
    for fam in ("CEILING_A", "CEILING_B", "CEILING_C"):
        bad = compare({k: new[fam][k] for k in ("recovered", "views")}, {k: old[fam][k] for k in ("recovered", "views")},
                      fam)
        lines.append(f"stage 149 ceiling {fam}: {'matches' if not bad else f'{len(bad)} mismatches, first {bad[:3]}'}")
    passed = all("matches" in line for line in lines)
    lines.append(f"parity: {'passes' if passed else 'FAILS: nothing is scored until it passes (stage 151 rules)'}")
    text = "\n".join(lines)
    print(text)
    (HERE / "hand" / "parity.txt").write_text(text + "\n")
    return passed


# ---- the rules and what they describe ----

def outcome_a(n):
    if n >= 5:
        return "label-free crops separate as many pieces as the hand-drawn crops"
    if n <= 3:
        return "they separate fewer"
    return "unresolved"


def outcome_b(carried, n):
    if n and carried == n:
        return "the whole-view code carries the pieces of crops placed without labels"
    if carried <= n / 2:
        return "it does not"
    return "unresolved"


def lower(regions, crop, factor):
    return min(regions[crop][v]["unique"][factor] for v in F.VIEWS)


def describe_a(step, lines, label):
    pieces = step["pieces"]
    lines.append(f"-- {label}: {len(step['crops'])} crops, {len(pieces)} pieces"
                 + (f"; shows nowhere: {', '.join(step['unseen'])}" if step["unseen"] else ""))
    for p, up in zip(pieces, step["above"]):
        lines.append(f"   {' + '.join(p['factors']):30s} shows in {len(p['signature']):2d}: {' '.join(p['signature'])}"
                     f"  given {', '.join(up) or '(nothing)'}")


def stability(step, lines):
    regions, crops = step["regions"], step["crops"]
    near = [(f, c, lower(regions, c, f)) for f in G.NAMES for c in crops
            if abs(lower(regions, c, f) - F.SHOWS) <= NEAR]
    lines.append(f"-- stability: {len(near)} factor-crop entries within {NEAR} of the {F.SHOWS} line (lower view)")
    for f, c, x in near:
        lines.append(f"   {f:10s} {c}  {x:+.3f}")
    for line in LINES:
        pieces = F.pieces_from(F.signatures(regions, crops, line))
        lines.append(f"   at line {line:.2f}: {len(pieces)} pieces: " + " | ".join(" + ".join(p["factors"])
                                                                              for p in pieces))


def factor_table(step, lines):
    lines.append("-- unique R2 (lower view) of each factor in each crop; * where it shows")
    crops = step["crops"]
    lines.append("   " + " " * 10 + "".join(f"{c:>7s}" for c in crops))
    for f in G.NAMES:
        cells = "".join(f"{lower(step['regions'], c, f):+6.2f}{'*' if c in step['signatures'][f] else ' '}"
                        for c in crops)
        lines.append(f"   {f:10s}{cells}")


def code_tables(step, ceiling_, codes, lines):
    names = [" + ".join(p["factors"]) for p in step["pieces"]]
    crops = step["crops"]
    kept, passed = gate(ceiling_)
    need = needed(len(names))
    lines.append(f"-- the ceiling (gate: at least {need} of {len(names)} in both views, in both (a) and (b))")
    for c in ceiling_["codes"]:
        lines.append(f"   {c['bundle']:14s} recovered: "
                     + ", ".join(f"{n} {'yes' if r else 'no'}" for n, r in zip(names, c["recovered"])))
        for v in F.VIEWS:
            ps = c["views"][v]["pieces"]
            dims = " ".join(str(p["dims"]) for p in ps)
            cov = " ".join("-" if p["coverage"] is None else f"{p['coverage']:.2f}" for p in ps)
            pur = " ".join("-" if p["purity"] is None else f"{p['purity']:.2f}" for p in ps)
            lines.append(f"      reading {R.OTHER[v]:5s} crops: dims {dims} | coverage {cov} | purity {pur}")
    lines.append(f"gate: {'passes' if passed else 'fails: the map fails its ceiling on these parcels'}; "
                 "pieces kept for rule B151: " + (", ".join(n for n, k in zip(names, kept) if k) or "none"))
    if not passed:
        return
    by = {}
    for c in codes:
        by.setdefault(c["family"], []).append(c)
    counts = {fam: [sum(c["recovered"][i] for c in cs) for i in range(len(names))] for fam, cs in by.items()}
    if by:
        lines.append("-- pieces recovered (both views), per family")
    for fam in ("M10", "C8", "AE10", "FLOOR", "CROP", "CROP_FLOOR"):
        if fam in by:
            lines.append(f"   {fam:10s} ({len(by[fam]):2d} codes): "
                         + ", ".join(f"{n} {x}" for n, x in zip(names, counts[fam])))
    if "M10" in by:
        n = sum(kept)
        carried = [i for i, (k, x) in enumerate(zip(kept, counts["M10"])) if k and x >= M.CARRIED]
        floor = counts.get("FLOOR", [0] * len(names))
        marked = [names[i] for i in carried if floor[i] >= 2]
        lines.append(f"rule B151: {len(carried)} of {n} pieces the ceiling recovers carried (recovered in at least "
                     f"{M.CARRIED} of {len(by['M10'])} M10 codes): {outcome_b(len(carried), n)}"
                     + (f"; marked (the floor also recovers it, no evidence of training): {', '.join(marked)}"
                        if marked else ""))
    counts_a = {c: sum(c in step["signatures"][f] for f in G.NAMES) for c in crops}
    groups = {c["bundle"]: [c] for c in ceiling_["codes"]}
    groups.update(by)
    lines.append("-- each crop's rank (median over codes and views); step A's count of factors showing in it below")
    lines.append("   " + " " * 22 + "".join(f"{c:>5s}" for c in crops))
    lines.append("   " + f"{'step A':22s}" + "".join(f"{counts_a[c]:5d}" for c in crops))
    for fam, cs in groups.items():
        ranks = [np.median([x["views"][v]["crops"][c]["rank"] for x in cs for v in F.VIEWS]) for c in crops]
        lines.append("   " + f"{fam:22s}" + "".join(f"{r:5.0f}" for r in ranks))
    lines.append("-- overlaps (median dims, cos >= .9) against the factors two crops both show: pairs above, equal, below")
    shared = {f"{r}-{s}": sum(r in step["signatures"][f] and s in step["signatures"][f] for f in G.NAMES)
              for i, r in enumerate(crops) for s in crops[i + 1:]}
    for fam, cs in groups.items():
        med = {k: np.median([x["views"][v]["overlaps"][k] for x in cs for v in F.VIEWS]) for k in shared}
        lines.append(f"   {fam:22s} above {sum(med[k] > shared[k] for k in shared):3d}  equal "
                     f"{sum(med[k] == shared[k] for k in shared):3d}  below {sum(med[k] < shared[k] for k in shared):3d}")
    lines.append("-- the region-to-code table: held-out R2 at which each crop reads the piece's directions (median "
                 "over codes and views); * marks the piece's signature")
    for fam, cs in groups.items():
        lines.append(f"   {fam:29s}" + "".join(f"{c:>6s}" for c in crops))
        for i, nm in enumerate(names):
            cells = []
            for c in crops:
                x = [k["views"][v]["pieces"][i]["read"][c] for k in cs for v in F.VIEWS]
                x = [y for y in x if y is not None]
                mark = "*" if c in step["pieces"][i]["signature"] else " "
                cells.append(f"{np.median(x):5.2f}{mark}" if x else "    - ")
            lines.append(f"      {nm:26s}" + "".join(cells))


def read_table(cs, step, i):
    """{crop: median read R2 of piece i's directions} over codes and views."""
    out = {}
    for c in step["crops"]:
        x = [k["views"][v]["pieces"][i]["read"][c] for k in cs for v in F.VIEWS]
        x = [y for y in x if y is not None]
        out[c] = float(np.median(x)) if x else np.nan
    return out


def paint(labels, step, values):
    out = np.full(labels.shape, np.nan)
    for j, c in enumerate(step["crops"]):
        out[labels == j] = values[c]
    return out


def figure(step, sources, path):
    """Per piece (rows), the values each source gives each parcel, painted on the parcels over one test subject's T1;
    the piece's signature outlined in white."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = labels_of(PRIMARY)
    img = np.asarray(np.load(G.BANK / "test_t1_04.npy", mmap_mode="r")[SUBJECT], np.float32)
    head = img != 0
    lo, hi = np.percentile(img[head], [1, 99])
    gray = matplotlib.colormaps["gray"].copy()
    gray.set_bad("black")
    rows = list(sources[0][1])
    cols = [(s, p) for s in range(len(sources)) for p in PLANES]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.6 * len(cols), 2.7 * len(rows) + 0.8), squeeze=False)
    for r, piece in enumerate(rows):
        for k, (s, (plane, axis, index)) in enumerate(cols):
            title, values, signature = sources[s][0], sources[s][1][piece], sources[s][2][piece]
            ax = axes[r, k]
            sl = lambda a: np.rot90(np.take(a, index, axis=axis))  # noqa: E731
            ax.imshow(np.ma.masked_where(~sl(head), sl(img)), cmap=gray, vmin=lo, vmax=hi, interpolation="nearest")
            painted = sl(paint(labels, step, values))
            im = ax.imshow(np.ma.masked_invalid(painted), cmap="viridis", vmin=0, vmax=1, alpha=0.75,
                           interpolation="nearest")
            sig = np.isin(sl(labels), [step["crops"].index(c) for c in signature])
            if sig.any():
                ax.contour(sig.astype(float), levels=[0.5], colors="white", linewidths=1.2)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{title}\n{plane} {index}" if k % len(PLANES) == 0 else f"\n{plane} {index}",
                             fontsize=9, loc="left" if k % len(PLANES) == 0 else "center")
            if k == 0:
                ax.set_ylabel(piece, fontsize=9)
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01, label="R2")
    fig.suptitle(f"Stage 151, {len(step['crops'])} geometric parcels over test subject {SUBJECT}: white outline = "
                 "the piece's signature (step A)", fontsize=11, y=1.0)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")


def rules(summary=None, figure_path=None):
    lines = ["== Stage 151: crops placed without the factors (16 geometric parcels); step A, then stage 149's read map"]
    parity_txt = HERE / "hand" / "parity.txt"
    if parity_txt.exists():
        lines.append("-- " + parity_txt.read_text().strip().splitlines()[-1])
    step_path = HERE / PRIMARY / "step_a.json"
    if not step_path.exists():
        raise SystemExit("no step A on the primary parcels yet")
    step = json.loads(step_path.read_text())
    hand = json.loads(R.STEP_A.read_text())
    describe_a(step, lines, "step A on the geometric parcels")
    n = len(step["pieces"])
    lines.append(f"rule A151: {n} pieces: {outcome_a(n)}"
                 + ("" if n >= MIN_PIECES else f"; fewer than {MIN_PIECES}, so the stage ends here"))
    hand_sets = [set(p["factors"]) for p in hand["pieces"]]
    same = [" + ".join(p["factors"]) for p in step["pieces"] if set(p["factors"]) in hand_sets]
    lines.append(f"-- pieces with the same factors as a hand-drawn piece: {', '.join(same) or 'none'} "
                 f"(hand-drawn: {' | '.join(' + '.join(p['factors']) for p in hand['pieces'])})")
    factor_table(step, lines)
    stability(step, lines)
    ceiling_path = HERE / PRIMARY / "ceiling.json"
    ceiling_ = json.loads(ceiling_path.read_text()) if ceiling_path.exists() else None
    codes = [c for f in ("codes.json", "crops.json") if (HERE / PRIMARY / f).exists()
             for c in json.loads((HERE / PRIMARY / f).read_text())["codes"]]
    if ceiling_:
        code_tables(step, ceiling_, codes, lines)
    for other, label in (("covary", "described: step A on the 16 co-varying parcels"),
                         ("geometric32", "described: step A on 32 geometric parcels")):
        p = HERE / other / "step_a.json"
        if p.exists():
            describe_a(json.loads(p.read_text()), lines, label)
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    if figure_path:
        names = [" + ".join(p["factors"]) for p in step["pieces"]]
        sig = {nm: p["signature"] for nm, p in zip(names, step["pieces"])}
        sources = [("step A: unique R2 (lower view)",
                    {nm: {c: float(np.mean([lower(step["regions"], c, f) for f in p["factors"]]))
                          for c in step["crops"]} for nm, p in zip(names, step["pieces"])}, sig)]
        if ceiling_:
            a = [c for c in ceiling_["codes"] if c["family"] == "CEILING_A"]
            sources.append(("ceiling (a): parcel reads piece",
                            {nm: read_table(a, step, i) for i, nm in enumerate(names)}, sig))
            m10 = [c for c in codes if c["family"] == "M10"]
            if m10:
                sources.append(("M10, median of 10: parcel reads piece",
                                {nm: read_table(m10, step, i) for i, nm in enumerate(names)}, sig))
        figure(step, sources, Path(figure_path))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("parcels32")
    a = sub.add_parser("stepa")
    a.add_argument("set", choices=["hand", "geometric", "covary", "geometric32"])
    a.add_argument("--jobs", type=int, default=6)
    p = sub.add_parser("parity")
    p.add_argument("--jobs", type=int, default=6)
    c = sub.add_parser("ceiling")
    c.add_argument("set", choices=["geometric"])
    c.add_argument("--jobs", type=int, default=6)
    s = sub.add_parser("score")
    s.add_argument("set", choices=["geometric"])
    s.add_argument("out", type=Path)
    s.add_argument("bundles", nargs="+", type=Path)
    s.add_argument("--jobs", type=int, default=6)
    r = sub.add_parser("rules")
    r.add_argument("--summary", type=Path)
    r.add_argument("--figure", type=Path)
    args = parser.parse_args()
    if args.cmd == "parcels32":
        build32()
    elif args.cmd == "stepa":
        step_a(args.set, args.jobs)
    elif args.cmd == "parity":
        sys.exit(0 if parity(args.jobs) else 1)
    elif args.cmd == "ceiling":
        if not (HERE / "hand" / "parity.txt").exists() or \
                "parity: passes" not in (HERE / "hand" / "parity.txt").read_text():
            sys.exit("the parity check has not passed: nothing is scored (stage 151 rules)")
        ceiling(args.set, args.jobs)
    elif args.cmd == "score":
        _, passed = gate(json.loads((HERE / args.set / "ceiling.json").read_text()))
        if not passed:
            sys.exit("the ceiling failed on these parcels: no code is read (stage 151 rules)")
        run(args.out, args.jobs, [(b,) for b in args.bundles], score_bundle, args.set)
    else:
        rules(args.summary, args.figure)


if __name__ == "__main__":
    main()
