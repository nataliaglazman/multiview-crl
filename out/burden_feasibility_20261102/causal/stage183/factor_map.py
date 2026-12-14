"""Stage 145, step A (rules in HANDOFF section 6, written 7 Dec about 11:10, before this code ran): the factor map.
Which factors does each of stage 137's crops show beyond the other factors, which pieces do the crops' signatures
separate, and what should each piece hold? No codes, no training.

Per crop (stage 137's revision 1) and view, the crop's scan voxels are reduced to 64 principal components fitted on the
training subjects and read by kernel ridge on the test subjects (crop_gate.py's readout, unchanged):
  raw f      R2 of factor f
  unique f   R2 of f's unique part: f minus its cross-fitted kernel-ridge prediction from the other six true factors
A factor shows in a crop when its unique R2 is at least .10 in both views. Its signature is the set of crops it shows
in, and factors with one signature form one piece. A piece's lattice targets are its factors' parts not explained by the
factors of every piece whose signature strictly contains its own, the order in which the crops' overlaps peel.

    python factor_map.py crops OUT_JSON [--targets NPZ] [--jobs 6]
    python factor_map.py grid OUT_JSON [--jobs 6]
    python factor_map.py rules OUT_JSON [--grid GRID_JSON] [--summary TXT] [--figure PNG]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage137"))
import crop_gate as G  # noqa: E402

SHOWS = 0.10
CROPS = ("V", "L", "T", "C")
VIEWS = tuple(G.VIEWS)
BOX = 16
BOX_VOXELS = 500
POPULATION = 0.05


def unique_parts(z, seed=0):
    """Each factor minus its cross-fitted kernel-ridge prediction from the other six (crop_gate's folds)."""
    out = np.empty_like(z, dtype=np.float64)
    for j in range(z.shape[1]):
        others = [k for k in range(z.shape[1]) if k != j]
        out[:, j] = G.residual(z[:, j], z[:, others], seed=seed)
    return out


def read_region(name, view, mask, split, z, unique):
    feats = G.crop_features(G.VIEWS[view], mask, split)
    row = {"voxels": int(mask.sum()), "raw": {}, "unique": {}}
    for j, factor in enumerate(G.NAMES):
        row["raw"][factor] = G.kernel_r2(feats, z[:, j])
        row["unique"][factor] = G.kernel_r2(feats, unique[:, j])
    return name, view, row


def signatures(regions, names=None, threshold=SHOWS):
    """Per factor, the regions where its unique R2 reaches the threshold in every view."""
    names = list(regions) if names is None else list(names)
    return {f: [r for r in names if all(regions[r][v]["unique"][f] >= threshold for v in regions[r])]
            for f in G.NAMES}


def pieces_from(signature):
    """Factors grouped by identical, non-empty signature, widest signature first (ties by factor order)."""
    groups = {}
    for factor in G.NAMES:
        key = tuple(signature[factor])
        if key:
            groups.setdefault(key, []).append(factor)
    order = sorted(groups.items(), key=lambda kv: (-len(kv[0]), G.NAMES.index(kv[1][0])))
    return [{"signature": list(sig), "factors": factors} for sig, factors in order]


def above(pieces):
    """Per piece, the factors of every piece whose signature strictly contains its own."""
    out = []
    for p in pieces:
        mine = set(p["signature"])
        out.append([f for q in pieces if set(q["signature"]) > mine for f in q["factors"]])
    return out


def unseen(signature):
    return [f for f in G.NAMES if not signature[f]]


def lattice_targets(z, pieces, seed=0):
    """Per piece, its factors' cross-fitted kernel-ridge residuals on the factors of the pieces above it."""
    targets = {}
    for i, (p, up) in enumerate(zip(pieces, above(pieces))):
        cols = []
        for factor in p["factors"]:
            j = G.NAMES.index(factor)
            if up:
                cols.append(G.residual(z[:, j], z[:, [G.NAMES.index(f) for f in up]], seed=seed))
            else:
                cols.append(G.standardized(z[:, [j]])[:, 0])
        targets[f"piece{i}"] = np.stack(cols, 1)
    return targets


def rule_a(n_pieces):
    if n_pieces >= 5:
        return "crops separate sub-combinations: step C is built, and submitted with the user's OK"
    if n_pieces <= 3:
        return "they do not: step C is not built"
    return "unresolved: step C is the user's call"


def factors(split):
    return np.load(G.BANK / f"{split}_zc.npy")[:, G.COLUMNS].astype(np.float64)


def run_crops(out, targets_out, jobs, split="test"):
    from joblib import Parallel, delayed

    z = factors(split)
    unique = unique_parts(z)
    masks = G.masks(revision=1)
    rows = Parallel(n_jobs=jobs, backend="loky")(
        delayed(read_region)(c, v, masks[c], split, z, unique) for c in CROPS for v in VIEWS)
    regions = {c: {} for c in CROPS}
    for name, view, row in rows:
        regions[name][view] = row
    sig = signatures(regions, CROPS)
    pieces = pieces_from(sig)
    report = {"split": split, "revision": 1, "shows": SHOWS, "regions": regions, "signatures": sig,
              "pieces": pieces, "above": above(pieces), "unseen": unseen(sig)}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    if targets_out:
        t = lattice_targets(z, pieces)
        np.savez(targets_out, unique=unique, z=z, names=np.array(G.NAMES),
                 pieces=np.array(json.dumps(pieces)), **t)
    return report


def population_mask():
    train = np.load(G.BANK / f"train_{G.VIEWS['T1']}.npy", mmap_mode="r")
    mean = np.zeros(train.shape[1:], np.float64)
    for start in range(0, len(train), 200):
        mean += np.asarray(train[start:start + 200], np.float64).sum(0)
    mean /= len(train)
    return mean > POPULATION * mean.max()


def boxes(population, box=BOX, minimum=BOX_VOXELS):
    out = {}
    n = population.shape[0] // box
    for i in range(n):
        for j in range(n):
            for k in range(n):
                m = np.zeros(population.shape, bool)
                m[i * box:(i + 1) * box, j * box:(j + 1) * box, k * box:(k + 1) * box] = True
                m &= population
                if m.sum() >= minimum:
                    out[f"{i}{j}{k}"] = m
    return out


def run_grid(out, jobs, split="test"):
    from joblib import Parallel, delayed

    z = factors(split)
    unique = unique_parts(z)
    grid = boxes(population_mask())
    rows = Parallel(n_jobs=jobs, backend="loky")(
        delayed(read_region)(b, v, m, split, z, unique) for b, m in grid.items() for v in VIEWS)
    regions = {b: {} for b in grid}
    for name, view, row in rows:
        regions[name][view] = row
    sig = signatures(regions, list(grid))
    report = {"split": split, "box": BOX, "minimum": BOX_VOXELS, "shows": SHOWS, "regions": regions,
              "signatures": sig, "groups": [p["factors"] for p in pieces_from(sig)], "unseen": unseen(sig)}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def table(regions, names, key):
    lines = ["   region/view  voxels  " + " ".join(f"{n[:9]:>9s}" for n in G.NAMES)]
    for r in names:
        for v in regions[r]:
            row = regions[r][v]
            lines.append(f"   {r:>3s} {v:6s}  {row['voxels']:6d}  "
                         + " ".join(f"{row[key][n]:+9.2f}" for n in G.NAMES))
    return lines


def rules(path, grid_path=None, summary=None, figure=None):
    report = json.loads(Path(path).read_text())
    regions, pieces = report["regions"], report["pieces"]
    lines = [f"== Stage 145, step A: the factor map ({report['split']} subjects; stage 137's crops at revision 1; "
             "kernel R2 from 64 components of each crop's voxels)", "-- raw R2 of each factor"]
    lines += table(regions, CROPS, "raw")
    lines += ["-- unique R2: each factor's part not explained by the other six (shows at >= "
              f"{report['shows']:.2f} in both views)"]
    lines += table(regions, CROPS, "unique")
    lines.append("-- signatures (the crops each factor shows in)")
    for f in G.NAMES:
        lines.append(f"   {f:10s} {' '.join(report['signatures'][f]) or '(none)'}")
    lines.append(f"-- pieces ({len(pieces)}), widest signature first; lattice targets on the pieces above")
    for p, up in zip(pieces, report["above"]):
        lines.append(f"   {' + '.join(p['factors']):28s} signature {' '.join(p['signature']):8s} "
                     f"given {', '.join(up) if up else '(nothing)'}")
    if report["unseen"]:
        lines.append(f"   unseen: {', '.join(report['unseen'])}")
    lines.append(f"rule A: {len(pieces)} pieces: {rule_a(len(pieces))}")
    if grid_path and Path(grid_path).exists():
        grid = json.loads(Path(grid_path).read_text())
        lines.append(f"-- the grid (described): {len(grid['regions'])} boxes of {grid['box']}^3 with at least "
                     f"{grid['minimum']} voxels in the population mask")
        for f in G.NAMES:
            best = max(grid["regions"], key=lambda b: min(grid["regions"][b][v]["unique"][f] for v in VIEWS))
            low = min(grid["regions"][best][v]["unique"][f] for v in VIEWS)
            lines.append(f"   {f:10s} shows in {len(grid['signatures'][f]):2d} boxes; best box {best} "
                         f"(unique {low:+.2f}, the lower view)")
        joint = "; ".join(" + ".join(g) for g in grid["groups"] if len(g) > 1)
        lines.append(f"   factors no box set separates (one signature over every box): {joint or 'none'}")
        if figure:
            draw(grid, figure)
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return report


def draw(grid, path):
    """Per factor, the lower view's unique R2 in every box, as four axial slabs of 4 x 4 boxes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = 64 // grid["box"]
    fig, axes = plt.subplots(len(G.NAMES), n, figsize=(2.0 * n, 2.0 * len(G.NAMES)))
    for row, f in enumerate(G.NAMES):
        values = np.full((n, n, n), np.nan)
        for b, reg in grid["regions"].items():
            i, j, k = (int(c) for c in b)
            values[i, j, k] = min(reg[v]["unique"][f] for v in VIEWS)
        for k in range(n):
            ax = axes[row, k]
            ax.imshow(values[:, :, k].T, origin="lower", vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks([])
            ax.set_yticks([])
            if k == 0:
                ax.set_ylabel(f, fontsize=9)
            if row == 0:
                ax.set_title(f"z slab {k}", fontsize=9)
    fig.suptitle("Stage 145 A: unique R2 per box (lower of the two views; blank = outside the mask)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops")
    c.add_argument("out", type=Path)
    c.add_argument("--targets", type=Path)
    c.add_argument("--jobs", type=int, default=6)
    g = sub.add_parser("grid")
    g.add_argument("out", type=Path)
    g.add_argument("--jobs", type=int, default=6)
    r = sub.add_parser("rules")
    r.add_argument("out", type=Path)
    r.add_argument("--grid", type=Path)
    r.add_argument("--summary", type=Path)
    r.add_argument("--figure", type=Path)
    a = p.parse_args()
    if a.cmd == "crops":
        run_crops(a.out, a.targets, a.jobs)
    elif a.cmd == "grid":
        run_grid(a.out, a.jobs)
    else:
        rules(a.out, a.grid, a.summary, a.figure)


if __name__ == "__main__":
    main()
