"""Stage 326, described only (no rule reads it): when should the two regions that contain the spot learn it, if the steps a feature needs go with one
over its share of what the network sees? Written before any region run of this stage was read.

    python causal/stage326/share326.py measure     -> course/share.json: the spot's share of all variation between people, in stage 302's cube, in each
                                                      of the 16 regions and in the whole brain (600 test people; two minutes of disk, no GPU)
    python causal/stage326/share326.py predict     -> course/regions_prediction.txt, from the shares and the cube's reads over training
                                                      (course/cube.json, by course326.py: stage 302's ten region runs with random batches, on a scratch copy of
                                                      their test scans, whose checksums are the kept manifest's)
    python causal/stage326/share326.py compare     -> course/regions.txt: the prediction beside what the region runs read (run/first_reads_TAG.json)

The share, one measure fixed in advance: the variance between people of what the spot adds to the scans (the scans with it minus the same scans without
it), summed over the voxels the network sees, over the variance of the whole scans there; for T1 and FLAIR, then their geometric mean."""

import datetime
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "stage302")]
BANK = "bank_causal_nofield_fixedpos"
PEOPLE, CHUNK = 600, 50
HELD, SEEDS = 0.40, range(6, 16)
CUBE = ((27, 43), (30, 46), (30, 46))  # stage 302's (mask302.BOXES["cube"])
MARKS = (10000, 20000, 30000, 40000, 50000)


def variances(with_spot, without, view, masks):
    """mask -> (variance between people of what the spot adds, of the whole scans with it), each summed over the mask's voxels."""
    a, b = (np.load(D / f / f"test_{view}.npy", mmap_mode="r") for f in (with_spot, without))
    sums = [np.zeros(a[0].size) for _ in range(4)]
    for lo in range(0, PEOPLE, CHUNK):
        x = np.asarray(a[lo : lo + CHUNK], dtype=np.float64).reshape(CHUNK, -1)
        spot = x - np.asarray(b[lo : lo + CHUNK], dtype=np.float64).reshape(CHUNK, -1)
        for s, v in zip(sums, (spot, np.square(spot), x, np.square(x))):
            s += v.sum(0)
    var = lambda one, two: two / PEOPLE - np.square(one / PEOPLE)
    added, whole = var(*sums[:2]), var(*sums[2:])
    return {k: (float(added[m].sum()), float(whole[m].sum())) for k, m in masks.items()}


def measure():
    labels = np.load(D / "causal/stage151/parcels.npz")["geometric"]
    cube = np.zeros(labels.shape, bool)
    cube[tuple(slice(lo, hi + 1) for lo, hi in CUBE)] = True
    masks = {"cube": cube.ravel(), "whole": np.ones(labels.size, bool), **{f"g{k:02d}": (labels == k).ravel() for k in range(16)}}
    out = {}
    for scans, with_spot, without in (("s302a", f"{BANK}_s302a", BANK), ("s326a40", f"{BANK}_s326a40", f"{BANK}_s295a40")):
        views = {v: variances(with_spot, without, v, masks) for v in ("t1_04", "flair")}
        out[scans] = {m: {"voxels": int(masks[m].sum()), **{v: views[v][m] for v in views}, "share": float(np.sqrt(np.prod([views[v][m][0] / views[v][m][1] for v in views])))} for m in masks}
    (HERE / "course").mkdir(exist_ok=True)
    (HERE / "course" / "share.json").write_text(json.dumps(out, indent=1) + "\n")
    for scans, cells in out.items():
        for m, c in cells.items():
            if c["share"] > 1e-5:
                print(f"{scans:8s} {m:6s} {c['voxels']:6d} voxels: the spot adds {c['t1_04'][0]:9.2f} of {c['t1_04'][1]:10.1f} in T1, {c['flair'][0]:9.2f} of {c['flair'][1]:10.1f} in FLAIR; share {c['share']:.5f}")


def cube_curves():
    """seed -> {step: the spot's read}, stage 302's region runs with random batches."""
    out = {}
    for key, reads in json.loads((HERE / "course" / "cube.json").read_text()).items():
        name, step = key.split()
        assert "_s302a_cube_nb1999_" in name
        out.setdefault(int(name.rsplit("_s", 1)[1]), {0: 0.0})[int(step)] = min(reads["spot"])
    assert sorted(out) == list(SEEDS) and all(len(c) == 11 for c in out.values()), {s: len(c) for s, c in out.items()}
    return {s: dict(sorted(c.items())) for s, c in out.items()}


def reached(curve, level=HELD):
    steps, reads = list(curve), list(curve.values())
    for a, b, u, v in zip(steps, steps[1:], reads, reads[1:]):
        if u < level <= v:
            return a + (b - a) * (level - u) / (v - u)
    return None


def predict():
    share, curves = json.loads((HERE / "course" / "share.json").read_text()), cube_curves()
    at = lambda c, t: float(np.interp(t, list(c), list(c.values())))
    first = [reached(c) for c in curves.values()]
    never = sum(x is None for x in first)
    lines = [f"Written {datetime.datetime.now():%d %b %Y, %H:%M}, before any region run of stage 326 was read; the 20 runs had just begun to train (share326.py; described only, no rule reads it).",
             "If the steps a feature needs go with one over its share of what the network sees, a region where the spot's share is r times smaller than in stage 302's",
             "cube learns it r times later. The cube's curves (random batches, seeds 6-15, 20,000 steps) stretched by r give the reads below.",
             "The cube: the spot reads .40 first at step " + ", ".join("never" if x is None else f"{x:,.0f}" for x in sorted(first, key=lambda x: x or 1e9)) + f" ({never} of 10 never by step 20,000)"]
    base = share["s302a"]["cube"]["share"]
    for m in ("g09", "g01", "whole"):
        r = base / share["s326a40"][m]["share"]
        lines.append(f"{m}: share {share['s326a40'][m]['share']:.5f} against the cube's {base:.5f}, r = {r:.1f}")
        for t in MARKS:
            reads = [at(c, t / r) for c in curves.values()]
            beyond = " (the cube's last value: its runs end earlier)" if t / r > 20000 else ""
            lines.append(f"    step {t:,}: median {np.median(reads):.2f} ({min(reads):.2f} to {max(reads):.2f}); {np.mean([x >= HELD for x in reads]) * 5:.1f} of 5 codes hold it{beyond}")
        lines.append(f"    .40 is reached at about step {np.median([x if x else np.inf for x in first]) * r:,.0f} (the median network)")
    return lines


def compare(tag):
    lines = (HERE / "course" / "regions_prediction.txt").read_text().splitlines()
    reads = json.loads((HERE / "run" / f"first_reads_{tag}.json").read_text())
    lines += ["", f"What the region runs on {tag} read (the spot's own part, lower of T1 and FLAIR, seeds 6-10):"]
    for kind in ("random", "alike"):
        for what in ("g09", "g01", "pair"):
            for step in MARKS:
                keys = [f"{what} {kind} s{s} @{step}" for s in range(6, 11)]
                if all(k in reads for k in keys):
                    x = [min(v[3] for v in reads[k]) for k in keys]
                    lines.append(f"  {kind:6s} {what:4s} step {step:,}: median {np.median(x):.2f} (" + " ".join(f"{v:.2f}" for v in x) + ")")
    return lines


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "measure":
        measure()
    elif what == "predict":
        out = HERE / "course" / "regions_prediction.txt"
        assert not out.exists() and not list((HERE / "bundles").glob("*_s326a40_g*")), "the prediction exists, or region codes do"
        out.write_text("\n".join(predict()) + "\n")
        print(out.read_text(), end="")
    else:
        out = HERE / "course" / "regions.txt"
        out.write_text("\n".join(compare(sys.argv[2] if len(sys.argv) > 2 else "s326a40")) + "\n")
        print(out.read_text(), end="")
