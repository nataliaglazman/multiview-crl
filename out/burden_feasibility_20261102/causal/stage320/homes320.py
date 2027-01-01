"""Stage 320, the answer key: which of the 16 regions holds each FreeSurfer structure?

For each structure and region, averaged over people: the share of its voxels in the region, and the share within 10 mm of the region.

    python homes320.py homes.json [--people 100] [--jobs 4]

Labels: the per-person Neuromorphometrics segmentations on the scans' own 1 mm grid (as stage 156's crops.py). FreeSurfer's cortical
names are matched to that atlas's names below; structures with no clear twin are left out. Only averages over people are written.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

CAUSAL = Path(__file__).resolve().parents[1]
SEGS, XML = Path("/data/natalia/ADNI_synthseg_segs_mni"), Path("/home/ng24/spm/tpm/labels_Neuromorphometrics.xml")
GRID, RES = (181, 217, 181), 96
NEXT_DOOR = 10.0  # mm
SIDED = {  # FreeSurfer structure -> the atlas's names for the same place (each with its side)
    "Hippocampus": ["Hippocampus"], "Amygdala": ["Amygdala"], "Caudate": ["Caudate"], "Putamen": ["Putamen"], "Pallidum": ["Pallidum"],
    "Thalamus": ["Thalamus Proper"], "AccumbensArea": ["Accumbens Area"], "VentralDC": ["Ventral DC"],
    "LateralVentricle": ["Lateral Ventricle"], "InferiorLateralVentricle": ["Inf Lat Vent"],
    "CerebellumCortex": ["Cerebellum Exterior"], "CerebellumWM": ["Cerebellum White Matter"],
    "Entorhinal": ["Ent"], "Parahippocampal": ["PHG"], "Fusiform": ["FuG", "OFuG"], "InferiorTemporal": ["ITG"], "MiddleTemporal": ["MTG"],
    "SuperiorTemporal": ["STG", "PP", "PT"], "TransverseTemporal": ["TTG"], "TemporalPole": ["TMP"],
    "Insula": ["AIns", "PIns"], "PosteriorCingulate": ["MCgG"], "IsthmusCingulate": ["PCgG"], "RostralAnteriorCingulate": ["ACgG"],
    "Cuneus": ["Cun"], "Pericalcarine": ["Calc"], "Lingual": ["LiG"], "LateralOccipital": ["IOG", "MOG", "OCP"],
    "InferiorParietal": ["AnG"], "SuperiorParietal": ["SPL"], "Supramarginal": ["SMG", "PO"], "Precuneus": ["PCu"],
    "Postcentral": ["PoG"], "Precentral": ["PrG"], "SuperiorFrontal": ["SFG", "MSFG", "SMC"],
    "ParsOpercularis": ["OpIFG", "FO"], "ParsTriangularis": ["TrIFG"], "ParsOrbitalis": ["OrIFG"],
    "LateralOrbitofrontal": ["AOrG", "LOrG", "POrG"], "MedialOrbitofrontal": ["MOrG", "GRe", "MFC", "SCA"]}
MIDDLE = {"ThirdVentricle": ["3rd Ventricle"], "FourthVentricle": ["4th Ventricle"], "Brainstem": ["Brain Stem"]}


def atlas():
    return {int(i): n.strip() for i, n in re.findall(r"<index>(\d+)</index>\s*<name>([^<]+)</name>", XML.read_text())}


def label_sets(names):
    """FreeSurfer structure with its side -> the atlas's label numbers."""
    def numbers(side, words):
        got = [i for i, n in names.items() if any(n == side + w or n.startswith(side + w + " ") for w in words)]
        found = {w for w in words if any(names[i] == side + w or names[i].startswith(side + w + " ") for i in got)}
        assert found == set(words), (side, set(words) - found)
        return got
    sets = {s + k: numbers(s + " ", w) for k, w in SIDED.items() for s in ("Left", "Right")}
    return {**sets, **{k: numbers("", w) for k, w in MIDDLE.items()}}


def regions_1mm(geo, outside=16):
    """A 2 mm map's value at every 1 mm voxel: adni_bank's 2 mm blocks and centre box, undone. ``outside`` where it has none."""
    where = []
    for n in GRID:
        blocks = n // 2
        start = abs(blocks - RES) // 2
        i = (np.arange(n) - (n % 2) // 2) // 2  # the block a voxel falls in
        i = np.where((np.arange(n) >= (n % 2) // 2) & (i < blocks), i, -1)
        j = np.where(i < 0, -1, i - start if blocks >= RES else i + start)
        where.append(np.where((j >= 0) & (j < RES), j, -1))
    fine = np.full(GRID, outside, np.int64)
    ok = np.ix_(*(w >= 0 for w in where))
    got = geo[np.ix_(*(w[w >= 0] for w in where))].astype(np.int64)
    fine[ok] = np.where(got < 0, outside, got)
    return fine


def neighbourhoods(geo):
    """Every 1 mm voxel's pattern (its region, and the regions within 10 mm of it), and what each pattern says: (pattern of each voxel,
    patterns x 17 regions, patterns x 16 regions within 10 mm). Distances are taken on the 2 mm grid."""
    from scipy.ndimage import distance_transform_edt

    bits = np.zeros(geo.shape, np.int64)
    for r in range(16):
        bits |= (distance_transform_edt(geo != r, sampling=2.0) <= NEXT_DOOR).astype(np.int64) << r
    region = regions_1mm(geo)
    near = np.zeros(GRID, np.int64)
    for start in range(0, 16, 8):  # the same cut as the region map, eight regions at a time
        near |= np.where((got := regions_1mm(((bits >> start) & 255).astype(np.int16), outside=0)) > 0, got, 0) << start
    codes, pattern = np.unique(near * 17 + region, return_inverse=True)
    return pattern.reshape(GRID), np.eye(17)[codes % 17], ((codes // 17)[:, None] >> np.arange(16)) & 1


def shapes(geo):
    """Each region's place in words, its mirror image (the region its left-right flip covers most) and the regions it shares a border with."""
    sys.path.insert(0, str(CAUSAL / "stage317"))
    import plot317

    voxels = np.argwhere(geo >= 0)
    box = voxels.min(0), voxels.max(0)
    place = [plot317.place(np.argwhere(geo == r).mean(0), box, True) for r in range(16)]  # the left lies at the low end: labels and codes agree
    low, high = box[0][0], box[1][0]
    flipped = np.full_like(geo, -1)
    flipped[low : high + 1] = geo[low : high + 1][::-1]
    mirror = [int(np.bincount(flipped[(geo == r) & (flipped >= 0)], minlength=16).argmax()) for r in range(16)]
    touch = np.zeros((16, 16), int)
    for axis in range(3):
        a, b = (np.moveaxis(geo, axis, 0)[s].ravel() for s in (slice(0, -1), slice(1, None)))
        ok = (a >= 0) & (b >= 0) & (a != b)
        np.add.at(touch, (a[ok], b[ok]), 1)
    return {"place": place, "mirror": mirror, "shared_border_voxels": (touch + touch.T).tolist()}


def count(path, pattern, patterns):
    import nibabel as nib

    img = nib.load(path)
    assert img.shape == GRID and np.allclose(img.affine, [[1, 0, 0, -90], [0, 1, 0, -126], [0, 0, 1, -72], [0, 0, 0, 1]]), "another grid"
    lab = np.asarray(img.dataobj).astype(np.int64)
    return np.bincount((pattern * 256 + lab).ravel(), minlength=patterns * 256).reshape(patterns, 256)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--people", type=int, default=100)
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    from joblib import Parallel, delayed

    sys.path.insert(0, str(CAUSAL.parent))
    import adni_bank as B

    geo = np.load(CAUSAL / "stage305" / "geo16.npz")["GEO16"]
    fine = regions_1mm(geo)
    for r in range(16):  # the forward cut of the 1 mm map gives the 2 mm map back
        mean, _ = B.block_mean((fine == r).astype(np.float32), np.ones(GRID, bool), 2)
        assert np.array_equal(B.centre_box(mean, RES) > 0.5, geo == r), f"region {r} does not come back"
    pattern, region, near = neighbourhoods(geo)
    assert np.array_equal(region[pattern].argmax(-1), fine)
    names = atlas()
    sets = label_sets(names)
    paths = sorted(SEGS.glob("*/*_seg.nii.gz"))
    pick = np.sort(np.random.default_rng(320).choice(len(paths), min(a.people, len(paths)), replace=False))
    tables = np.array(Parallel(n_jobs=a.jobs)(delayed(count)(paths[i], pattern, len(region)) for i in pick), dtype=float)
    out = {}
    for name, ids in sets.items():
        t = tables[:, :, ids].sum(2)  # people x patterns
        t = t[t.sum(1) > 0]
        t /= t.sum(1, keepdims=True)
        out[name] = {"share": (t @ region)[:, :16].mean(0).round(4).tolist(), "within_10mm": (t @ near).mean(0).round(4).tolist(),
                     "labels": [names[i] for i in ids]}
    Path(a.out).write_text(json.dumps({"people": len(pick), **shapes(geo), "structures": out}, indent=1) + "\n")
    print(len(pick), "people,", len(out), "structures")


if __name__ == "__main__":
    main()
