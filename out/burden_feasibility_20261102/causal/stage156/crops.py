"""Stage 156 (rules in HANDOFF section 6, written 8 Dec about 09:45, before this code ran): the anatomical crop set
ANAT, built on the PC from the per-subject Neuromorphometrics labels in /data/natalia/ADNI_synthseg_segs_mni (the
bank's 1 mm MNI grid, 181 x 217 x 181). Only population aggregates are written: per crop, the 2 mm (96^3) mask of the
blocks that at least half the subjects label as the crop. No subject's file or name leaves this script.

    python crops.py build [--jobs 8]      crops_anat.npz, crops.json, render/crops_anat.png
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0, str(D))
import adni_bank as B  # noqa: E402

SEGS = Path("/data/natalia/ADNI_synthseg_segs_mni")
XML = Path("/home/ng24/spm/tpm/labels_Neuromorphometrics.xml")
GRID = (181, 217, 181)
AFFINE = np.array([[1.0, 0, 0, -90], [0, 1.0, 0, -126], [0, 0, 1.0, -72], [0, 0, 0, 1]])
K, RES = 2, 96
MAJORITY = 0.5
PV_MM = 6.0
MIN_VOXELS = 100
CSF = "CSF"
# Each crop as Neuromorphometrics names (both hemispheres where the atlas splits them), fixed in the rules.
CROPS = {
    "MT": ["Hippocampus", "Amygdala", "Ent entorhinal area", "PHG parahippocampal gyrus"],
    "V": ["Lateral Ventricle", "Inf Lat Vent", "3rd Ventricle"],
    "LT": ["ITG inferior temporal gyrus", "MTG middle temporal gyrus", "STG superior temporal gyrus",
           "TMP temporal pole", "FuG fusiform gyrus", "PP planum polare", "PT planum temporale",
           "TTG transverse temporal gyrus"],
    "DG": ["Caudate", "Putamen", "Pallidum", "Thalamus Proper", "Accumbens Area"],
    "CB": ["Cerebellum Exterior", "Cerebellum White Matter", "Cerebellar Vermal Lobules I-V",
           "Cerebellar Vermal Lobules VI-VII", "Cerebellar Vermal Lobules VIII-X", "Brain Stem"],
}
# CX: every cortical label (index 100 and up) except MT's and LT's, the cingulate gyri, the insula and the central
# operculum. PV: built from V (below).
CX_EXCLUDED = ("ACgG", "MCgG", "PCgG", "AIns", "PIns", "CO central operculum")
ORDER = ("MT", "V", "PV", "LT", "CX", "DG", "CB")


def atlas():
    text = XML.read_text()
    return {int(i): n.strip() for i, n in re.findall(r"<index>(\d+)</index>\s*<name>([^<]+)</name>", text)}


def bare(name):
    return re.sub(r"^(Left|Right) ", "", name)


def label_sets(names):
    sets = {c: sorted(i for i, n in names.items() if bare(n) in want) for c, want in CROPS.items()}
    taken = set(sets["MT"]) | set(sets["LT"])
    sets["CX"] = sorted(i for i, n in names.items() if i >= 100 and i not in taken
                        and not any(x in n for x in CX_EXCLUDED))
    missing = {c: [w for w in want if not any(bare(names[i]) == w for i in sets[c])] for c, want in CROPS.items()}
    if any(missing.values()):
        raise SystemExit(f"names not in the atlas: {missing}")
    sets["CSF"] = [i for i, n in names.items() if n == CSF]
    sets["named"] = sorted(names)
    return sets


def counts_of(paths, sets):
    import nibabel as nib

    keys = [c for c in sets] + ["labelled"]
    out = {k: np.zeros(GRID, np.uint16) for k in keys}
    for p in paths:
        img = nib.load(p)
        if img.shape != GRID or not np.allclose(img.affine, AFFINE):
            raise ValueError("a segmentation is not on the bank's grid")
        lab = np.asarray(img.dataobj).astype(np.int32)
        for c, ids in sets.items():
            out[c] += np.isin(lab, ids)
        out["labelled"] += lab != 0
    return out


def to_bank(fraction):
    """A 1 mm fraction map on the bank's 2 mm 96^3 grid: each 2^3 block's mean, the box adni_bank cuts."""
    ones = np.ones(GRID, bool)
    mean, _ = B.block_mean(fraction.astype(np.float32), ones, K)
    return B.centre_box(mean, RES)


def build(jobs):
    from joblib import Parallel, delayed
    from scipy import ndimage

    names = atlas()
    sets = label_sets(names)
    paths = sorted(SEGS.glob("*/*_seg.nii.gz"))
    chunks = np.array_split(np.arange(len(paths)), jobs * 4)
    parts = Parallel(n_jobs=jobs, backend="loky")(delayed(counts_of)([paths[i] for i in c], sets) for c in chunks)
    n = len(paths)
    frac = {k: sum(p[k].astype(np.float64) for p in parts) / n for k in parts[0]}
    major = {c: frac[c] >= MAJORITY for c in CROPS}
    major["CX"] = frac["CX"] >= MAJORITY
    near = ndimage.distance_transform_edt(~major["V"]) <= PV_MM
    major["PV"] = near & ~major["V"] & (frac["named"] < MAJORITY)
    blocks = {c: to_bank(major[c].astype(np.float32)) for c in ORDER}
    stack = np.stack([blocks[c] for c in ORDER])
    best = stack.argmax(0)
    masks, info = {}, {}
    for j, c in enumerate(ORDER):
        m = (stack[j] >= 0.5) & (best == j)
        dilated = False
        if m.sum() < MIN_VOXELS:
            m = ndimage.binary_dilation(m) & ~np.isin(best, [i for i in range(len(ORDER)) if i != j]) | m
            dilated = True
        if m.sum() < MIN_VOXELS:
            info[c] = {"dropped": True, "voxels_2mm": int(m.sum())}
            continue
        masks[c] = m
        info[c] = {"voxels_2mm": int(m.sum()), "voxels_1mm": int(major[c].sum()), "dilated": dilated,
                   "labels": {str(i): names[i] for i in sets.get(c, [])} if c in sets else None}
    np.savez_compressed(HERE / "crops_anat.npz", **masks)
    background = to_bank(frac["labelled"].astype(np.float32))
    np.savez_compressed(HERE / "render" / "population.npz", labelled=background.astype(np.float16))
    meta = {"segmentations": n, "subjects_used": "all segmentations on the PC (the bank's split list is not here; a "
            "majority vote leaks no single subject)", "majority": MAJORITY, "pv_mm": PV_MM, "grid_1mm": GRID,
            "block": K, "res": RES, "order": [c for c in ORDER if c in masks], "crops": info,
            "pv_rule": "within 6 mm of V's 1 mm mask, not V, and in no named Neuromorphometrics structure (CSF "
                       "included) in at least half the subjects; white matter carries only unnamed labels (43, 81-95)"}
    (HERE / "crops.json").write_text(json.dumps(meta, indent=1) + "\n")
    digest = hashlib.sha256((HERE / "crops_anat.npz").read_bytes()).hexdigest()
    print(f"{n} segmentations; " + ", ".join(f"{c} {masks[c].sum()}" for c in masks) + f"; sha256 {digest[:12]}")
    draw(masks, background, HERE / "render" / "crops_anat.png")


def draw(masks, background, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = plt.get_cmap("tab10")
    planes = (("axial", 2, 40), ("axial", 2, 30), ("coronal", 1, 45), ("coronal", 1, 58), ("sagittal", 0, 32),
              ("sagittal", 0, 48))
    fig, axes = plt.subplots(1, len(planes), figsize=(3.0 * len(planes), 3.4))
    for ax, (plane, axis, index) in zip(axes, planes):
        def sl(a):
            return np.rot90(np.take(a, index, axis=axis))
        ax.imshow(sl(background), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        for j, (c, m) in enumerate(masks.items()):
            rgba = np.zeros(sl(m).shape + (4,))
            rgba[sl(m)] = (*colours(j)[:3], 0.6)
            ax.imshow(rgba, interpolation="nearest")
        ax.set_title(f"{plane} {index}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours(j)) for j in range(len(masks))]
    fig.legend(handles, list(masks), loc="lower center", ncol=len(masks), fontsize=9)
    fig.suptitle("Stage 156: ANAT crops on the 2 mm 96^3 grid, over the share of subjects labelled (population)",
                 fontsize=10)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=110, bbox_inches="tight")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    (HERE / "render").mkdir(exist_ok=True)
    build(a.jobs)


if __name__ == "__main__":
    main()
