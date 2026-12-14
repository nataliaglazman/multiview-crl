"""Stage 186's exposure table (rules in causal/stage186/NOTES.md, 11 Dec about 13:15, amendment A1 13:18), built on the PC
from SPM's group Neuromorphometrics atlas only (no subject's data): each FreeSurfer measure's structure on the bank's
2 mm 96^3 box and the share of its voxels that training's shifts and rotations can carry out of the box.

    python edge_map.py build        exposure.json, labels_2mm.npz (the atlas's labels on the bank's 2 mm box)
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0, str(D))
import adni_bank as B  # noqa: E402

ATLAS = Path("/home/ng24/spm/tpm/labels_Neuromorphometrics.nii")
XML = Path("/home/ng24/spm/tpm/labels_Neuromorphometrics.xml")
NAMES = HERE / "measure_names.json"
GRID = (181, 217, 181)
AFFINE = np.array([[1.0, 0, 0, -90], [0, 1.0, 0, -126], [0, 0, 1.0, -72], [0, 0, 0, 1]])
K, RES = 2, 96
SHIFT, DEGREES = 3, 3  # warm.py --jitter 3 --rotate 3, in 2 mm voxels and degrees
LABEL_SHARE = 0.5  # a 2 mm voxel belongs to a label when at least half its block does
SUBCORTICAL = {
    "AccumbensArea": ["Accumbens Area"], "Amygdala": ["Amygdala"], "Brainstem": ["Brain Stem"], "Caudate": ["Caudate"],
    "CerebellumCortex": ["Cerebellum Exterior"], "CerebellumWM": ["Cerebellum White Matter"],
    "FourthVentricle": ["4th Ventricle"], "Hippocampus": ["Hippocampus"], "InferiorLateralVentricle": ["Inf Lat Vent"],
    "LateralVentricle": ["Lateral Ventricle"], "Pallidum": ["Pallidum"], "Putamen": ["Putamen"],
    "Thalamus": ["Thalamus Proper"], "ThirdVentricle": ["3rd Ventricle"], "VentralDC": ["Ventral DC"],
}
CORTICAL = {  # Desikan region -> Neuromorphometrics labels (approximate correspondences, fixed before any result)
    "Bankssts": ["STG superior temporal gyrus", "MTG middle temporal gyrus"],
    "CaudalAnteriorCingulate": ["MCgG middle cingulate gyrus"],
    "CaudalMiddleFrontal": ["MFG middle frontal gyrus"],
    "Cuneus": ["Cun cuneus"],
    "Entorhinal": ["Ent entorhinal area"],
    "FrontalPole": ["FRP frontal pole"],
    "Fusiform": ["FuG fusiform gyrus"],
    "InferiorParietal": ["AnG angular gyrus"],
    "InferiorTemporal": ["ITG inferior temporal gyrus"],
    "Insula": ["AIns anterior insula", "PIns posterior insula"],
    "IsthmusCingulate": ["PCgG posterior cingulate gyrus"],
    "LateralOccipital": ["IOG inferior occipital gyrus", "MOG middle occipital gyrus", "SOG superior occipital gyrus",
                         "OCP occipital pole"],
    "LateralOrbitofrontal": ["LOrG lateral orbital gyrus", "POrG posterior orbital gyrus"],
    "Lingual": ["LiG lingual gyrus"],
    "MedialOrbitofrontal": ["MOrG medial orbital gyrus", "GRe gyrus rectus"],
    "MiddleTemporal": ["MTG middle temporal gyrus"],
    "Paracentral": ["MPrG precentral gyrus medial segment", "MPoG postcentral gyrus medial segment"],
    "Parahippocampal": ["PHG parahippocampal gyrus"],
    "ParsOpercularis": ["OpIFG opercular part of the inferior frontal gyrus"],
    "ParsOrbitalis": ["OrIFG orbital part of the inferior frontal gyrus"],
    "ParsTriangularis": ["TrIFG triangular part of the inferior frontal gyrus"],
    "Pericalcarine": ["Calc calcarine cortex"],
    "Postcentral": ["PoG postcentral gyrus"],
    "PosteriorCingulate": ["MCgG middle cingulate gyrus", "PCgG posterior cingulate gyrus"],
    "Precentral": ["PrG precentral gyrus"],
    "Precuneus": ["PCu precuneus"],
    "RostralAnteriorCingulate": ["ACgG anterior cingulate gyrus"],
    "RostralMiddleFrontal": ["MFG middle frontal gyrus"],
    "SuperiorFrontal": ["SFG superior frontal gyrus", "MSFG superior frontal gyrus medial segment"],
    "SuperiorParietal": ["SPL superior parietal lobule"],
    "SuperiorTemporal": ["STG superior temporal gyrus"],
    "Supramarginal": ["SMG supramarginal gyrus"],
    "TemporalPole": ["TMP temporal pole"],
    "TransverseTemporal": ["TTG transverse temporal gyrus"],
}
TABLE = {**SUBCORTICAL, **CORTICAL}


def atlas_names():
    text = XML.read_text()
    return {int(i): n.strip() for i, n in re.findall(r"<index>(\d+)</index>\s*<name>([^<]+)</name>", text)}


def atlas_on_grid():
    """SPM's atlas on the bank's 1 mm grid by world coordinates (nearest label; 0 outside the atlas)."""
    import nibabel as nib

    img = nib.load(ATLAS)
    lab = np.asarray(img.dataobj).astype(np.int32)
    to_atlas = np.linalg.inv(img.affine) @ AFFINE
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in GRID], indexing="ij"), -1).reshape(-1, 3)
    src = np.rint(ijk @ to_atlas[:3, :3].T + to_atlas[:3, 3]).astype(int)
    ok = np.all((src >= 0) & (src < lab.shape), axis=1)
    out = np.zeros(len(ijk), np.int32)
    out[ok] = lab[src[ok, 0], src[ok, 1], src[ok, 2]]
    return out.reshape(GRID)


def to_bank(fraction):
    """stage 156's to_bank: each 2^3 block's mean, the box adni_bank cuts."""
    mean, _ = B.block_mean(fraction.astype(np.float32), np.ones(GRID, bool), K)
    return B.centre_box(mean, RES)


def box_distance():
    """Each 2 mm voxel's distance (voxels) to the nearest face of the 96^3 box (amendment A1)."""
    i = np.arange(RES)
    d1 = np.minimum(i, RES - 1 - i) + 0.5
    return np.minimum.reduce(np.meshgrid(d1, d1, d1, indexing="ij"))


def field_distance():
    """Described: distance to the nearest voxel outside the field (to_bank of all ones < .5), box faces outside."""
    from scipy import ndimage

    field = to_bank(np.ones(GRID, np.float32)) >= 0.5
    padded = np.pad(field, 1)
    return ndimage.distance_transform_edt(padded)[1:-1, 1:-1, 1:-1]


def reach():
    c = (RES - 1) / 2
    i = np.arange(RES) - c
    r = np.sqrt(sum(a**2 for a in np.meshgrid(i, i, i, indexing="ij")))
    return SHIFT + r * np.sin(np.deg2rad(DEGREES)), r


def parse(name):
    """FreeSurfer measure name -> (hemisphere or None, region)."""
    m = re.match(r"^(Left|Right)?([A-Za-z]+)", name)
    return m.group(1), m.group(2)


def structures(names_by_code, atlas_names):
    by_name = {v: k for k, v in atlas_names.items()}
    out, unplaced = {}, []
    for code, name in names_by_code.items():
        hemi, region = parse(name)
        if region not in TABLE:
            unplaced.append(code)
            continue
        ids = []
        for lab in TABLE[region]:
            full = [f"{hemi} {lab}"] if hemi else [lab, f"Left {lab}", f"Right {lab}"]
            hit = [by_name[f] for f in full if f in by_name]
            if not hit:
                raise SystemExit(f"{code} {name}: no atlas label for {lab}")
            ids += hit
        out[code] = sorted(set(ids))
    return out, sorted(unplaced)


def build(out_path):
    names = json.loads(NAMES.read_text())
    an = atlas_names()
    lab1 = atlas_on_grid()
    placed, unplaced = structures(names, an)
    labels = sorted({i for ids in placed.values() for i in ids})
    masks = {i: to_bank((lab1 == i).astype(np.float32)) >= LABEL_SHARE for i in labels}
    rch, r = reach()
    exposed_box = box_distance() <= rch
    exposed_field = field_distance() <= rch
    label_map = np.zeros((RES,) * 3, np.int16)
    for i, m in masks.items():
        label_map[m] = i
    np.savez_compressed(Path(out_path).with_name("labels_2mm.npz"), labels=label_map)
    table = {}
    for code, ids in placed.items():
        m = np.logical_or.reduce([masks[i] for i in ids])
        n = int(m.sum())
        table[code] = {"name": names[code], "labels": [an[i] for i in ids], "ids": ids, "voxels": n,
                       "exposure": float(exposed_box[m].mean()) if n else None,
                       "exposure_field": float(exposed_field[m].mean()) if n else None,
                       "centre_distance": float(r[m].mean()) if n else None}
    report = {"atlas": str(ATLAS), "grid": GRID, "res": RES, "shift": SHIFT, "degrees": DEGREES,
              "label_share": LABEL_SHARE, "measures": table, "unplaced": {c: names[c] for c in unplaced}}
    Path(out_path).write_text(json.dumps(report, indent=1))
    ex = sorted(((v["exposure"] or 0, c, v["name"]) for c, v in table.items()), reverse=True)
    print(f"{len(table)} placed, {len(unplaced)} unplaced; exposure >= .05: {sum(e >= .05 for e, _, _ in ex)}; "
          f"< .01: {sum(e < .01 for e, _, _ in ex)}; empty structures: {[c for c, v in table.items() if not v['voxels']]}")
    for e, c, n in ex[:40]:
        print(f"  {c:<8} {n:<40} {e:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default=str(HERE / "exposure.json"))
    a = ap.parse_args()
    build(a.out)


if __name__ == "__main__":
    main()
