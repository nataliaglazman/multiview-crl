"""Stage 165: the ADNI path end to end on a small fake bank, fake stage 156 cache and fake segmentations (no ADNI data).
Checks that it runs and writes a report; the numbers mean nothing.

    python smoke_adni.py SCRATCH_DIR
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import crop_readout as C  # noqa: E402
import region_adni as RA  # noqa: E402


def main(root):
    import nibabel as nib

    root = Path(root)
    bank, work, segs = root / "bank", root / "work", root / "segs"
    for d in (bank, work, segs):
        d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    anat = dict(np.load(HERE / "crops_anat.npz"))
    xyz = np.stack(np.meshgrid(*[np.arange(96)] * 3, indexing="ij"), -1)
    counts = {"train": 14, "val": 4, "test": 4}
    ids, n = {}, 0
    for split, k in counts.items():
        vols = {v: [] for v in ("t1", "flair")}
        ids[split] = []
        for i in range(k):
            r = 38 + rng.uniform(-2, 2)
            centre = np.array([48, 50, 46]) + rng.integers(-1, 2, 3)
            brain = np.linalg.norm(xyz - centre, axis=-1) < r
            for v in vols:
                x = rng.standard_normal((96, 96, 96)).astype(np.float32) * brain
                for c, m in anat.items():
                    x[m & brain] += rng.normal()
                vols[v].append(x.astype(np.float16))
            sid = f"900_S_{n:04d}"
            ids[split].append(sid)
            n += 1
        for v in vols:
            np.save(bank / f"{split}_{v}.npy", np.stack(vols[v]))
        np.save(bank / f"{split}_ids.npy", np.array(ids[split]))
    import name_content as N

    kept = ids["train"][:8] + ids["val"] + ids["test"]
    where = RA.bank_index(bank)
    geo = []
    for s in kept:
        sp, i = where[s]
        arrs = [np.load(bank / f"{sp}_{k}.npy", mmap_mode="r") for k in N.BANK_VIEWS]
        geo.append(sum((N.geometry_of(a[i]) for a in arrs), []))
    groups = RA.column_groups()
    ncol = max(j for cols in groups.values() for j in cols) + 1
    z = rng.standard_normal((len(kept), ncol))
    feats = {f"feat__{c}_{v}": np.zeros((len(kept), 3)) for c in anat for v in ("T1", "FLAIR")}
    np.savez(work / "inputs.npz", z=z, acq=np.zeros((len(kept), 2)), labels=np.zeros((len(kept), 2)),
             base=np.zeros((len(kept), 2)), geometry=np.array(geo), **feats)
    np.savez_compressed(work / "parcels.npz", domain=np.ones((96, 96, 96), bool))
    regions = {c: {v: {"raw": {g: 0.0 for g in groups}} for v in ("T1", "FLAIR")} for c in anat}
    (root / "score156.json").write_text(json.dumps({"sets": {"ANAT": {"step_a": {"regions": regions}}}}))
    sets, _ = C.seg_labels()
    filler = min(set(range(1, 256)) - {k for v in sets.values() for k in v})
    places = {"MT": (70, 100, 60), "V": (90, 120, 90), "LT": (40, 110, 60), "CX": (90, 160, 130), "DG": (100, 125, 80),
              "CB": (90, 60, 40)}
    for s in ids["train"][:-2] + kept[8:-1]:  # some subjects have no segmentation
        sp, i = where[s]
        brain = np.asarray(np.load(bank / f"{sp}_t1.npy", mmap_mode="r")[i]) != 0
        lab = np.zeros(C.SEG_GRID, np.int16)
        lab[to_seg(brain)] = filler
        assert np.array_equal(C.to_bank(lab != 0) >= 0.5, brain)
        for c, (x, y, zz) in places.items():
            dx, dy, dz = rng.integers(-3, 4, 3)
            lab[x + dx - 4:x + dx + 4, y + dy - 4:y + dy + 4, zz + dz - 4:zz + dz + 4] = sets[c][0]
        (segs / s).mkdir(exist_ok=True)
        nib.save(nib.Nifti1Image(lab, C.SEG_AFFINE), str(segs / s / f"{s}_seg.nii.gz"))
    C.PARITY = 10.0
    out = root / "readout.json"
    C.adni(out, work, root / "score156.json", bank, segs, jobs=2)
    rep = json.loads(out.read_text())
    assert set(rep["readouts"]) == set(C.ARMS_ADNI), rep.keys()
    assert all(len(rep["readouts"][a]) == len(rep["crops"]) for a in C.ARMS_ADNI)
    assert rep["segmentations"]["dice_below"] == 0, rep["segmentations"]
    assert any(o["M1_zero"] < 1 for o in rep["offsets"].values()), rep["offsets"]
    assert all(v["r2"] is not None for v in rep["reference"].values()), rep["reference"]
    C.rules(adni_path=out)
    print("SMOKE OK")


def to_seg(mask):
    """A 96^3 bank-grid mask on the 1 mm segmentation grid (each bank voxel's 2^3 block; C.to_bank's inverse)."""
    out = np.zeros(C.SEG_GRID, bool)
    idx = []
    for n in C.SEG_GRID:
        blocks = n // 2
        start = abs(blocks - 96) // 2
        b = np.arange(blocks * 2) // 2
        idx.append(b + start if blocks < 96 else b - start)
    ok = [(i >= 0) & (i < 96) for i in idx]
    sub = mask[np.ix_(*[np.clip(i, 0, 95) for i in idx])] & ok[0][:, None, None] & ok[1][None, :, None] \
        & ok[2][None, None, :]
    out[:len(idx[0]), :len(idx[1]), :len(idx[2])] = sub
    return out


if __name__ == "__main__":
    main(sys.argv[1])
