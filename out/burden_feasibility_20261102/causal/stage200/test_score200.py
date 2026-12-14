"""Stage 200's scorer on stand-ins (no ADNI data).

1. Helpers: the best parcel per group, the parcel holding most of an anatomical crop, and R200's verdicts on either
   side of the .05 gain.
2. End to end on stage 197's stand-in builder (a fake 2 mm bank on a 40^3 grid, 112 subjects, a fake stage 156 work
   folder), extended with stage 156's grid parcels (its `geometric` on a domain from the bank), their cached T1 and
   FLAIR features and step A, and fake stretch maps (each scan's smoothed difference from the training mean) with
   stage 197's score on them: every check passes, every part of the report is there, no ID-like string appears and
   the rules print. The reads at n = 112 mean nothing.
3. The parcel check bites: with two of GEO8's labels swapped in parcels.npz, the job stops before reading.

    python test_score200.py OUT_DIR
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage197")]
import test_score197 as T7  # noqa: E402  (puts stage197, stage179, stage156 and the repo's folder on sys.path)
import region_adni as R  # noqa: E402
import score197 as SC7  # noqa: E402
import score200 as SC  # noqa: E402

SPLITS = ("train", "val", "test")


def test_helpers():
    rows = {"P0": {"raw": {"A": 0.1}, "unique": {"A": 0.3}}, "P1": {"raw": {"A": 0.2}, "unique": {"A": -0.1}}}
    b = SC.best(rows, ["A"])
    assert b["raw"]["A"] == ["P1", 0.2] and b["unique"]["A"] == ["P0", 0.3], b
    labels = np.full((4, 4, 4), -1, np.int16)
    labels[:2] = 0
    labels[2:] = 1
    SC.GRIDS["T2"] = 2
    crop = np.zeros((4, 4, 4), bool)
    crop[1:4, 0, 0] = True  # one voxel in parcel 0, two in parcel 1
    assert SC.overlap(crop, labels, "T2") == ("T2_01", 2 / 3)
    del SC.GRIDS["T2"]

    def verdict(mt, dg):
        bs = {"unique": {"MTL": ["GEO64_00", mt], "DGM": ["GEO64_01", dg]}}
        return SC.summarize(bs, {"MTL": 0.08, "DGM": 0.14})["verdict"]

    assert verdict(0.14, 0.20) == "agnostic parcels are enough"  # gains .06 and .06
    assert verdict(0.14, 0.18) == "partly (MT-MTL)"  # gains .06 and .04
    assert verdict(0.12, 0.20) == "partly (DG-DGM)"  # gains .04 and .06
    assert verdict(0.12, 0.10) == "they do not"
    print("helpers: best parcel, overlap parcel, verdicts on either side of the .05 gain")


def build(out):
    bank, work = T7.build(out)
    x = {sp: np.load(bank / f"{sp}_t1.npy").astype(np.float32) for sp in SPLITS}
    fl = np.load(bank / "train_flair.npy").astype(np.float32)
    sd = np.maximum(x["train"].std(0), fl.std(0))
    domain = sd > R.DOMAIN * sd.max()
    parcels = {name: R.geometric(domain, k) for name, k in SC.GRIDS.items() if name in SC.CACHED}
    np.savez_compressed(work / "parcels.npz", **parcels, domain=domain)
    masks = {c: m for name in SC.CACHED for c, m in SC.grid_masks(parcels[name], name).items()}
    vox, _ = R.crop_voxels(bank, masks)
    where = R.bank_index(bank)
    ids = list(where)
    d = dict(np.load(work / "inputs.npz", allow_pickle=True))
    for c in masks:
        for v in R.VIEWS:
            per = {sp: vox[(sp, v)][c] for sp in SPLITS}
            rows = np.stack([per[where[s][0]][where[s][1]] for s in ids])
            d[f"feat__{c}_{v}"] = R.pcs(per["train"], rows)
    np.savez(work / "inputs.npz", **d)
    z, _, ff, _ = R.load_work(work)
    cached = json.loads((out / "stage156_score.json").read_text())
    groups = R.column_groups()
    for name in SC.CACHED:
        crops = R.set_crops(name, ff)
        step, _ = R.step_a(ff, crops, z, groups, {c: int(masks[c].sum()) for c in crops}, 8)
        cached["sets"][name] = {"step_a": step}
    (out / "stage156_score.json").write_text(json.dumps(cached))
    maps = out / "maps"
    maps.mkdir(exist_ok=True)
    from scipy import ndimage

    mean = x["train"].mean(0)
    q = {}
    for sp in SPLITS:
        shutil.copy(bank / f"{sp}_ids.npy", maps / f"{sp}_ids.npy")
        jac = np.stack([ndimage.gaussian_filter(v - mean, 1.0) for v in x[sp]]).astype(np.float32)
        np.save(maps / f"{sp}_jac.npy", jac)
        q[sp] = {"floored_voxels": 0, "brain_voxels": int(domain.sum()) * len(jac), "corr_before": 0.7,
                 "corr_after": 0.9}
    (maps / "stretch197.json").write_text(json.dumps(q))
    SC7.VENT_CHECK, SC7.FLOORED_MAX = -1.0, 1.0
    SC7.main([str(out / "score197.json"), "--work", str(work), "--bank", str(bank), "--maps", str(maps), "--crops",
              str(out / "crops_anat.npz"), "--cached156", str(out / "stage156_score.json"), "--jobs", "8",
              "--subjects-from-bank"])
    return bank, work, maps


def args(out, work, name):
    return [str(out / name), "--work", str(work), "--bank", str(out / "bank"), "--maps", str(out / "maps"),
            "--crops", str(out / "crops_anat.npz"), "--cached156", str(out / "stage156_score.json"),
            "--cached197", str(out / "score197.json"), "--jobs", "8", "--subjects-from-bank"]


def test_end_to_end(out):
    bank, work, maps = build(out)
    SC.main(args(out, work, "score.json"))
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    for part in ("stretch", "t1", "null", "anat_stretch", "anat_t1", "baseline", "best", "overlap", "kept", "r200",
                 "sizes", "finite"):
        assert part in rep, f"the report lacks {part}"
    assert "stopped" not in rep and all(rep["finite"].values())
    assert {k: len(v) for k, v in rep["sizes"].items()} == SC.GRIDS
    assert len(rep["null"]) == 64 and len(rep["t1"]["GEO64"]) == 64
    for name in SC.GRIDS:
        assert set(rep["stretch"][name]) == set(rep["sizes"][name])
    assert "_S_" not in json.dumps(rep), "an ID-like string in the report"
    assert "rule R200:" in (out / "rules.txt").read_text()
    print("end to end: passes;", rep["r200"]["verdict"], "(stand-in, n = 112)")
    return work


def test_parcel_check(out, work):
    bad = out / "work_bad"
    shutil.copytree(work, bad, dirs_exist_ok=True)
    p = dict(np.load(bad / "parcels.npz"))
    g = p["GEO8"].copy()
    g[p["GEO8"] == 0], g[p["GEO8"] == 1] = 1, 0
    p["GEO8"] = g
    np.savez_compressed(bad / "parcels.npz", **p)
    try:
        SC.main(args(out, bad, "score_bad.json"))
    except SystemExit as e:
        assert "reproduce" in str(e), e
    else:
        raise AssertionError("the swapped parcels were not caught")
    rep = json.loads((out / "score_bad.json").read_text())
    assert "reproduce" in rep["stopped"] and "stretch" not in rep
    print("parcel check: two swapped GEO8 labels stop the job before any read")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_helpers()
    work = test_end_to_end(out)
    test_parcel_check(out, work)
    print("TEST SCORE200 PASSES")
