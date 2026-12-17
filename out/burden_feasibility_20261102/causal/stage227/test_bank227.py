"""Stage 227's bank on stand-ins (synthetic NIfTI subjects; no ADNI data).

1. End to end: a stand-in old bank made with adni_bank.prepare (N4 on) from FLAIRs shifted two voxels off their T1, and
   an aligned root whose FLAIRs sit on their T1. The new bank keeps the old ids minus the held-back subject the bank
   holds (a held-back subject outside the bank changes nothing), copies the T1 rows exactly, recomputes the original
   FLAIRs exactly (G1) and raises the box Dice (G3); the summary carries no subject ID.
2. The checks bite: a moved old FLAIR row (G1), a kept subject whose aligned FLAIR is a link to the original or has no
   transform, a kept subject missing from the aligned root, aligned FLAIRs shifted further off (G3) and a non-empty
   output folder each stop the build, writing nothing.

    python test_bank227.py OUT_DIR
"""

import json
import os
import shutil
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE.parents[3])]
import adni_bank as B  # noqa: E402
import bank227 as K  # noqa: E402

SHAPE = (24, 28, 24)
SUBJECTS = [f"{i:03d}_S_{1000 + i}" for i in range(12)]
SPLIT = {"train": SUBJECTS[:6], "val": SUBJECTS[6:9], "test": SUBJECTS[9:11]}  # SUBJECTS[11]: not in the bank
HELD = [SUBJECTS[4], SUBJECTS[11]]
SETTINGS = {"bias_correction": "n4", "k": 2, "res": 8, "spacing": 2.0}


def save(arr, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(arr, np.eye(4)), str(path))


def world(out):
    rng = np.random.default_rng(0)
    g = np.stack(np.meshgrid(*[np.linspace(-1, 1, n) for n in SHAPE], indexing="ij"))
    brain = ((g ** 2).sum(0) < 0.75).astype(np.uint8)
    orig, aligned = out / "orig", out / "aligned"
    for s in SUBJECTS:
        tissue = np.cumsum(rng.standard_normal(SHAPE), 0) * 0.1 + 3 + g[0]
        t1 = (tissue * brain).astype(np.float32)
        fl = ((6 - tissue) * brain).astype(np.float32)
        save(t1, orig / s / "t1" / f"{s}_T1.nii.gz")
        save(brain, orig / s / "t1" / f"{s}_T1_brain_mask.nii.gz")
        save(np.roll(fl, 2, 0), orig / s / "t2" / f"{s}_FLAIR.nii.gz")
        save(np.roll(brain, 2, 0), orig / s / "t2" / f"{s}_FLAIR_brain_mask.nii.gz")
        (aligned / s / "t1").mkdir(parents=True, exist_ok=True)
        for f in (orig / s / "t1").iterdir():
            os.symlink(f, aligned / s / "t1" / f.name)
        if s in HELD:
            continue
        save(fl, aligned / s / "t2" / f"{s}_FLAIR.nii.gz")
        save(brain, aligned / s / "t2" / f"{s}_FLAIR_brain_mask.nii.gz")
        (aligned / s / "t2" / "flair_to_t1.tfm").write_text("stand-in\n")
    labels = out / "labels.csv"
    labels.write_text("Subject,Group\n" + "".join(f"{s},{['AD', 'CN', 'MCI'][i % 3]}\n" for i, s in enumerate(SUBJECTS)))
    old = out / "old"
    old.mkdir()
    items = {it["subject"]: it for it in B.resolve(str(orig), str(labels), None)[0]}
    for sp, ids in SPLIT.items():
        np.save(old / f"{sp}_ids.npy", np.asarray(ids, dtype=str))
        for view in ("t1", "flair"):
            np.save(old / f"{sp}_{view}.npy",
                    np.stack([B.prepare(items[s], view, SETTINGS)[0] for s in ids]).astype(np.float16))
    meta = {"bias_correction": "n4", "block": 2, "res": 8, "spacing_mm": 2.0,
            "counts": {sp: {"resolved": len(ids), "excluded": 0, "kept": len(ids)} for sp, ids in SPLIT.items()}}
    (old / "bank_meta.json").write_text(json.dumps(meta))
    (out / "held.txt").write_text("\n".join(HELD) + "\n")
    return orig, aligned, labels, old


def argv(out, new, aligned=None, old=None):
    return [str(out / new), "--old", str(old or out / "old"), "--original-root", str(out / "orig"),
            "--aligned-root", str(aligned or out / "aligned"), "--labels", str(out / "labels.csv"),
            "--held-back", str(out / "held.txt"), "--summary", str(out / f"{new}.json"), "--workers", "2"]


def test_end_to_end(out):
    K.CHECK_PER_SPLIT = 3
    K.main(argv(out, "new"))
    rep = json.loads((out / "new.json").read_text())
    assert rep["done"] and rep["dropped_in_bank"] == 1, rep
    assert rep["rows"]["train"] == {"old": 6, "dropped": 1, "new": 5}, rep["rows"]
    assert rep["G1"]["exactly_equal"] == rep["G1"]["subjects"] == 8 and rep["G1"]["max_abs_diff"] == 0.0, rep["G1"]
    assert rep["G3"]["box_dice_median_new"] > rep["G3"]["box_dice_median_old"], rep["G3"]
    for sp, ids in SPLIT.items():
        kept = [s for s in ids if s not in HELD]
        assert list(np.load(out / "new" / f"{sp}_ids.npy")) == kept
        old_t1 = np.load(out / "old" / f"{sp}_t1.npy")
        new_t1 = np.load(out / "new" / f"{sp}_t1.npy")
        assert np.array_equal(new_t1, old_t1[[ids.index(s) for s in kept]]), sp
        new_fl = np.load(out / "new" / f"{sp}_flair.npy")
        assert new_fl.dtype == np.float16 and new_fl.shape == new_t1.shape
        # the aligned FLAIR's brain sits on the T1's
        assert all(np.array_equal(new_fl[j] != 0, new_t1[j] != 0) for j in range(len(kept))), sp
    meta = json.loads((out / "new" / "bank_meta.json").read_text())
    assert meta["counts"]["train"]["kept"] == 5 and "stage227" in meta
    assert "_S_" not in (out / "new.json").read_text()
    print(f"end to end: passes; G1 {rep['G1']['exactly_equal']}/{rep['G1']['subjects']} exact; box Dice "
          f"{rep['G3']['box_dice_median_old']:.3f} -> {rep['G3']['box_dice_median_new']:.3f}; one held-back bank "
          f"subject dropped")


def expect_stop(out, name, words, **kw):
    try:
        K.main(argv(out, name, **kw))
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    assert not (out / name).exists() or not any((out / name).iterdir()), f"{name} was written"


def variant(out, name):
    dst = out / name
    shutil.copytree(out / "aligned", dst, symlinks=True)
    return dst


def test_checks_bite(out):
    moved = out / "old_moved"
    shutil.copytree(out / "old", moved)
    x = np.load(moved / "val_flair.npy")
    x[:] += np.float16(0.05)
    np.save(moved / "val_flair.npy", x)
    expect_stop(out, "bad_g1", "G1", old=moved)

    s = SUBJECTS[1]
    a = variant(out, "aligned_link")
    f = a / s / "t2" / f"{s}_FLAIR.nii.gz"
    f.unlink()
    os.symlink(out / "orig" / s / "t2" / f"{s}_FLAIR.nii.gz", f)
    expect_stop(out, "bad_link", "is not an aligned one", aligned=a)

    a = variant(out, "aligned_notfm")
    (a / s / "t2" / "flair_to_t1.tfm").unlink()
    expect_stop(out, "bad_tfm", "is not an aligned one", aligned=a)

    a = variant(out, "aligned_missing")
    shutil.rmtree(a / s / "t2")
    expect_stop(out, "bad_missing", "does not resolve under the aligned root", aligned=a)

    a = variant(out, "aligned_worse")
    for d in a.iterdir():
        for f in (d / "t2").glob("*.nii.gz") if (d / "t2").exists() else []:
            img = nib.load(str(f))
            nib.save(nib.Nifti1Image(np.roll(np.asarray(img.dataobj), -3, 0), np.eye(4)), str(f))
    expect_stop(out, "bad_g3", "G3", aligned=a)

    (out / "full").mkdir()
    (out / "full" / "x").write_text("x")
    try:
        K.main(argv(out, "full"))
    except SystemExit as e:
        assert "not empty" in str(e), e
    else:
        raise AssertionError("a non-empty output folder was not refused")
    print("checks bite: a moved old FLAIR row, an aligned FLAIR that is a link or has no transform, a missing aligned "
          "subject, worse-aligned FLAIRs and a non-empty output each stop the build, writing nothing")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    world(out)
    test_end_to_end(out)
    test_checks_bite(out)
    print("TEST BANK227 PASSES")
