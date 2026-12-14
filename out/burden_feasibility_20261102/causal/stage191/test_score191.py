"""Stage 191's scorer on stand-ins (no ADNI data).

1. End to end: a fake 2 mm bank (96^3, T1 only, its brain drawn from the fake segmentations so Dice is 1), fake
   SynthSeg segmentations on the 1 mm MNI grid (181 x 217 x 181), and fake stage 156 targets in GROUPS' column order.
   By construction, each matched VENT and MTL structure's own variation is shared by both tools, while each DGM
   structure's FreeSurfer value carries its own variation that the segmentation does not see. So the control must
   pass, MTL must read "real" and DGM "mostly tool-specific". ASYM is computed from the volumes, as stage 156 does.
2. R191's verdicts at their thresholds, on made-up agreements.

    python test_score191.py OUT_DIR
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PATH = [str(HERE), str(HERE.parent / "stage179"), str(HERE.parent / "stage156"), str(HERE.parents[1])]
sys.path[:0] = PATH
import region_adni as R  # noqa: E402
import score191 as S  # noqa: E402

SPLITS = {"train": 80, "val": 15, "test": 15}


def blob(shape, centre, radius):
    c = np.indices(shape, sparse=True)
    return sum((ci - m) ** 2 for ci, m in zip(c, centre)) < radius ** 2


def build(out):
    import nibabel as nib

    rng = np.random.default_rng(191)
    n = sum(SPLITS.values())
    ids = [f"stand{i:04d}" for i in range(n)]
    shared = rng.standard_normal(n)
    labels = sorted({lab for m in S.MATCH.values() for lab in m.values()})
    own = {lab: rng.standard_normal(n) for lab in labels}
    centres = {lab: (30 + 11 * (k % 11), 50 + 12 * (k // 11), 90) for k, lab in enumerate(labels)}
    segs = out / "segs"
    brains = []
    for i, s in enumerate(ids):
        lab = np.zeros(S.SEG_GRID, np.int16)
        lab[blob(S.SEG_GRID, (90, 108, 90), 62)] = 44
        for k, l in enumerate(labels):
            radius = 4.0 * np.exp(0.06 * shared[i] + 0.06 * own[l][i])
            lab[blob(S.SEG_GRID, centres[l], radius)] = l
        (segs / s).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(lab, S.SEG_AFFINE), str(segs / s / f"{s}_seg.nii.gz"))
        brains.append(S.to_bank(lab != 0) >= 0.5)
        counts = np.bincount(lab.ravel(), minlength=256)
        for l in labels:
            own[f"count{l}"] = own.get(f"count{l}", np.zeros(n))
            own[f"count{l}"][i] = counts[l]
    bank = out / "bank"
    bank.mkdir(parents=True, exist_ok=True)
    start = 0
    for split, k in SPLITS.items():
        np.save(bank / f"{split}_ids.npy", np.array(ids[start:start + k], dtype=object), allow_pickle=True)
        np.save(bank / f"{split}_t1.npy", np.stack(brains[start:start + k]).astype(np.float32))
        start += k
    # FreeSurfer stand-ins in GROUPS' order: matched VENT and MTL columns follow the segmentation's own sizes; DGM's
    # follow the shared factor plus variation of their own that the segmentation does not see
    cols = []
    dgm = {code: rng.standard_normal(n) for code in S.MATCH["DGM"]}
    lookup = {code: lab for m in S.MATCH.values() for code, lab in m.items()}
    for g, items in R.GROUPS.items():
        for kind, what in items:
            if kind == "log" and g in ("VENT", "MTL") and what in lookup:
                cols.append(np.log(own[f"count{lookup[what]}"]) + 0.02 * rng.standard_normal(n))
            elif kind == "log" and g == "DGM":
                cols.append(0.3 * shared + dgm[what])
            elif kind == "asym":
                left, right = (np.exp(cols[[w for w in flat(R.GROUPS)].index(x)]) for x in what)
                cols.append((left - right) / (left + right))
            else:
                cols.append(0.5 * shared + rng.standard_normal(n))
    z = np.column_stack(cols)
    z = (z - z.mean(0)) / z.std(0)
    acq = np.eye(4)[rng.integers(0, 4, n)]
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    np.savez(work / "inputs.npz", z=z, acq=acq)
    return work, bank, segs


def flat(groups):
    return [what for items in groups.values() for _, what in items]


def test_end_to_end(out):
    work, bank, segs = build(out)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(PATH + [os.environ.get("PYTHONPATH", "")])}
    cmd = [sys.executable, str(HERE / "score191.py"), str(out / "score.json"), "--work", str(work), "--bank", str(bank),
           "--segs", str(segs), "--jobs", "6", "--subjects-from-bank"]
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print(res.stdout[-1500:], res.stderr[-1500:])
    assert res.returncode == 0, "score191.py failed on stand-ins"
    subprocess.run([sys.executable, str(HERE / "score191.py"), "rules", str(out / "score.json"), "--summary",
                    str(out / "rules.txt")], check=True, env=env)
    rep = json.loads((out / "score.json").read_text())
    sm = rep["r191"]
    assert rep["segmentations"]["usable"] == sum(SPLITS.values()), rep["segmentations"]
    assert sm["control"], sm
    assert sm["verdicts"]["MTL"].startswith("real"), sm
    assert sm["verdicts"]["DGM"].startswith("mostly tool-specific"), sm
    assert "_S_" not in json.dumps(rep), "an ID-like string in the report"
    print("end to end: passes;", sm["groups"])


def test_verdicts():
    def rep(vent, mtl, dgm):
        rows = [{"group": "VENT", "unique_r2": vent, "whole_r2": 0.9}, {"group": "MTL", "unique_r2": mtl, "whole_r2": 0.5},
                {"group": "DGM", "unique_r2": dgm, "whole_r2": 0.7}, {"group": "ASYM", "unique_r2": 0.0, "whole_r2": 0.6}]
        return {"columns": rows}
    sm = S.summarize(rep(0.40, 0.25, 0.0999))
    assert sm["control"] and sm["verdicts"]["MTL"].startswith("real") and sm["verdicts"]["DGM"].startswith("mostly")
    sm = S.summarize(rep(0.40, 0.10, 0.2499))
    assert sm["verdicts"]["MTL"] == "partly" and sm["verdicts"]["DGM"] == "partly"
    sm = S.summarize(rep(0.2499, 0.9, 0.9))
    assert not sm["control"] and all(v.startswith("not read") for v in sm["verdicts"].values())
    print("verdicts: pass at their thresholds")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    test_verdicts()
    test_end_to_end(out)
    print("TEST SCORE191 PASSES")
