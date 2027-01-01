"""Stage 326, sizing only: what size326.py's label reader finds in all 16 fixed regions together (one ridge on the voxels of all regions; the
regions do not overlap, so their inner products add up). Labels are used: a ceiling, never a method. No code and no training run is read.

    python causal/stage326/union326.py OUT.json BANK [BANK ...]"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

import size326 as K

out, banks = Path(sys.argv[1]), [Path(b) for b in sys.argv[2:]]
regions = [r for r in K.REGIONS if r != "whole"]
masks = [np.flatnonzero(K.Z.region_mask(r).ravel()) for r in regions]
union = np.concatenate(masks)
assert len(np.unique(union)) == len(union), "the regions overlap"
report = {"voxels": int(len(union))}
for bank in banks:
    K.S2.B.CAUSAL_FACTORS = dict(K.S2.FACTORS8)
    own_train, names = K.Z.readable.own_parts(bank, "train")
    own_test, _ = K.Z.readable.own_parts(bank, "test")
    row = {}
    for view, key in (("T1", "t1_04"), ("FLAIR", "flair")):
        train, test = (torch.as_tensor(np.load(bank / f"{split}_{key}.npy"), device=K.GPU).flatten(1) for split in ("train", "test"))
        brain = (train[:300] != 0).any(0)
        row[f"{view}: brain voxels outside the regions"] = int(brain.sum()) - int(brain[torch.as_tensor(union, device=K.GPU)].sum())
        r2, _ = K.read(*K.kernels(train, test, torch.as_tensor(union, device=K.GPU)), own_train, own_test)
        row[view] = dict(zip(names, (round(float(v), 4) for v in r2)))
        del train, test
    row["lower view"] = {n: min(row["T1"][n], row["FLAIR"][n]) for n in names}
    report[bank.name] = row
    print(bank.name, len(union), "voxels in 16 regions; lower view:", " ".join(f"{n} {v:.2f}" for n, v in row["lower view"].items()),
          "|", {k: v for k, v in row.items() if "outside" in k}, flush=True)
out.write_text(json.dumps(report, indent=1) + "\n")
