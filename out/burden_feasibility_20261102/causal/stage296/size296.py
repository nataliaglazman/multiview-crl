"""Stage 296, sizing only (before the rules): how much of the spot's own part does each parcel's scan show?

Stage 279's supervised reader (readable.py: ridge on raw voxels, 2,000 training subjects, strength by 5-fold
cross-validation there, R2 on the 1,000 test subjects), restricted to the voxels of one of stage 151's geometric
parcels or of a union of them. Labels are used, so this is a ceiling for what a region's scan holds, never a method.
No code and no training run is read.

    python size296.py BANK OUT.json REGION [REGION ...]      REGION: g09, g02, g09+g02, whole
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage283"), str(HERE.parent / "stage279")]
import readable  # noqa: E402  (stage 279)
import spot as S  # noqa: E402  (stage 283)

PARCELS = HERE.parent / "stage151" / "parcels.npz"


def region_mask(name):
    labels = np.load(PARCELS)["geometric"]
    if name == "whole":
        return np.ones(labels.shape, dtype=bool)
    return np.isin(labels, [int(part[1:]) for part in name.split("+")])


def kernels(root, key, mask):
    """readable.kernels on the region's voxels only (the training mean scan removed)."""
    box = [slice(int(i.min()), int(i.max()) + 1) for i in np.nonzero(mask)]
    inside = mask[tuple(box)].ravel()
    blocks = []
    for split in ("train", "test"):
        scans = np.load(f"{root}/{split}_{key}.npy", mmap_mode="r")
        blocks.append(np.asarray(scans[(slice(None), *box)], dtype=np.float64).reshape(len(scans), -1)[:, inside])
    mean = blocks[0].mean(0)
    train, test = blocks[0] - mean, blocks[1] - mean
    return train @ train.T, test @ train.T


def main():
    bank, out, regions = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    from threadpoolctl import threadpool_limits

    S.B.CAUSAL_FACTORS = dict(S.FACTORS8)  # as readable283.py: the spot among the own parts
    own_train, names = readable.own_parts(bank, "train")
    own_test, _ = readable.own_parts(bank, "test")
    report = {"bank": str(bank), "names": names, "regions": {}}
    with threadpool_limits(4):
        for region in regions:
            mask = region_mask(region)
            cell = {"voxels": int(mask.sum())}
            for view, key in (("T1", "t1_04"), ("FLAIR", "flair")):
                both = readable.kernels(bank, key) if region == "whole" else kernels(bank, key, mask)
                r2, _ = readable.read(*both, own_train, own_test)
                cell[view] = [float(v) for v in r2]
            cell["lower_view"] = [min(a, b) for a, b in zip(cell["T1"], cell["FLAIR"])]
            report["regions"][region] = cell
            print(f"{region:8s} {cell['voxels']:6d} voxels  lower view: "
                  + " ".join(f"{n} {v:+.2f}" for n, v in zip(names, cell["lower_view"])), flush=True)
    out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
