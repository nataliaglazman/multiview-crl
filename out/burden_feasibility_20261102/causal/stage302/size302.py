"""Stage 302's gate S (rules in causal/stage302/NOTES.md): do the scans show the spot's own part inside the region?

Stage 296's supervised reader (size296.py: stage 279's ridge on raw voxels, 2,000 training subjects, strength by
5-fold cross-validation there, R2 on the 1,000 test subjects), restricted to the cube, to the small crop, or on the
whole scan. Labels are used, so this is a ceiling for what a region's scan holds, never a method. No code and no
training run is read. Beside the eight own parts it reads the spot's value (0.6 * brain + 0.8 * own part), described.

    python size302.py BANK OUT.json [REGION ...]      REGION: cube (default), crop, whole
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage296")]
import spot302 as S2  # noqa: E402
import size296 as Z  # noqa: E402  (stage 296: kernels on a mask; stage 279's readable)

MASKS = {"cube": S2.CUBE, "crop": S2.CROP}


def main():
    bank, out, regions = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or ["cube"]
    from threadpoolctl import threadpool_limits

    S2.B.CAUSAL_FACTORS = dict(S2.FACTORS8)  # the spot among the own parts; its own part is column 3's noise
    own_train, names = Z.readable.own_parts(bank, "train")
    own_test, _ = Z.readable.own_parts(bank, "test")
    values = [S2.value(np.load(bank / f"{split}_zc.npy")) for split in ("train", "test")]
    j = names.index("spot")
    for own, split in ((own_train, "train"), (own_test, "test")):
        zc = np.load(bank / f"{split}_zc.npy").astype(np.float64)
        if abs(np.corrcoef(own[:, j], zc[:, S2.DIM])[0, 1]) < 0.999999:
            raise SystemExit("the spot's own part is not latent column 3")
    y_train, y_test = np.c_[own_train, values[0]], np.c_[own_test, values[1]]
    report = {"bank": str(bank), "names": names, "extra": ["spot value"], "regions": {}}
    with threadpool_limits(4):
        for region in regions:
            mask = None if region == "whole" else S2.box_mask(MASKS[region])
            cell = {"voxels": int(64**3 if mask is None else mask.sum())}
            for view, key in (("T1", "t1_04"), ("FLAIR", "flair")):
                both = Z.readable.kernels(bank, key) if mask is None else Z.kernels(bank, key, mask)
                r2, _ = Z.readable.read(*both, y_train, y_test)
                cell[view] = [float(v) for v in r2[: len(names)]]
                cell[view + "_value"] = float(r2[len(names)])
            cell["lower_view"] = [min(a, b) for a, b in zip(cell["T1"], cell["FLAIR"])]
            cell["value_lower_view"] = min(cell["T1_value"], cell["FLAIR_value"])
            report["regions"][region] = cell
            print(f"{region:6s} {cell['voxels']:6d} voxels  lower view: "
                  + " ".join(f"{n} {v:+.2f}" for n, v in zip(names, cell["lower_view"]))
                  + f" | spot value {cell['value_lower_view']:+.2f}", flush=True)
    out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
