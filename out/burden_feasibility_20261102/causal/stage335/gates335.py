"""Stage 335: cuts region g01 out of the bare scans and reads the gate on the scans (rules in NOTES.md, rule 3). From the repository root:

    python causal/stage335/gates335.py FOLDER/bank_causal_nofield_fixedpos_s335b      -> gates/gates.txt, gates.json (exit 1 if it fails)
    a second argument: another folder for the two files (a test)

The gate: the same people and true values as stage 326's 40% scans, bit for bit; the region's scans equal the whole ones inside and are zero outside;
a reader trained with the labels (stage 326's size326.py) finds the spot at .60 or more in the whole scan and in g01, and the own part of every
hidden feature at .10 or less (the lower of T1 and FLAIR for the spot, the higher for the hidden ones)."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "stage326"), str(HERE)]
import build335 as B335  # noqa: E402
import mask326 as M  # noqa: E402

M.LINKED = M.M.LINKED + ["bank335.json"]
FULL, REGION, SEEN, HID = HERE.parents[1] / "bank_causal_nofield_fixedpos_s326a40", "g01", 0.60, 0.10


def label_reads(bank):
    """region -> view -> own-part R2 of every factor, by the reader trained with the labels."""
    import size326 as Z
    import torch

    Z.S2.B.CAUSAL_FACTORS = dict(Z.S2.FACTORS8)
    (y_train, names), (y_test, _) = (Z.Z.readable.own_parts(bank, split) for split in ("train", "test"))
    out = {r: {} for r in ("whole", REGION)}
    for view, key in (("T1", "t1_04"), ("FLAIR", "flair")):
        train, test = (torch.as_tensor(np.load(bank / f"{split}_{key}.npy"), device=Z.GPU).flatten(1) for split in ("train", "test"))
        for r in out:
            inside = torch.as_tensor(np.flatnonzero(Z.Z.region_mask(r).ravel()), device=Z.GPU)
            out[r][view] = [float(v) for v in Z.read(*Z.kernels(train, test, inside), y_train, y_test)[0]]
        del train, test
    return list(names), out


def main(bank, out):
    problems, meta = [], json.loads((bank / "bank335.json").read_text())
    if meta["hidden"] != B335.HIDDEN or meta["limit"] is not None:
        problems.append("another set of hidden features, or a part of the people")
    for f in [f"{s}_zc.npy" for s in ("train", "val", "test")] + ["causal_adj.npy"]:
        if not np.array_equal(np.load(bank / f), np.load(FULL / f)):
            problems.append(f"{f} is not stage 326's")
    if not M.folder(bank, REGION).exists():
        M.write(bank, [REGION])
    problems += M.check(bank, REGION)
    names, reads = label_reads(bank)
    lines = []
    for r, views in reads.items():
        spot = min(views[v][names.index("spot")] for v in views)
        hidden = {n: max(views[v][names.index(n)] for v in views) for n in B335.HIDDEN}
        lines.append(f"  a reader trained with the labels, {r}: the spot {spot:.2f} (bar {SEEN:g}), brain size {min(views[v][names.index('brain')] for v in views):.2f}; hidden: " + " ".join(f"{n} {x:.2f}" for n, x in hidden.items()))
        problems += [f"{r}: the spot reads {spot:.2f}"] * (spot < SEEN) + [f"{r}: {n} still reads {x:.2f}" for n, x in hidden.items() if x > HID]
    lines.insert(0, f"Stage 335, the gate on the scans: {'passes' if not problems else 'FAILS: ' + '; '.join(problems)}")
    out.mkdir(exist_ok=True)
    (out / "gates.json").write_text(json.dumps({"passes": not problems, "problems": problems, "names": names, "label reads": reads}, indent=1) + "\n")
    (out / "gates.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]) if sys.argv[2:] else HERE / "gates"))
