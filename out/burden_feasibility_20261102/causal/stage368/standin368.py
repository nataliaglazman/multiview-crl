"""Stage 368's made-up scans (no real person): stage 330's stand-in banks, a second pair with other people as the extra bank, region
g09's cuts of the first, and the same windows stored beforehand by stage 330's test code (another way of cutting).

  S330_STANDIN=ROOT python standin368.py ROOT KEEP_OUT_ROW...       ROOT/{bank_n4_192,bank_n4_96,extra/...,keep.npy,boxes330,stored,stored_extra}"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage330")]
import standin330  # noqa: E402
import window330 as W  # noqa: E402

root, out = Path(sys.argv[1]), [int(x) for x in sys.argv[2:]]
REGION, EXTRA = "g09", 40
rng = np.random.default_rng
sys.argv = ["", str(root), "48", "34", "34"]
standin330.main()
np.random.default_rng = lambda seed=None: rng(None if seed is None else seed + 1)  # other people
sys.argv = ["", str(root / "extra"), str(EXTRA), "1", "1"]
standin330.main()
np.random.default_rng = rng
np.save(root / "keep.npy", np.setdiff1d(np.arange(EXTRA), out))
W.MAPS = {16: W.MAPS[16]}
for split in ("train", "val", "test"):
    for view in ("t1", "flair"):
        W.cut(root / "boxes330", root / "bank_n4_192", split, view)
import test_window330 as T  # noqa: E402

T.W.MAPS = W.MAPS
for bank, to, splits in ((root / "bank_n4_192", "stored", ("train", "val", "test")), (root / "extra/bank_n4_192", "stored_extra", ("train",))):
    (root / to).mkdir()
    for split in splits:
        np.save(root / to / f"{split}_ids.npy", np.load(bank / f"{split}_ids.npy", allow_pickle=True))
        for view in ("t1", "flair"):
            scans = np.load(bank / f"{split}_{view}.npy", mmap_mode="r")
            np.save(root / to / f"{split}_{view}.npy", np.stack([T.another_way("F16", REGION, s) for s in scans]).astype(np.float16))
print("STANDIN 368 made")
