"""Stage 342, a look after its result: cuts what depth342.py needs out of stage 326's made-up scans (bank_causal_nofield_fixedpos_s326a40). Reads only.

    python extract342.py OUT_FOLDER        -> OUT_FOLDER/test.npz, OUT_FOLDER/train.npz (about 200 MB; run it in causal/stage342 on the lab PC)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import leftover342 as L  # noqa: E402
import numpy as np  # noqa: E402

L.torch.set_num_threads(1)
L.S2.B.CAUSAL_FACTORS = dict(L.S2.FACTORS8)
masks = {r: L.Z.region_mask(r).reshape(64, 64, 64) for r in ("g01", "g09")}
for split, front in (("test", ""), ("train", "train_")):
    out = {}
    if split == "test":
        out["y"], names = L.Z.readable.own_parts(L.BANK, "test")
        out["y_train"], _ = L.Z.readable.own_parts(L.BANK, "train")
        out["names"] = np.array(names)
        for r, m in masks.items():
            out[f"block_{r}"] = m.astype(np.float32).reshape(16, 4, 16, 4, 16, 4).mean((1, 3, 5)).ravel()
    for _, key in L.VIEWS:
        a, keep, blocks = np.load(L.BANK / f"{split}_{key}.npy", mmap_mode="r"), {r: [] for r in masks}, []
        for i in range(0, len(a), 50):
            x = np.asarray(a[i:i + 50]).reshape(-1, 64, 64, 64)
            for r, m in masks.items():
                keep[r].append(x[:, m])
            blocks.append(x.astype(np.float32).reshape(len(x), 16, 4, 16, 4, 16, 4).mean((2, 4, 6)).reshape(len(x), -1).astype(np.float16))
        out[f"{front}blocks_{key}"] = np.concatenate(blocks)
        for r in masks:
            out[f"{front}{r}_{key}"] = np.concatenate(keep[r])
    np.savez(Path(sys.argv[1]) / f"{split}.npz", **out)
