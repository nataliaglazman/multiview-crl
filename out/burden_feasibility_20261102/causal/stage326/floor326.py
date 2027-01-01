"""Stage 326, before the rules: what do UNTRAINED networks read of the lost features? (no training; GPU)

E's network at its own start (bundle277.load_start's construction: the seed's two-channel draw with the residual channel
cut), on the 1,000 test subjects' scans: one 8-unit network per fixed region (the scan zero outside the region, as a masked
bank gives it) and whole-brain networks of 10, 11 and 128 units. The codes are read with read326.read (one kernel per
block). A joined code of 16 regions has 128 units, and 128 random projections of a feature that is everywhere can read it
without any training, so a bar for a trained regional code has to be set against this.

    python floor326.py codes OUT.npz BANK [SEED ...]        writes every untrained code
    python floor326.py read OUT.npz TEXT
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]


def make(out, bank, seeds):
    import torch

    sys.path.insert(0, str(HERE.parent / "stage302"))
    import spot302 as S2

    sys.path.insert(0, str(HERE.parent / "stage267"))
    import warm

    if not warm.__file__.endswith("/stage267/warm.py"):
        raise SystemExit(f"warm is {warm.__file__}")
    S2.B.CAUSAL_FACTORS = {k: v for k, v in S2.FACTORS8.items() if v != "spot" or "_s302" in Path(bank).name}
    import causal_bundle

    labels = np.load(HERE.parent / "stage151" / "parcels.npz")["geometric"]
    test = warm.Bank(bank, "test", "t1_04", 1000, False)
    test.t1, test.flair = np.array(test.t1), np.array(test.flair)
    device = warm.pick_device()
    batches = {a: test.images(np.arange(a, min(a + 32, len(test))), device) for a in range(0, len(test), 32)}

    class Held:
        """The test scans, already on the GPU in warm.features' own batches of 32."""

        __len__ = lambda self: len(test)
        images = lambda self, indices, device: batches[int(indices[0])]

    codes = {}
    for seed in seeds:
        jobs = [(f"g{k:02d}", 8, torch.as_tensor(labels == k, device=device).float()) for k in range(16)]
        jobs += [("w10", 10, None), ("w11", 11, None), ("w128", 128, None)]
        for name, units, mask in jobs:
            torch.manual_seed(seed)
            model = warm.T.build_encoder(warm.run_args())
            pool = warm.ae_arm(model, seed, 2, test.t1.shape[-1], units)
            warm.cut_residual_channel(model)
            move = None if mask is None else (lambda x, m=mask: x * m)
            got = warm.features(model.to(device).eval(), Held(), device, pool=pool.to(device).eval(), move=move)["code"]
            codes[f"{name}_s{seed}"] = np.stack(got).astype(np.float32)
    columns = list(S2.B.CAUSAL_FACTORS)
    own = causal_bundle.own_noise(np.asarray(test.zc, dtype=np.float64), str(bank), columns)
    np.savez_compressed(out, own=own, names=json.dumps(list(S2.B.CAUSAL_FACTORS.values())), **codes)
    print(out, len(codes), "codes")


def score(path, text):
    sys.path.insert(0, str(HERE))
    import read326 as R

    with np.load(path) as f:
        names, own = json.loads(str(f["names"])), f["own"].astype(np.float64)
        codes = {k: f[k].astype(np.float64) for k in f.files if k not in ("names", "own")}
    seeds = sorted({int(k.rsplit("_s", 1)[1]) for k in codes})
    regions = [f"g{k:02d}" for k in range(16)]
    sets = {"16 regions joined (128 units)": regions, "whole brain, 10 units": ["w10"], "whole brain, 11 units": ["w11"]}
    if "spot" in names:
        sets["g01 and g09 joined (16 units)"] = ["g01", "g09"]
    rows = []
    for label, blocks in sets.items():
        for s in seeds:
            for v in (0, 1):
                parts = [codes[f"{b}_s{s}"][v] for b in blocks]
                rows.append((label, s, v, R.read_gpu(np.hstack(parts), own, [p.shape[1] for p in parts]).tolist()))
    lines = [f"untrained networks, {Path(path).name}, seeds {seeds}: own-part R2, lower view, median over seeds (each seed's sulcal)"]
    for label in sets:
        low = np.array([np.min([r for l, s, _, r in rows if l == label and s == seed], axis=0) for seed in seeds])
        lines.append(f"  {label:32s} " + " ".join(f"{n} {v:+.2f}" for n, v in zip(names, np.median(low, 0)))
                     + "  (" + " ".join(f"{v:.2f}" for v in low[:, names.index('sulcal')]) + ")")
    Path(text).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "codes":
        make(sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4:]] or [6, 7, 8])
    else:
        score(sys.argv[2], sys.argv[3])
