"""Stage 418, attempt 26: the drawn style of the 1,000 new simulated people of stage 302's bank (not saved with it): each scan's three made-up contrast factors, drawn again by the bank's own code.
   python style26.py OUT.npz        checks that the same people come out (their saved factors) and that the styles are theirs (the scans come out as saved)"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(D), str(D.parents[1])]
BANK, WORKERS = D / "bank_causal_nofield_fixedpos_s302a", 3


def some(rows):
    import torch
    import bank as B

    torch.set_num_threads(1)
    warnings.simplefilter("ignore")
    args = B.run_args(.4, causal=True)
    made = []
    for split, n in (("train", 2000), ("test", 1000)):
        ds = B.T.make_dataset(args, split, n)
        ds._inner.scm = B.causal_scm(args.seed)
        B.set_field(ds._inner.renderer, "off"), B.set_position(ds._inner.renderer, "fixed")
        ds[0]
        made.append(ds)
    made[1]._fixed_mean, made[1]._fixed_scale = made[0]._fixed_mean, made[0]._fixed_scale
    out = []
    for i in rows:
        item = made[1][int(i)]
        z = item["gt_latents"]
        x = [item["image"][v][0].numpy().astype(np.float16) for v in range(2)]
        saved = [np.load(BANK / f"test_{k}.npy", mmap_mode="r")[i] for k in ("t1_04", "flair")]
        spot = [int((np.abs(a.astype(float) - b) > 1e-3).sum()) for a, b in zip(x, saved)]   # the spot was drawn in afterwards: only its voxels differ
        out.append((i, np.stack([np.asarray(z["z_style_v1"], float), np.asarray(z["z_style_v2"], float)]), np.asarray(z["z_content"], float)[:9], spot))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(WORKERS) as pool:
        got = sorted(sum(pool.map(some, np.array_split(np.arange(1000), WORKERS * 4)), []), key=lambda r: r[0])
    style, zc, spot = (np.stack([r[k] for r in got]) for k in (1, 2, 3))
    saved = np.load(BANK / "test_zc.npy")
    gap = np.abs(zc - saved).max(0)
    print("largest gap of the saved factors, by column", gap.round(6).tolist(), "; voxels that differ, largest", spot.max(0).tolist(), "; styles", style.shape, "spread", style.std(0).round(3).tolist())
    if not (np.sort(gap)[:8] < 1e-5).all() or spot.max() > 400:
        sys.exit("A CHECK FAILS: other people, or other scans")
    np.savez(sys.argv[1], style=style)
    print("STYLES DONE")
