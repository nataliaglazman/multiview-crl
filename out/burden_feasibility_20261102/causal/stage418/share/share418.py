"""Described only, asked for by the coordinator (relay 06:22 GMT, 29 Dec): of L2's 256 local-detail numbers on ADNI, how much of the variance between single moved scans is between people under the training's moves (1.5 voxels, 3 degrees)?
No label. 1,121 training people, 4 moves each, a random stream of its own; the formula of attempt 26's build26b.py (between people, corrected for what the moves leave in a mean of 4, over the variance of single moved scans)."""
import sys, time
import numpy as np, torch
import fly418, warm

file, bank, MOVES, start = sys.argv[1], sys.argv[2], 4, time.time()
torch.set_num_threads(16)
with np.load(file) as d:
    flies = [fly418.Fly({k[:-2]: d[k] for k in d.files if k.endswith(f"_{v}")}) for v in range(2)]
for v, view in enumerate(("t1", "flair")):
    x = np.asarray(np.load(f"{bank}/train_{view}.npy", mmap_mode="r"), np.float32)
    n = len(x)
    still = np.concatenate([flies[v](torch.from_numpy(x[i:i + 16])[:, None]).numpy() for i in range(0, 160, 16)]).astype(float)
    z = np.zeros((n, MOVES, len(flies[v].mean)))
    for m in range(MOVES):
        rng = np.random.default_rng([2627, v, m])
        for i in range(0, n, 16):
            z[i:i + 16, m] = flies[v](warm.jitter(torch.from_numpy(x[i:i + 16])[:, None], 1.5, 3.0, rng)).numpy()
        print(f"{time.time() - start:.0f} s {view} move {m}", flush=True)
    within = z.var(1, ddof=1).mean(0)
    share = (z.mean(1).var(0, ddof=1) - within / MOVES) / z.reshape(-1, z.shape[2]).var(0)
    print(f"{view}: {n} people, {z.shape[2]} numbers; share of variance between people: median {np.median(share):.3f}, lowest {share.min():.3f}, highest {share.max():.3f}, quarter {np.percentile(share, 25):.3f} to {np.percentile(share, 75):.3f}; "
          f"below .5: {(share < .5).sum()}; loudest ten {np.median(share[:10]):.3f}; mean square moved {(z**2).mean():.3f}, unmoved (first 160) {(still**2).mean():.3f}", flush=True)
print("SHARE DONE", flush=True)
