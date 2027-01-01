"""Do the repaired reader's cuts touch any contrastive or untrained network? Prints per layer the smallest spread and the largest distance over the 6,000 scenes."""
import numpy as np, torch, inside387 as I
torch.set_num_threads(2)
for f in I.S.FAINT:
    x, _ = I.pictures(f"{f}05")
    for g in ("ALL-11", "untrained", "FOUR-11", "FOUR-7"):
        w, _, _ = I.nets(g, f); low, far = [9.] * 3, [0.] * 3
        for q in range(20):
            for k, z in enumerate(I.layers([v[q] for v in w], x[:, q % 2])):
                sd = z[:3000].std(0, dtype=np.float64); low[k] = min(low[k], sd.min()); far[k] = max(far[k], (np.abs(z - z[:3000].mean(0, dtype=np.float64)) / np.maximum(sd, 1e-12)).max())
        print(f, g, "smallest spread", ["%.1e" % v for v in low], "furthest", ["%.1f" % v for v in far], "(conv before, last conv, code)", flush=True)
