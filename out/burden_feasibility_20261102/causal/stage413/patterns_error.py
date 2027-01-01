"""Described, no rule: the autoencoder's own error measure (warm.recon_loss) for 512 and 128 straight-line patterns of the training people, without a network, on people outside training."""
import sys
from pathlib import Path
import numpy as np
S = Path(__file__).resolve().parent; D = S.parents[1]
sys.path[:0] = [str(S.parent / f"stage{k}") for k in (398, 302)]
import quiet398 as Q
for bank in ("_quiet398", ""):
    for v in ("t1_04", "flair"):
        with np.load(Q.STORE / f"fit_{v}.npz") as f:
            at, p = f["at"], f["patterns"][:512].astype(np.float64)
        root = D / f"bank_causal_nofield_fixedpos_s302a{bank}"
        tr = np.load(root / f"train_{v}.npy", mmap_mode="r"); mean = np.zeros(len(at))
        for i in range(0, 2000, 200): mean += tr[i:i + 200].reshape(-1, 64**3)[:, at].astype(np.float64).sum(0) / 2000
        x = np.load(root / f"val_{v}.npy")[:400].reshape(400, -1).astype(np.float64)
        w, y = (x != 0) + .1, x[:, at] - mean
        said = []
        for k in (512, 128):
            z = np.zeros_like(x); z[:, at] = mean + (y @ p[:k].T) @ p[:k]
            said.append(f"{k}: {(((z - x)**2 * w).sum(1) / w.sum(1)).mean():.5f}")
        print("turned up" if bank else "as drawn", v, " ".join(said), "gram", np.abs(p[:20] @ p[:20].T - np.eye(20)).max().round(6), flush=True)
