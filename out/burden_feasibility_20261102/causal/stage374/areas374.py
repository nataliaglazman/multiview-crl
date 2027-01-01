"""Where each factor is drawn, from the true factors of the 2,000 training people (no code), and whether a loss can be seen at all in the test people.
python areas374.py BANK OUT.npz"""
import sys
from pathlib import Path
import numpy as np
import patch374 as P
from fast374 import read


def near(cells, side=16):
    """Those cubes and every cube touching one (corners too), as a mask over the whole grid."""
    g = np.zeros((side + 2,) * 3, bool); g[tuple(np.array(np.unravel_index(cells, (side,) * 3)) + 1)] = True
    out = np.zeros_like(g)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                out |= np.roll(g, (a, b, c), (0, 1, 2))
    return out[1:-1, 1:-1, 1:-1].ravel()


def own_share(z, y):
    """(all factors' R2, what each adds to the others), per cube."""
    one = np.ones((1, len(z))); f = lambda c: P.scores(y, read(c, y.reshape(len(y), -1)).reshape(y.shape), one)[0]
    whole = f(z); return whole, np.array([whole - f(np.delete(z, i, 1)) for i in range(z.shape[1])])


def main(bank, out):
    import json
    bank = Path(bank); rec = {}
    names = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
    import bank as B
    zc = {s: np.load(bank / f"{s}_zc.npy").astype(np.float64) for s in ("train", "test")}; cols = list(B.CAUSAL_FACTORS)
    if (bank / "bank283.json").exists():
        r = json.loads((bank / "bank283.json").read_text()); cols, names = cols[:3] + [r["spot"]["latent_column"]] + cols[3:], r["factors"]
    print("columns", cols, names)
    for v in ("t1_04", "flair"):
        tr = np.load(bank / f"train_{v}.npy", mmap_mode="r"); kept = P.brain(tr); fit = P.patterns(tr, kept)
        for s in ("train", "test"):
            x = tr if s == "train" else np.load(bank / f"test_{v}.npy", mmap_mode="r")
            whole, own = own_share(zc[s][:, cols], P.summarise(x, kept, fit).astype(np.float64)); rec[f"{v}_{s}_whole"], rec[f"{v}_{s}_own"] = whole, own
        rec[f"{v}_kept"] = kept
        for i, n in enumerate(names):
            o = rec[f"{v}_train_own"][i]; a = kept[o >= 0.25 * o.max()]; m = near(a)[kept]
            print(f"{v:6s} {n:10s} best cube {o.max():.3f} (test people {rec[f'{v}_test_own'][i].max():.3f}); area {len(a)} cubes, with neighbours {m.sum()} of {len(kept)} = {m.mean():.2f}", flush=True)
    np.savez(out, names=names, **rec)


if __name__ == "__main__":
    main(*sys.argv[1:])
