"""Stage 394, look after the result: how much of the spot do the 11 and the 77 patterns leave, how strong is it beside the rest, and would any 77 patterns do? (seed 6; as spot_left394.py)"""
import numpy as np
import build394 as B
import spot302 as S2
cube, norm = S2.box_mask(S2.CUBE).ravel(), lambda x: float(np.sqrt((x**2).sum()))
c, rng = np.load(B.STORE / "bank_a6/code_train.npy"), np.random.default_rng(0)
for v, view in enumerate(B.VIEWS):
    at = np.load(B.STORE / f"bank_a6/fit_{view}.npz")["at"]
    x, y = B.flat("train", view, at), B.flat("test", view, at)
    d = y - np.load(B.D / f"bank_causal_nofield_fixedpos/test_{view}.npy", mmap_mode="r").reshape(1000, -1)[:, at]
    x, y, d, inside = x - x.mean(0), y - y.mean(0), d - d.mean(0), cube[at]
    z = (c[v] - c[v].mean(0)) / c[v].std(0)
    i, j = np.triu_indices(11)
    both = np.hstack([z, z[:, i] * z[:, j]])
    fake = np.hstack([z, both[rng.permutation(len(z)), 11:]])
    for name, k in (("straight, 11", z), ("squares and products, 77", both), ("the same, squares of other people", fake)):
        k = k - k.mean(0)
        s = k.T @ k / len(k)
        q = np.linalg.qr(np.linalg.solve(s + 1e-3 * np.trace(s) / len(s) * np.eye(len(s)), k.T @ x / len(k)).T)[0].T
        a, b = y - (y @ q.T) @ q, d - (d @ q.T) @ q
        print(f"{view} {name}: left of what differs between test people {(a**2).sum() / (y**2).sum():.3f}; of the spot {norm(b) / norm(d):.3f}; the spot beside the rest of its cube {norm(b[:, inside]) / norm((a - b)[:, inside]):.3f} (scans {norm(d[:, inside]) / norm((y - d)[:, inside]):.3f})", flush=True)
