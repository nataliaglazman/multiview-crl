"""Rule 19's first check: after 300 steps, whose scan does each code draw?  And what 128 plain patterns of one scan say about the other scan (straight line, ridge, training people).   py26.sh check34o.py RUN STEP|plain"""
import sys
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[2]
BANK, VIEWS = D / "bank_causal_nofield_fixedpos_s302a_quiet398", ("t1_04", "flair")


def error(z, x):
    w = (x != 0) + .1
    return float((((z - x) ** 2 * w).sum(1) / w.sum(1)).mean())


def drawn(run, step):
    import torch
    import warm

    s = torch.load(Path(run) / f"model_{int(step):05d}.pt", map_location="cpu")
    x = [np.load(BANK / f"val_{v}.npy")[:200].astype(np.float32) for v in VIEWS]
    units = s["pool"][next(k for k in s["pool"] if k.endswith("weight"))].shape if False else 128
    out = np.zeros((2, 2))
    for v, p in enumerate(("encoder.", "encoder_v1.")):
        net, dec = warm.FlatEncoder(1, 64, units), warm.ReconDecoder(units, 64)
        net.load_state_dict({k.removeprefix(p): w for k, w in s["model"].items() if k.startswith(p)})
        dec.load_state_dict({k.removeprefix(f"{v}."): w for k, w in s["recon"]["decoders"].items() if k.startswith(f"{v}.")})
        with torch.no_grad():
            y = np.concatenate([dec.eval()(net.eval()(torch.from_numpy(x[v][i:i + 50])[:, None]).flatten(1))[:, 0].numpy() for i in range(0, 200, 50)])
        for t in range(2):
            out[v, t] = error(y.reshape(200, -1), x[t].reshape(200, -1))
    print("error of the drawing: T1's code against T1 %.4f, against FLAIR %.4f; FLAIR's code against FLAIR %.4f, against T1 %.4f" % (out[0, 0], out[0, 1], out[1, 1], out[1, 0]))
    print("PASS: each code draws the other scan" if out[0, 1] < out[0, 0] / 1.5 and out[1, 0] < out[1, 1] / 1.5 else "FAIL")


def plain():
    sys.path[:0] = [str(S.parents[1] / f"stage{k}") for k in (398, 302)]
    import quiet398 as Q

    got, both = {}, []
    for v in VIEWS:
        with np.load(Q.STORE / f"fit_{v}.npz") as f:
            at, p = f["at"], f["patterns"][:512].astype(np.float64)
        parts = []
        for split, n in (("train", 2000), ("val", 400)):
            m = np.load(BANK / f"{split}_{v}.npy", mmap_mode="r")
            parts.append(np.concatenate([np.asarray(m[i:i + 200], np.float32).reshape(-1, 64**3) for i in range(0, n, 200)]))
        got[v] = at, p, *parts
    for a, b in ((0, 1), (1, 0)):
        at, p, tr, new = got[VIEWS[a]]
        y, z = got[VIEWS[b]][2:]
        for k in (128, 512):
            q, mean, my = p[:k], tr[:, at].mean(0, dtype=np.float64), y.mean(0, dtype=np.float64).astype(np.float32)
            s, t = ((x[:, at] - mean) @ q.T for x in (tr, new))
            u, sv, vt = np.linalg.svd(s, full_matrices=False)
            u = u.astype(np.float32); uy, best = u.T @ (y - my), None
            for lam in sv[0] ** 2 * np.logspace(-8, 0, 17):   # one penalty for all voxels, by leaving out one training person
                h = (sv**2 / (sv**2 + lam)).astype(np.float32)
                left = (y - my - (u * h) @ uy) / (1 - 1 / len(y) - (u**2) @ h)[:, None]
                e = float((left**2).mean())
                if best is None or e < best[0]:
                    best = e, lam
            guess = my + ((t @ vt.T) * (sv / (sv**2 + best[1]))) @ uy
            e = error(guess, z)
            both.append((k, e))
            print(f"{k} patterns of {VIEWS[a]} say about {VIEWS[b]} by a straight line: error {e:.4f} (mean scan alone {error(np.broadcast_to(my, z.shape), z):.4f}), penalty {best[1] / sv[0]**2:.0e}", flush=True)
    for k in (128, 512):
        print(f"{k} patterns, mean of the two directions: {np.mean([e for q, e in both if q == k]):.5f}")
    print("PLAIN DONE")


if __name__ == "__main__":
    plain() if sys.argv[1] == "plain" else drawn(*sys.argv[1:])
