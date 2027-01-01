"""Stage 439: why does the second program give a smaller F after one direction? The second program's code on the first one's own splits, tuned autoencoder (353) and contrastive (333), seed 42."""
import numpy as np
import torch

import recount439 as C

torch.set_num_threads(4)
for kind in ("tuned", "contrastive"):
    state = torch.load(C.R / f"nets/{kind}_42.pt", map_location="cpu")["model"]
    p = np.load(C.R / "local/people.npz")
    y, held = p["y"].astype(float), p["held"]
    a, at = C.adni("t1")
    x, names = C.code(state, "t1", (a[i] for i in at)), [n for n in C.volumes("t1") if n[0] == "B"]
    pub = dict(zip([n[1:3] for n in names], C.code(state, "t1", (np.load(n[3])["x"] for n in names))))
    who = [s for s in sorted({k[0] for k in pub}) if (s, "headmotion2") in pub]
    sd = x[~held].std(0) + 1e-9
    x, still, moved = x / sd, np.array([pub[s, "standard"] for s in who]) / sd, np.array([pub[s, "headmotion2"] for s in who]) / sd
    for seed, n in ((439, 5), (4392, 3)):
        got = []
        for m in range(n):
            o = np.random.default_rng([seed, m]).permutation(len(who))
            for find, use in ((o[::2], o[1::2]), (o[1::2], o[::2])):
                d = moved[find] - still[find]
                u = np.linalg.eigh(d.T @ d)[1][:, -1:]
                off = lambda z: z - (z @ u) @ u.T
                q, _ = C.readings(off(x), y, held, off(np.vstack([still[use], moved[use]])))
                got.append(np.sqrt(max(C.square(q[len(use):] - q[: len(use)]), 0)))
        print(kind, "second program, splits of seed", seed, np.round(got, 4).tolist(), "mean", round(float(np.mean(got)), 4), flush=True)
    print(kind, "first program", np.round(np.load(C.R / f"clean/{kind}_42.npz")["B_F"][:, :, 1], 4).ravel().tolist())
