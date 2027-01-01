"""Stage 432, on made-up scans: is the logged drawing loss that against the OTHER scan, unmoved?   python target432.py ADNI RUN PLAIN_RUN PICTURE
Rebuilds network and decoder from the saved weights, sums the loss voxel by voxel, and writes one picture: what the T1 network sees (moved), its target, its drawing. Also checks that nothing is mirrored or turned."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import warm

A, run, plain, picture = map(Path, sys.argv[1:5])
x = [torch.from_numpy(np.load(A / f"bank_n4_96/val_{v}.npy").astype(np.float32)) for v in ("t1", "flair")]


def losses(folder):
    s = torch.load(folder / "model_00200.pt", map_location="cpu", weights_only=False)
    out, drawings = np.zeros((2, 2)), []
    for v, name in enumerate(("encoder.", "encoder_v1.")):
        net, dec = warm.FlatEncoder(1, 32, 512), warm.ReconDecoder(512, 32)
        net.load_state_dict({k.removeprefix(name): w for k, w in s["model"].items() if k.startswith(name)})
        dec.load_state_dict({k.removeprefix(f"{v}."): w for k, w in s["recon"]["decoders"].items() if k.startswith(f"{v}.")})
        with torch.no_grad():
            y = dec(net(x[v][:, None]).flatten(1))[:, 0]
        drawings.append(y)
        for t in (0, 1):
            w = np.where(x[t].numpy() != 0, 1.1, .1)
            out[v, t] = np.mean([(w[i] * (y[i].numpy() - x[t][i].numpy()) ** 2).sum() / w[i].sum() for i in range(len(y))])
    return out, drawings, json.loads((folder / "report.json").read_text())["history"][-1]["heldout_recon"]


a, d, logged = losses(run)
b, _, logged_plain = losses(plain)
print("drawing loss, network x target:", a.round(4).tolist(), "logged", round(logged, 5))
assert abs((a[0, 1] + a[1, 0]) / 2 - logged) < 2e-3 and abs((b[0, 0] + b[1, 1]) / 2 - logged_plain) < 2e-3
assert a[0, 1] < a[0, 0] and a[1, 0] < a[1, 1] and b[0, 0] < b[0, 1] and b[1, 1] < b[1, 0]
moved = warm.jitter(x[0][:1, None], 1.5, 3.0, np.random.default_rng(0))[0, 0]
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

f, ax = plt.subplots(1, 4, figsize=(12, 3.2))
for q, y, t in zip(ax, (moved, x[0][0], x[1][0], d[0][0]), ("the T1 network sees (moved)", "that T1 in the set", "its target: FLAIR, unmoved", "what it draws")):
    q.imshow(y[16], cmap="gray", vmin=-3, vmax=3), q.set_title(t, fontsize=9), q.axis("off")
f.savefig(picture, dpi=100)
print("PASS: the paired network draws the other scan, unmoved; the plain one its own")
