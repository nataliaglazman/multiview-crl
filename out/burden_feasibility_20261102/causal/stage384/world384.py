"""Stage 384's rehearsal of the GPU job: everything export384.py reads, made from stage 330's made-up scans (standin330.py) and networks with random weights. No real person.
   python world384.py ADNI NETS252 """
import json
import sys
from pathlib import Path

import export384 as X
import nets252 as N
import numpy as np
import one367
import score190 as S90
import score212 as SC2
import score252 as Z
import torch
import window330 as W

A, NETS = Path(sys.argv[1]), sys.argv[2]
GRID = {"input_grid": {"shape": [181, 217, 181], "affine": [[1.0, 0, 0, -90], [0, 1.0, 0, -126], [0, 0, 1.0, -72], [0, 0, 0, 1.0]]}}
for b, block, res in (("bank_n4_192", 1, 192), ("bank_n4_96", 2, 96)):
    (A / b / "bank_meta.json").write_text(json.dumps({**GRID, "block": block, "res": res}))
ids = {s: np.load(A / f"bank_n4_192/{s}_ids.npy", allow_pickle=True).astype(str) for s in X.SPLITS}
cuts = A / "stage330/boxes"
W.MAPS = {16: W.MAPS[16]}
if not cuts.exists():
    for s in X.SPLITS:
        for v in X.VIEWS:
            W.cut(cuts, A / "bank_n4_192", s, v)
for d in ("stage330/curves", "stage330/joined", "stage330/exports", "stage352/curves", "stage352/joined", "stage256"):
    (A / d).mkdir(parents=True, exist_ok=True)
sizes = np.cumsum([len(ids[s]) for s in X.SPLITS])[:-1]


def code(nets, region):
    _, mask = W.region_mask(16, region)
    sides = mask[W.box_of(mask)].shape
    place = tuple(slice((96 - n) // 2, (96 - n) // 2 + n) for n in sides)
    out = []
    for net, v in zip(nets, X.VIEWS):
        x = np.concatenate([np.load(W.cut_file(cuts, 16, region, s, v)) for s in X.SPLITS]).astype(np.float32)
        z = np.zeros((len(x), 1, 96, 96, 96), np.float32)
        z[(slice(None), 0, *place)] = x
        with torch.no_grad():
            out.append(torch.cat([net(torch.from_numpy(z[i : i + 7]).cuda()) for i in range(0, len(z), 7)]).cpu().numpy())
    return np.stack(out)


def save(path, x):
    np.savez(path, **{f"code_{s}": p for s, p in zip(X.SPLITS, np.split(x, sizes, axis=1))}, **{f"ids_{s}": ids[s] for s in X.SPLITS}, meta="{}")


for run, (kind, seed) in X.RUNS.items():
    codes = []
    for i, r in enumerate(X.REGIONS):
        torch.manual_seed(seed if kind is None else 1000 * seed + i + 500 * (kind == "aerecon"))
        nets = [one367.network(), one367.network()]
        step = 2000 * (1 + i % 10)
        if kind is None:
            nets[1].load_state_dict(nets[0].state_dict())
        else:
            folder = A / "runs" / X.RUN.format(r=r, k=kind, s=seed)
            folder.mkdir(parents=True, exist_ok=True)
            state = {f"{p}{k}": v.clone() for p, n in zip(("encoder.net.", "encoder_v1.net."), nets) for k, v in n.state_dict().items()}
            torch.save({"model": state, "step": step}, folder / f"model_{step:05d}.pt")
            curve = {"stop": step} if kind == "aeenc" else {"partner": step}
            (A / ("stage330/curves/F16_" if kind == "aeenc" else "stage352/curves/").__add__(f"{r}_s{seed}.json")).write_text(json.dumps(curve))
        codes.append(code([n.cuda().eval() for n in nets], r))
        if kind is None:
            save(A / "stage330/exports" / f"{X.RUN.format(r=r, k='aeenc', s=seed)}_step00000.npz", codes[-1])
    if kind:
        save(A / ("stage330/joined/F16_s" if kind == "aeenc" else "stage352/joined/Ap_s").__add__(f"{seed}.npz"), np.concatenate(codes, axis=2))
    print("made", run, flush=True)

# stage 256's saved features, by its own function
import score256 as S6

parcels = np.load(A / "stage212/parcels212.npz")
labels, domain = parcels["GEO256"], parcels["domain"].astype(bool)
win = Z.Window(labels, domain, S90.grid_offsets(A / "bank_n4_192", A / "bank_n4_96"), 192, N.STEP, N.SIDES)
boxes = len(SC2.parcel_names("GEO256", labels))
f, ok = S6.averaged(NETS, A / "bank_n4_192", win, boxes, "cuda")
f = np.stack([np.concatenate([f[v][s] for s in X.SPLITS]) for v in X.VIEWS]).transpose(0, 2, 1, 3)
np.savez(A / "stage256/simclr_box_features.npz", features=f.astype(np.float16), ids=np.concatenate([ids[s] for s in X.SPLITS]))
print("WORLD MADE", f.shape, ok, flush=True)
