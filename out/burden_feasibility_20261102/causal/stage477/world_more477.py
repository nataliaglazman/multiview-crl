"""Stage 477: what more477.py needs in the trial's folder of trained made-up networks (trial477.sh): a network of stage 418 without spots, its saved codes, its cleaned codes made with another solver, made-up measures, and the main reading's parts.   python world_more477.py ADNI"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import warm
from scipy.linalg import eigh

import more477 as M
import read477 as R
import style420 as S

A = Path(sys.argv[1])
O, step = A / "stage477", R.LAST
ids = {s: np.load(A / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in R.SPLITS}
n, everyone = len(ids["train"]), sum(map(len, ids.values()))
edge = np.load(A / "bank_n4_96/train_t1.npy", mmap_mode="r").shape[-1]
torch.manual_seed(5)
one = lambda net, x: np.concatenate([net(torch.from_numpy(np.asarray(y, np.float32))[None, None]).flatten(1).detach().numpy() for y in x])
nets = [warm.FlatEncoder(1, edge, 512).eval() for _ in range(2)]
run = A / "runs" / M.run_of("NA42")
run.mkdir(parents=True, exist_ok=True)
torch.save({"step": 20000, "model": {f"{p}{k}": x for p, net in zip(("encoder.", "encoder_v1."), nets) for k, x in net.state_dict().items()}}, run / "model_20000.pt")
code = {s: np.stack([one(net, np.load(A / f"bank_n4_96/{s}_{v}.npy")) for net, v in zip(nets, R.VIEWS)]) for s in R.SPLITS}
file = R.files_of(A, "NA42")[20000]
file.parent.mkdir(parents=True, exist_ok=True)
np.savez(file, meta=json.dumps({"step": 20000}), **{f"code_{s}": x for s, x in code.items()}, **{f"ids_{s}": x for s, x in ids.items()})
clean, at = [], np.sort(np.random.default_rng(0).choice(n, min(500, n), replace=False))
for v, view in enumerate(R.VIEWS):
    rng, bank, got = np.random.default_rng([418, 31, v]), np.load(A / f"bank_n4_96/train_{view}.npy"), []
    for m in range(3):
        for i in range(0, len(at), 32):
            x = torch.from_numpy(bank[at[i:i + 32]].astype(np.float32))[:, None]
            got.append(one(nets[v], warm.jitter(S.curve(x, np.exp(rng.uniform(-.3, .3, len(x)))), 1.5, 3.0, rng)[:, 0].numpy()))
    old = np.concatenate([code[s][v] for s in R.SPLITS]).astype(np.float64)
    mean, sd = old[:n].mean(0), old[:n].std(0) + 1e-12
    q, b = ((np.concatenate(got) - mean) / sd).reshape(3, len(at), 512), (old[:n] - mean) / sd
    q, between = (q - q.mean(0)).reshape(-1, 512), np.cov(b.T)
    between += .001 * np.trace(between) / 512 * np.eye(512)
    lam, vec = eigh(q.T @ q / (2 * len(at)), between)
    vec = vec[:, lam > 1]
    clean.append((old - mean) / sd @ (np.eye(512) - vec @ vec.T @ between))
(A / "stage418style/style_run/style").mkdir(parents=True, exist_ok=True)
np.savez(A / M.CLEANED["NA42"], clean=np.stack(clean).astype(np.float32))
r, rows = np.random.default_rng(3), np.arange(everyone)
held = rows >= n
(A / "stage384/local").mkdir(parents=True, exist_ok=True)
np.savez(A / "stage384/local/people.npz", rows=rows, y=np.concatenate([code[s][0] for s in R.SPLITS])[:, :20] @ r.normal(size=(20, 253)) + .05 * r.normal(size=(everyone, 253)), held=held, cov=np.zeros((everyone, 1)), at=rows, seed=281)
for s in ("1",):   # the usual network's last codes
    f = R.files_of(A, f"U{s}")[step]
    if not f.exists():
        c = {k: r.normal(size=(2, len(i), 512)).astype(np.float32) for k, i in ids.items()}
        np.savez(f, meta=json.dumps({"step": step}), **{f"code_{k}": x for k, x in c.items()}, **{f"ids_{k}": x for k, x in ids.items()})
(O / "parts").mkdir(exist_ok=True)
for t in ("A1", "B1", "C1", "D1", "U1"):
    np.savez(O / f"parts/{t}.npz", r=r.normal(size=(2, 2, 1001)))
(O / "DONE_read").touch()
print("WORLD DONE", n, everyone, edge)
