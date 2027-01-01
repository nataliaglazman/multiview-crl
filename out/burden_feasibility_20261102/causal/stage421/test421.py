"""Stage 421's training code on made-up scans, processor only.   python test421.py WORK   (runtest.sh sets the paths)"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import local415 as L
import local421 as M

W, PY, HERE, C = Path(sys.argv[1]), sys.executable, Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]
say = lambda *x: print(*x, flush=True)
# 1. the saved 1 mm boxes, the real scan size, the trainer's own network: the loss against a plain loop over 1 mm voxels
import warm  # noqa: E402
from types import SimpleNamespace  # noqa: E402

real, small2 = np.load(HERE / "boxes421.npz")["GEO256"], np.load(C / "stage212/run/parcels212.npz")["GEO256"]
assert real.shape == (192,) * 3 and np.array_equal(np.bincount(real[real >= 0]), 8 * np.bincount(small2[small2 >= 0]))
model = SimpleNamespace(encoder=None, encoder_v1=None)
warm.ae_arm(model, 42, 2, 192, 512, True); warm.cut_residual_channel(model)
both = (model.encoder, model.encoder_v1)
torch.manual_seed(0)
small = L.SmallMatches(512, M.CHANNELS, L.shares(real, M.EDGE)); small.watch(both)
x = torch.randn(8, 1, 192, 192, 192)
with torch.no_grad():
    small.on = True; pair = torch.stack([e(a).flatten(1) for e, a in zip(both, x.chunk(2))]); small.on = False
    layers = [a.clone() for a in small.seen]
    assert layers[0].shape == (4, 64, 24, 24, 24) and torch.equal(layers[1], both[1].net[:6](x[4:]))
    loss, _ = small.losses(pair)
    z = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-6)
    for v in range(2):
        for b in (0, 128, 255):
            at = np.argwhere(real == b) // 8
            means = layers[1 - v][:, :, at[:, 0], at[:, 1], at[:, 2]].mean(2)
            q, k = z(small.ask[v](z(pair[v]))[:, b * 8:(b + 1) * 8]), z(means @ small.box[1 - v][b])
            s = torch.stack([torch.stack([torch.cosine_similarity(q[i], k[j], 0) for j in range(4)]) for i in range(4)]) / .1
            assert abs(float(-torch.log_softmax(s, 1).diag().mean()) - float(loss[v, b])) < 2e-3, (v, b)
say("1 PASS: at the real size with the saved boxes, the loss equals a plain loop over the boxes' 1 mm voxels")
del x, layers, model, both, small
root, rng, n0 = W / "bank_n4_192", np.random.default_rng(421), 0
root.mkdir(parents=True)
(root / "bank_meta.json").write_text("{}")
for split, n in (("train", 128), ("val", 48), ("test", 34)):
    shared = rng.standard_normal((n, 4, 4, 4), dtype=np.float32).repeat(16, 1).repeat(16, 2).repeat(16, 3)
    for view, sign in (("t1", 1), ("flair", -1)):
        np.save(root / f"{split}_{view}.npy", (sign * shared + .4 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
    np.save(root / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)]))
    n0 += n
at = np.arange(64) // 16
np.savez(W / "boxes.npz", GEO256=(at[:, None, None] * 16 + at[None, :, None] * 4 + at[None, None, :]).astype(np.int16))
FLAGS = "--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 50 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed 42".split()


def run(name, script, path, steps, every):
    env = {**os.environ, "PYTHONPATH": path + ":" + os.environ["REST"], "S421_BOXES": str(W / "boxes.npz")}
    with open(W / f"{name}.log", "w") as f:
        subprocess.run([PY, str(W.parent / "bin/det301.py"), *script, str(root), str(W / name), "cold", str(steps), str(every), *FLAGS], env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


equal = lambda p, q: p.keys() == q.keys() and all(torch.equal(p[k], q[k]) for k in p)
state = lambda name, step: torch.load(W / name / f"model_{step:05d}.pt", map_location="cpu", weights_only=False)
new, mine = f"{HERE}:{C / 'stage415'}", str(HERE / "whole421.py")
# 2. weight 0 is stage 276's network, bit for bit
run("a_small256w0_j3_s42", [mine, "train", "0"], new, 60, 30)
run("b_j3_s42", [str(C / "stage276/warm.py")], str(C / "stage276"), 60, 30)
assert equal(state("a_small256w0_j3_s42", 60)["model"], state("b_j3_s42", 60)["model"])
say("2 PASS: with weight 0, 60 steps give stage 276's network bit for bit")
# 3. weight 4 is learned
run("c_small256w4_j3_s42", [mine, "train", "4"], new, 200, 100)
hist = json.loads((W / "c_small256w4_j3_s42/report.json").read_text())["history"]
say("   ", [(r["step"], r["small"]["validation"]) for r in hist])
assert hist[-1]["small"]["validation"]["right"] > 3 / 32
a, b = state("c_small256w4_j3_s42", 200), state("b_j3_s42", 60)
say("3 PASS: the small matches are learned on made-up scans")
say("ALL TESTS PASS")
