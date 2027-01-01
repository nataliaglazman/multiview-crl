"""Stage 427's training code on made-up scans, processor only.   python test427.py WORK   (runtest.sh sets the paths)"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from types import SimpleNamespace

import local415 as L
import local427 as M
import warm

W, PY, HERE, C = Path(sys.argv[1]), sys.executable, Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]
say = lambda *x: print(*x, flush=True)
W.mkdir(parents=True)
EDGE_T = 64  # made-up scans of 64 voxels: the network's own cells of 8
at = np.arange(EDGE_T) // 16
np.savez(W / "boxes.npz", GEO256=(at[:, None, None] * 16 + at[None, :, None] * 4 + at[None, None, :]).astype(np.int16))
boxes = np.load(W / "boxes.npz")["GEO256"]


def network(units=512):
    model = SimpleNamespace(encoder=None, encoder_v1=None)
    warm.ae_arm(model, 42, 2, EDGE_T, units, True)
    warm.cut_residual_channel(model)
    return model.encoder, model.encoder_v1


# 1. the loss of one scan type against a plain loop over voxels; the answers come from the picture given and carry a gradient
both = network()
torch.manual_seed(0)
M.SHARE = 5.
small = M.Unmoved(512, M.CHANNELS, L.shares(boxes, M.EDGE))
moved, still = torch.randn(4, 1, *(EDGE_T,) * 3), torch.randn(4, 1, *(EDGE_T,) * 3)
z = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-6)
for v, net in enumerate(both):
    code = net(moved).flatten(1)
    loss, right = small.one(v, code, net, still)
    layer = net.net[:6](still)
    assert layer.shape == (4, 64, 8, 8, 8)
    for b in (0, 21, 63):
        q = np.argwhere(boxes == b) // 8
        k = z(layer[:, :, q[:, 0], q[:, 1], q[:, 2]].mean(2) @ small.box[v][b])
        a = z(small.ask[v](z(code))[:, b * 8:(b + 1) * 8])
        s = torch.stack([torch.stack([torch.cosine_similarity(a[i], k[j], 0) for j in range(4)]) for i in range(4)]) / .1
        assert abs(float(-torch.log_softmax(s, 1).diag().mean() - loss[b])) < 2e-3, (v, b)
g = torch.autograd.grad(loss.mean(), [both[1].net[0].weight, small.box[1], small.ask[1].weight])
assert all(float(x.abs().sum()) > 0 for x in g)
say("1 PASS: the loss equals a plain loop; the gradient reaches the first convolution through the unmoved scan")


# 2. one scan type after the other = both together: the same gradients, for the networks and the heads, and the same steered weight
def step(net, small, joint):
    decode = [torch.nn.Linear(512, 8) for _ in range(2)]
    for d in decode:
        torch.nn.init.constant_(d.weight, .01), torch.nn.init.zeros_(d.bias)
    small.now.fill_(.7)
    small.begin(50)
    main = lambda v, c: 3. * ((decode[v](c) - still[:, 0, 0, 0, :8]) ** 2).mean() / 2
    codes = [n(moved).flatten(1) for n in net]
    if joint:
        total = sum(main(v, codes[v]) for v in range(2))
        term = sum(small.one(v, codes[v], net[v], still)[0].mean() for v in range(2)) / 2
        (total + .7 * term).backward()
        size = lambda x: torch.cat(torch.autograd.grad(x, codes, retain_graph=True)).square().mean().sqrt()
        codes2 = [n(moved).flatten(1) for n in net]
        codes = codes2
        t2 = sum(small.one(v, codes2[v], net[v], still)[0].mean() for v in range(2)) / 2
        m2 = sum(main(v, codes2[v]) for v in range(2))
        want = float(M.SHARE * size(m2) / size(t2))
        return float(np.exp(.3 * np.log(.7) + .7 * np.log(want)))
    for v in range(2):
        small.add(main(v, codes[v]), v, codes[v], net[v], still).backward()
    small.end()
    return float(small.now)


got = []
for joint in (False, True):
    net = network()
    torch.manual_seed(1)
    small = M.Unmoved(512, M.CHANNELS, L.shares(boxes, M.EDGE))
    got.append((step(net, small, joint), [p.grad.clone() for n in net for p in n.parameters()], [p.grad.clone() for p in small.parameters()]))
far = max(float((a - b).abs().max() / b.abs().max().clamp_min(1e-12)) for k in (1, 2) for a, b in zip(got[0][k], got[1][k]))
assert far < 1e-4 and abs(got[0][0] / got[1][0] - 1) < 1e-4, (far, got[0][0], got[1][0])
say(f"2 PASS: T1 then FLAIR gives the gradients of both together (largest distance {far:.0e}) and the same steered weight ({got[0][0]:.4g})")
M.SHARE = None

root, rng, n0 = W / "bank_n4_192", np.random.default_rng(427), 0
root.mkdir()
(root / "bank_meta.json").write_text("{}")
for split, n in (("train", 96), ("val", 34), ("test", 34)):
    shared = rng.standard_normal((n, 4, 4, 4), dtype=np.float32).repeat(16, 1).repeat(16, 2).repeat(16, 3)
    for view, sign in (("t1", 1), ("flair", -1)):
        np.save(root / f"{split}_{view}.npy", (sign * shared + .4 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
    np.save(root / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)]))
    n0 += n
FLAGS = "--pool tail --t1key t1 --real --jitter 3 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 20 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --resume --fifth-conv --seed 42 --recon-only --one-scan-type-at-a-time".split()


def run(name, script, path, steps, every):
    env = {**os.environ, "PYTHONPATH": path + ":" + os.environ["REST"], "S421_BOXES": str(W / "boxes.npz")}
    with open(W / f"{name}.log", "w") as f:
        subprocess.run([PY, str(W.parent / "bin/det301.py"), *script, str(root), str(W / name), "cold", str(steps), str(every), *FLAGS], env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


equal = lambda p, q: p.keys() == q.keys() and all(torch.equal(p[k], q[k]) for k in p)
state = lambda name, step: torch.load(W / name / f"model_{step:05d}.pt", map_location="cpu", weights_only=False)
new, mine = f"{HERE}:{C / 'stage415'}", str(HERE / "whole427.py")
# 3. weight 0 is stage 313's autoencoder, bit for bit
run("a_own256w0_j3_s42", [mine, "train", "w0"], new, 30, 10)
run("b_j3_s42", [str(C / "stage313/warm.py")], str(C / "stage313"), 30, 10)
a, b = state("a_own256w0_j3_s42", 30), state("b_j3_s42", 30)
assert equal(a["model"], b["model"]) and equal(a["recon"]["decoders"], b["recon"]["decoders"])
say("3 PASS: with weight 0, 30 steps give stage 313's networks and decoders bit for bit")
# 4. a held share is learned and steered
run("c_own256share_j3_s42", [mine, "train", "share=6"], new, 120, 60)
hist = json.loads((W / "c_own256share_j3_s42/report.json").read_text())["history"]
say("   ", [(r["step"], r["small"]["weight now"], r["small"]["validation"], r["heldout_recon"]) for r in hist])
assert hist[0]["small"]["weight now"] == 0 and hist[-1]["small"]["weight now"] > 0 and hist[-1]["small"]["validation"]["right"] > 3 / 32
say("4 PASS: the small matches are learned on made-up scans")
say("ALL TESTS PASS")
