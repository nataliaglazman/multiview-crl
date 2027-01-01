"""Stage 420's training code on made-up scans, processor only.   python test420.py WORK   (runtest.sh sets the paths)
Made-up scans of 48 voxels: patterns that both scans show, louder patterns of each scan's own, noise; 27 boxes, and stage 212's saved ones for the averages."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import local415 as L
import local420 as M

W, PY, HERE, C = Path(sys.argv[1]), sys.executable, Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]
root, rng, n0 = W / "bank_n4_96", np.random.default_rng(420), 0
root.mkdir(parents=True)
(root / "bank_meta.json").write_text("{}")
for split, n in (("train", 160), ("val", 64), ("test", 34)):
    blocks = lambda: rng.standard_normal((n, 6, 6, 6), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
    shared = blocks()
    for view, sign in (("t1", 1), ("flair", -1)):
        np.save(root / f"{split}_{view}.npy", (sign * shared + blocks() + .4 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
    np.save(root / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)]))
    n0 += n
at = np.arange(48) // 16
np.savez(W / "boxes.npz", GEO256=(at[:, None, None] * 9 + at[None, :, None] * 3 + at[None, None, :]).astype(np.int16))
FLAGS = "--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 50 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5".split()


def run(name, script, path, steps, *extra):
    env = {**os.environ, "PYTHONPATH": path + ":" + os.environ["REST"], "S415_BOXES": str(W / "boxes.npz")}
    with open(W / f"{name}.log", "w") as f:
        subprocess.run([PY, str(W.parent / "bin/det301.py"), *script, str(root), str(W / name), "cold", str(steps), str(steps // 2), *FLAGS, *extra], env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


equal = lambda p, q: p.keys() == q.keys() and all(torch.equal(p[k], q[k]) for k in p)
state = lambda name, step: torch.load(W / name / f"model_{step:05d}.pt", map_location="cpu", weights_only=False)
new, old, mine = f"{HERE}:{C / 'stage415'}", str(C / "stage301"), str(HERE / "whole420.py")
# 1. the loss against a plain loop, with the saved boxes at the real size: scan v's questions, scan v's own second look
real = np.load(os.environ.get("PARCELS", C / "stage212/run/parcels212.npz"))["GEO256"]
M.WEIGHT, M.LOOK = 4.0, "second"
torch.manual_seed(0)
small = M.OwnMatches(6, 32, L.shares(real))
nets = [torch.nn.Module() for _ in range(2)]
for e in nets:
    e.net = torch.nn.Sequential(torch.nn.Conv3d(1, 16, 4, 2, 1), torch.nn.GELU(), torch.nn.Conv3d(16, 32, 4, 2, 1), torch.nn.GELU(), torch.nn.Conv3d(32, 4, 4, 2, 1))
x, pair = torch.randn(10, 1, 96, 96, 96), torch.randn(2, 5, 6)
small.second(nets, x)
loss, _ = small.losses(pair)
z = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-6)
for v in range(2):
    layer = nets[v].net[:4](x[5 * v:5 * v + 5])
    big = layer.repeat_interleave(4, 2).repeat_interleave(4, 3).repeat_interleave(4, 4)
    for b in (0, 100, 255):
        means = big[:, :, torch.as_tensor(real == b)].mean(2)
        q, k = z(small.ask[v](z(pair[v]))[:, b * 8:(b + 1) * 8]), z(means @ small.box[v][b])
        s = torch.stack([torch.stack([torch.cosine_similarity(q[i], k[j], 0) for j in range(5)]) for i in range(5)]) / .1
        assert abs(float(-torch.log_softmax(s, 1).diag().mean()) - float(loss[v, b])) < 1e-3, (v, b)
print("1 PASS: with the saved boxes at the real size, the loss equals a plain loop; each scan is answered by its own second look")
# 2. weight 0 is the partner's network bit for bit, both kinds, both looks
if "from3" not in sys.argv:
    for kind, extra, how in (("aeenc", [], "second"), ("aerecon", ["--recon-only"], "second"), ("aerecon", ["--recon-only"], "same")):
        a, b = f"a_own256w0_20k_j1p5_{kind}_{how}", f"b_20k_j1p5_{kind}"
        run(a, [mine, "train", "w0", how], new, 60, *extra)
        if not (W / b).exists():
            run(b, [str(C / "stage333/whole333.py"), "train"], old, 60, *extra)
        s = state(a, 60), state(b, 60)
        assert equal(s[0]["model"], s[1]["model"]) and ("recon" not in s[1] or equal(s[0]["recon"]["decoders"], s[1]["recon"]["decoders"])), (kind, how)
    print("2 PASS: with weight 0, 60 steps give stage 333's and stage 344's networks bit for bit")
# 3. weight 4: learned; the gradient reaches the first two convolutions through the answers; mixed-up people fall to chance
T = "c_own256w4_20k_j1p5_s42"
run(T, [mine, "train", "w4", "second"], new, 300)
hist = json.loads((W / T / "report.json").read_text())["history"]
print("   ", [(r["step"], r["small"]["validation"]) for r in hist])
assert hist[-1]["small"]["validation"]["right"] > 3 / 32
import warm  # noqa: E402
from types import SimpleNamespace  # noqa: E402
s, model = state(T, 300), SimpleNamespace(encoder=None, encoder_v1=None)
warm.ae_arm(model, 42, 2, 48, 512); warm.cut_residual_channel(model)
both = (model.encoder, model.encoder_v1)
for part, e in zip(("encoder.", "encoder_v1."), both):
    e.load_state_dict({k.removeprefix(part): v for k, v in s["model"].items() if k.startswith(part)})
small = M.OwnMatches(512, 32, L.shares(np.load(W / "boxes.npz")["GEO256"])); small.load_state_dict(s["small"])
v = torch.cat([torch.as_tensor(np.load(root / f"val_{k}.npy")[:32]).float()[:, None] for k in ("t1", "flair")])
def go(order=None, detach=False, swap=False):
    code = torch.stack([e(a).flatten(1) for e, a in zip(both, v.chunk(2))])
    small.second(both, warm.jitter(v, 1.5, 3, np.random.default_rng(1)))
    if order is not None: small.seen = [a[order] for a in small.seen]
    if swap: small.seen = small.seen[::-1]
    return small.losses(code.detach() if detach else code)
right = go()[1].mean().item(); mixed = np.mean([go(torch.randperm(32, generator=torch.Generator().manual_seed(i)))[1].mean().item() for i in range(12)])
print(f"   right picks {right:.3f}, answers of the other scan put in their place {go(swap=True)[1].mean().item():.3f}, answers of mixed-up people {mixed:.3f} (chance .031)")
assert right > 3 / 32 and abs(mixed - 1 / 32) < .015
go(detach=True)[0].mean().backward()
for e in both:
    assert all(e.net[i].weight.grad.abs().sum() > 0 for i in (0, 2)) and e.net[4].weight.grad is None
print("3 PASS")
# 4. the held share: the weight keeps the small matches' gradient near the asked multiple of the main loss's, for the autoencoder
T = "d_own256share_20k_j1p5_s42"
run(T, [mine, "train", "share=2.5", "second"], new, 400, "--recon-only")
s = state(T, 400); print("    weights:", [round(r["small"]["weight now"], 5) if r["small"]["weight now"] == r["small"]["weight now"] else None for r in json.loads((W / T / "report.json").read_text())["history"]])
for part, e in zip(("encoder.", "encoder_v1."), both):
    e.load_state_dict({k.removeprefix(part): w for k, w in s["model"].items() if k.startswith(part)})
small.load_state_dict(s["small"]); dec = [warm.ReconDecoder(512, 48) for _ in range(2)]
for i, d in enumerate(dec): d.load_state_dict({k.removeprefix(f"{i}."): w for k, w in s["recon"]["decoders"].items() if k.startswith(f"{i}.")})
got = []
for i in range(6):
    t = torch.cat([torch.as_tensor(np.load(root / f"train_{k}.npy")[i * 20:i * 20 + 32]).float()[:, None] for k in ("t1", "flair")]); r = np.random.default_rng(i)
    code = torch.cat([e(a).flatten(1) for e, a in zip(both, warm.jitter(t, 1.5, 3, r).chunk(2))]); small.second(both, warm.jitter(t, 1.5, 3, r))
    main = sum(warm.recon_loss(dec[k](code[32 * k:32 * k + 32]), t[32 * k:32 * k + 32]) for k in range(2)) / 2
    got.append(M.ratio(small.now * small(torch.stack(code.chunk(2))), main, code))
print("    asked 2.5, found on six batches:", np.round(got, 2)); assert 1.6 < np.exp(np.mean(np.log(got))) < 3.9
print("4 PASS: the asked share is held")
print("ALL TESTS PASS")
