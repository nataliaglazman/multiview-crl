"""Stage 415's training code on made-up scans, processor only.   python test415.py WORK   (PYTHONPATH as in job_train415.sh)
Made-up scans of 48 voxels: smooth shared patterns in 8 places a side and noise of each scan's own; 27 boxes."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import local415 as L

W = Path(sys.argv[1])
PY, HERE, C = sys.executable, Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]
STEPS = int(os.environ.get("TEST_STEPS", 300))


def bank():
    root, rng, n0 = W / "bank_n4_96", np.random.default_rng(415), 0
    root.mkdir(parents=True)
    (root / "bank_meta.json").write_text("{}")
    for split, n in (("train", 160), ("val", 64), ("test", 34)):
        shared = rng.standard_normal((n, 6, 6, 6), dtype=np.float32).repeat(8, 1).repeat(8, 2).repeat(8, 3)
        for view, sign in (("t1", 1), ("flair", -1)):
            np.save(root / f"{split}_{view}.npy", (sign * shared + .4 * rng.standard_normal(shared.shape, dtype=np.float32)).astype(np.float16))
        np.save(root / f"{split}_ids.npy", np.array([f"made{n0 + i:04d}" for i in range(n)]))
        n0 += n
    at = np.arange(48) // 16
    np.savez(W / "boxes.npz", GEO256=(at[:, None, None] * 9 + at[None, :, None] * 3 + at[None, None, :]).astype(int))
    return str(root)


FLAGS = "--pool tail --t1key t1 --real --rotate 3 --patch-weight 0 --contrastive-loss-type infonce --predict-weight 0 --content-units 512 --code-batches 50 --code-neighbours 31 --keep-checkpoints --backbone ae --cut-residual --seed 42 --jitter 1.5".split()


def run(name, script, path, steps, *extra):
    env = {**os.environ, "PYTHONPATH": path + ":" + os.environ["REST"], "S415_BOXES": str(W / "boxes.npz")}
    with open(W / f"{name}.log", "w") as f:
        subprocess.run([PY, str(W.parent / "bin/det301.py"), *script, str(W / "bank_n4_96"), str(W / name), "cold", str(steps), str(steps // 2), *FLAGS, *extra], env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def equal(p, q):
    return p.keys() == q.keys() and all(torch.equal(p[k], q[k]) for k in p)


bank()
# 1. boxes: averages against a direct sum over voxels; the loss against a plain loop; rows and scans line up
rng = np.random.default_rng(1)
labels = np.full((48,) * 3, -1); inside = rng.random(labels.shape) < .7; labels[inside] = rng.integers(0, 5, inside.sum())
maps = rng.random((3, 4, 12, 12, 12)); big = maps.repeat(4, 2).repeat(4, 3).repeat(4, 4)
want = np.stack([[big[p][:, labels == b].mean(1) for p in range(3)] for b in range(5)])
got = torch.einsum("pcn,bn->bpc", torch.as_tensor(maps).flatten(2), torch.as_tensor(L.shares(labels))).numpy()
assert np.abs(got - want).max() < 1e-9
torch.manual_seed(0)
m = L.SmallMatches(6, 4, L.shares(labels)); x = [torch.randn(8, 4, 12, 12, 12) for _ in range(2)]; pair = torch.randn(2, 8, 6)
m.seen = list(x); loss, right = m.losses(pair)
z = lambda a: (a - a.mean(0)) / (a.std(0) + 1e-6)
for v in range(2):
    for b in range(5):
        means = torch.stack([(x[1 - v][p].flatten(1) * m.weight[b]).sum(1) for p in range(8)])
        q, k = z(m.ask[v](z(pair[v]))[:, b * 8:(b + 1) * 8]), z(means @ m.box[1 - v][b])
        s = torch.stack([torch.stack([torch.cosine_similarity(q[i], k[j], 0) for j in range(8)]) for i in range(8)]) / .1
        assert abs(float(-torch.log_softmax(s, 1).diag().mean()) - float(loss[v, b])) < 1e-4, (v, b)
real = np.load(C / "stage212/run/parcels212.npz")["GEO256"]  # the saved boxes themselves, int16
assert real.dtype == np.int16
big = rng.random((1, 2, 24, 24, 24)); full = big.repeat(4, 2).repeat(4, 3).repeat(4, 4)[0]
want = np.stack([full[:, real == b].mean(1) for b in range(256)])
got = torch.einsum("pcn,bn->bpc", torch.as_tensor(big).flatten(2), torch.as_tensor(L.shares(real)))[:, 0].numpy()
assert got.shape == (256, 2) and np.abs(got - want).max() < 1e-9
print("1b PASS: the same for stage 212's saved 256 boxes")
print("1 PASS: box averages and the loss equal plain loops (both ways round, people in order)")
# 2. weight 0 is stage 333's network, bit for bit
new, old = str(HERE), str(C / "stage301")
run("a_small256w0_20k_j1p5_s42", [str(HERE / "whole415.py"), "train", "0"], new, 100)
run("b_20k_j1p5_s42", [str(C / "stage333/whole333.py"), "train"], old, 100)
s = [torch.load(W / n / "model_00100.pt", map_location="cpu", weights_only=False) for n in ("a_small256w0_20k_j1p5_s42", "b_20k_j1p5_s42")]
assert equal(s[0]["model"], s[1]["model"])
print("2 PASS: with weight 0, 100 steps give stage 333's network bit for bit")
# 3. weight 4: learned, and the gradient reaches both networks' first layers through the answers; stop and resume
run("c_small256w4_20k_j1p5_s42", [str(HERE / "whole415.py"), "train", "4"], new, STEPS)
s = torch.load(W / f"c_small256w4_20k_j1p5_s42/model_{STEPS:05d}.pt", map_location="cpu", weights_only=False)
hist = json.loads((W / "c_small256w4_20k_j1p5_s42/report.json").read_text())["history"]
print("   small matches on validation people:", [(r["step"], r["small"]["validation"]) for r in hist])
assert hist[-1]["small"]["validation"]["right"] > 3 / 32
import warm  # noqa: E402
from types import SimpleNamespace  # noqa: E402
model = SimpleNamespace(encoder=None, encoder_v1=None); warm.ae_arm(model, 42, 2, 48, 512); warm.cut_residual_channel(model)
for part, e in (("encoder", model.encoder), ("encoder_v1", model.encoder_v1)):
    e.load_state_dict({k.removeprefix(part + "."): v for k, v in s["model"].items() if k.startswith(part + ".")})
small = L.SmallMatches(512, 32, L.shares(np.load(W / "boxes.npz")["GEO256"])); small.load_state_dict(s["small"]); small.watch((model.encoder, model.encoder_v1))
v = [torch.as_tensor(np.load(W / f"bank_n4_96/val_{k}.npy")[:32]).float()[:, None] for k in ("t1", "flair")]
def go(people=None, detach=False):
    small.on = True; code = torch.stack([e(a).flatten(1) for e, a in zip((model.encoder, model.encoder_v1), v)]); small.on = False
    if people is not None: small.seen = [a[people] for a in small.seen]
    return small.losses(code.detach() if detach else code)
right = float(go()[1].mean()); mixed = float(np.mean([float(go(torch.randperm(32, generator=torch.Generator().manual_seed(i)))[1].mean()) for i in range(20)]))
print(f"   right picks {right:.3f}; answers of mixed-up people {mixed:.3f} (chance {1 / 32:.3f})")
assert right > 3 / 32 and abs(mixed - 1 / 32) < .012
go(detach=True)[0].mean().backward()
for e in (model.encoder, model.encoder_v1):
    g = [float(e.net[i].weight.grad.abs().sum()) if e.net[i].weight.grad is not None else 0.0 for i in (0, 2, 4)]
    assert g[0] > 0 and g[1] > 0 and g[2] == 0, g
print("3 PASS: the small matches are learned, fall to chance for mixed-up people, and train both 8 mm layers from the answers' side too")
# 4. scans' own order: T1 asks FLAIR's boxes. With one person's FLAIR box layer changed, only T1's questions about that person move.
small.on = True; code = torch.stack([e(a).flatten(1) for e, a in zip((model.encoder, model.encoder_v1), v)]); small.on = False
keep = [a.detach() for a in small.seen]; at = np.unravel_index(int(np.flatnonzero(small.weight[5].numpy())[0]), (12,) * 3)
def table(change):
    small.seen = [a.clone() for a in keep]
    if change: small.seen[1][7, :, at[0], at[1], at[2]] += 5
    return [s.detach() for s in small.scores(code)]
a, b = table(False), table(True); moved = [(x - y).abs() > 1e-6 for x, y in zip(a, b)]
assert not moved[1].any() and moved[0][5].any() and not torch.cat([moved[0][:5], moved[0][6:]]).any()
print("4 PASS: a change in FLAIR's box 5 moves only T1's questions in box 5")
print("ALL TESTS PASS")
