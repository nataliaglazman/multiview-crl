"""Stage 464's training code on made-up scans, processor only.   python test464.py WORK   (runtest.sh sets the paths)"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

import local415 as L
import local464 as M

W, PY, HERE, C = Path(sys.argv[1]), sys.executable, Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]
say = lambda *x: print(*x, flush=True)
# 1. the saved 1 mm boxes, the real scan size, the trainer's own network: the loss against a plain loop over 1 mm voxels
import warm  # noqa: E402
from types import SimpleNamespace  # noqa: E402

real = np.load(C / "stage421/boxes421.npz")["GEO256"]
model = SimpleNamespace(encoder=None, encoder_v1=None)
warm.ae_arm(model, 42, 2, 192, 512, True); warm.cut_residual_channel(model)
both = (model.encoder, model.encoder_v1)
torch.manual_seed(0)
M.U.WEIGHT = 4.
small = M.U.Unmoved(512, M.CHANNELS, L.shares(real, M.EDGE))
moved, clean = torch.randn(8, 1, 192, 192, 192), torch.randn(8, 1, 192, 192, 192)
grads, ps = [], [p for q in (*both, small) for p in q.parameters()]
for M.AGAIN in (True, False):
    pair = torch.stack([e(a).flatten(1) for e, a in zip(both, moved.chunk(2))])
    loss = M.term(small, both, pair, clean)
    for p in ps:
        p.grad = None
    loss.backward()
    grads.append([p.grad.clone() for p in ps])
assert all(torch.equal(a, b) for a, b in zip(*grads)) and grads[0][0].abs().max() > 0
with torch.no_grad():
    layers, z = [both[v].net[:6](clean[4 * v : 4 * v + 4]) for v in range(2)], lambda a: (a - a.mean(0)) / (a.std(0) + 1e-6)
    whole = []
    for v in range(2):
        for b in range(0, 256, 5):
            at = np.argwhere(real == b) // 8
            means = layers[v][:, :, at[:, 0], at[:, 1], at[:, 2]].mean(2)  # scan v's own unmoved picture
            q, k = z(small.ask[v](z(pair[v]))[:, b * 8:(b + 1) * 8]), z(means @ small.box[v][b])
            s = torch.stack([torch.stack([torch.cosine_similarity(q[i], k[j], 0) for j in range(4)]) for i in range(4)]) / .1
            mine = float(small.one(v, pair[v], both[v], clean[4 * v : 4 * v + 4])[0][b]) if b in (0, 125, 255) else None
            want = float(-torch.log_softmax(s, 1).diag().mean())
            assert mine is None or abs(mine - want) < 2e-3, (v, b, mine, want)
    each = [small.one(v, pair[v], both[v], clean[4 * v : 4 * v + 4])[0].mean() for v in range(2)]
    assert abs(float(loss) - float(sum(each) / 2)) < 1e-6
say("1 PASS: at the real size with the saved boxes, each scan's own unmoved picture answers, as in a plain loop; computing the pass again changes no gradient by a bit")
del moved, clean, layers, pair, loss, grads, both, small
M.U.WEIGHT = None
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
new, mine = f"{HERE}:{C / 'stage427'}:{C / 'stage415'}", str(HERE / "whole464.py")
# 2. weight 0 is stage 276's network, bit for bit
run("a_unmoved256w0_j3_s42", [mine, "train", "0"], new, 60, 30)
run("b_j3_s42", [str(C / "stage276/warm.py")], str(C / "stage276"), 60, 30)
assert equal(state("a_unmoved256w0_j3_s42", 60)["model"], state("b_j3_s42", 60)["model"])
say("2 PASS: with weight 0, 60 steps give stage 276's network bit for bit")
# 3. weight 4 is learned
run("c_unmoved256w4_j3_s42", [mine, "train", "4"], new, 200, 100)
hist = json.loads((W / "c_unmoved256w4_j3_s42/report.json").read_text())["history"]
say("   ", [(r["step"], r["small"]["validation"]) for r in hist])
assert hist[-1]["small"]["validation"]["right"] > 3 / 32
report = json.loads((W / "c_unmoved256w4_j3_s42/report.json").read_text())["args"]
assert report["small_matches"] == "own scan, unmoved, weight 4.0"
# 4. the described share runs on a saved run
env = {**os.environ, "PYTHONPATH": new + ":" + os.environ["REST"], "S421_BOXES": str(W / "boxes.npz")}
said = subprocess.run([PY, mine, "share", str(W / "c_unmoved256w4_j3_s42"), str(W / "share.json"), "3"], env=env, capture_output=True, text=True)
assert said.stdout.strip().splitlines()[-1].startswith("SHARE "), said.stderr[-600:]
say("4 PASS:", said.stdout.strip().splitlines()[-1], [[round(float(x), 3) for x in (r["usual match"], r["small matches"], *r["logged"])] for r in json.loads((W / "share.json").read_text())["steps"]])
say("3 PASS: the small matches are learned on made-up scans")
say("ALL TESTS PASS")
