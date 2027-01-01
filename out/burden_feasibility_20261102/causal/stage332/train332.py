"""Stage 332: train pairs of small networks on the drawn scenes, and keep their codes of the held-out scenes at many steps. Rules: NOTES.md.

    python train332.py --set disc10 --goal match --batches similar --seeds 1-10 --out <folder>

The runs of one call are trained side by side and share nothing: each has its own weights, scenes, batches and gradient clip.
--goal match    the recipe of the brain study's newer network (stage 326) in two dimensions: contrastive, the two looks of a scene are matched
--goal labels   the label-trained twin: the same networks with eight units, each trained to follow one factor of the scene
--batches       random, or similar (a scene beside the 31 with the most similar codes, found again every 500 steps)
--quarter       the networks see only the quarter of the picture that holds the disc
--steps N       the total; goes on from the saved state if there is one

Writes run.npz (codes: read x run x look x scene x unit; losses: run x mean of 50 steps), run.json and state.pt.
"""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import scenes332 as S

UNITS, BATCH, POOL, EVERY = 11, 32, 2000, 500   # a new pool of scenes every 500 steps
RATE, CLIP, TAU = 1e-4, 2., .1
READS = (0, 50, 100, 200, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 10000, 12000, 16000, *range(20000, 50001, 5000), *range(60000, 100001, 10000), *range(120000, 300001, 20000))
KEEP, MEAN = 10000, 50   # the state is saved, and a mean loss noted, this often


def one_network(units):
    """Four stride-2 convolutions, flatten, one linear map (FlatEncoder of stage 301's warm.py, in two dimensions)."""
    layers = []
    for a, b in ((1, 16), (16, 32), (32, 64), (64, 64)):
        layers += [nn.Conv2d(a, b, 4, stride=2, padding=1), nn.GELU()]
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * (S.SIDE // 16) ** 2, units))


class Networks(nn.Module):
    """The networks of all runs, two a run (one per look, both from the same starting weights). Every weight has the network as its first axis."""

    def __init__(self, seeds, units):
        super().__init__()
        made = []
        for seed in seeds:
            torch.manual_seed(seed)
            made += [[p.detach().clone() for p in one_network(units).parameters()]] * 2
        self.runs = len(seeds)
        self.weights = nn.ParameterList(torch.stack(same) for same in zip(*made))   # weight, bias, weight, bias, ...

    def forward(self, x):   # run x look x scene x 64 x 64 -> run x look x scene x unit
        runs, _, scenes = x.shape[:3]
        *layers, weight, bias = self.weights
        x = x.flatten(0, 1).transpose(0, 1)
        for w, b in zip(layers[::2], layers[1::2]):
            x = F.gelu(F.conv2d(x, w.flatten(0, 1), b.flatten(), stride=2, padding=1, groups=2 * runs))
        x = x.reshape(scenes, 2 * runs, -1).transpose(0, 1)
        return torch.baddbmm(bias[:, None], x, weight.transpose(1, 2)).unflatten(0, (runs, 2))

    def clip(self):
        """The gradient of each run (both its networks) cut to length 2, as torch's clip_grad_norm_ does it for one run."""
        length = sum(p.grad.reshape(self.runs, -1).square().sum(1) for p in self.weights).sqrt()
        factor = (CLIP / (length + 1e-6)).clamp(max=1).repeat_interleave(2)
        for p in self.weights:
            p.grad.mul_(factor.reshape(-1, *[1] * (p.dim() - 1)))


@torch.no_grad()
def encode(net, x):
    """x: run x look x scene x 64 x 64, or without the run axis if all runs see the same scenes."""
    x = x if x.dim() == 5 else x.expand(net.runs, *x.shape)
    return torch.cat([net(part) for part in x.split(250, 2)], 2)


def level(x):
    """Every unit standardized over the batch (the scenes are the axis before the units)."""
    return (x - x.mean(-2, keepdim=True)) / (x.std(-2, keepdim=True) + 1e-6)


def label_loss(codes, factors):
    """One number a run: the squared distance between each unit and its factor, both standardized, so that the size of the codes plays no part here either."""
    return (level(codes) - level(factors)[:, None]).square().mean((1, 2, 3))


def match_loss(codes):
    """InfoNCE, one number a run. Codes standardized over the batch in each look, cosine, wrong partners from the other look only, both directions added."""
    z = F.normalize(level(codes), dim=-1)
    alike = z[:, 0] @ z[:, 1].transpose(1, 2) / TAU
    partner = torch.arange(alike.shape[1], device=alike.device).expand(alike.shape[:2])
    return (F.cross_entropy(alike.transpose(1, 2), partner, reduction="none") + F.cross_entropy(alike, partner, reduction="none")).mean(1)


def nearest(codes, count=BATCH - 1):
    """For every scene of one run the `count` others with the most similar codes (both looks side by side, every unit standardized)."""
    f = torch.cat([codes[0], codes[1]], 1).double()
    f = (f - f.mean(0)) / f.std(0, unbiased=False).clamp_min(1e-300)
    apart = torch.cdist(f, f)
    apart.fill_diagonal_(float("inf"))
    return apart.topk(count, largest=False).indices.cpu().numpy()


def pick(rng, near=None):
    """The batches from one pool: 32 scenes at random, or a scene and its 31 nearest."""
    if near is None:
        return rng.random((EVERY, POOL)).argpartition(BATCH, 1)[:, :BATCH]
    anchors = rng.permutation(POOL)[:EVERY]
    return np.column_stack([anchors, near[anchors]])


def replace(path, write):
    write(path.with_name("part_" + path.name))
    os.replace(path.with_name("part_" + path.name), path)


def train(name, goal, batches, seeds, steps, out, quarter=False, device="cpu"):
    assert not (goal == "labels" and batches == "similar"), "the twin has random batches"
    assert steps % EVERY == 0, "whole pools only"
    out.mkdir(parents=True, exist_ok=True)
    what = dict(set=name, goal=goal, batches=batches, seeds=list(seeds), quarter=quarter)
    net = Networks(seeds, UNITS if goal == "match" else len(S.FACTORS)).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=RATE)
    cut = S.quarter if quarter else (lambda x: x)
    held = S.held_out(name)
    test = cut(held["pictures"]).transpose(0, 1).to(device)
    done, spent, reads, losses = 0, 0., {}, []
    if (out / "state.pt").exists():
        state = torch.load(out / "state.pt", map_location=device, weights_only=False)
        assert state["what"] == what, (state["what"], what)
        net.load_state_dict(state["net"]); optimizer.load_state_dict(state["optimizer"])
        done, spent, reads, losses = state["done"], state["spent"], state["reads"], state["losses"]
    else:
        reads[0] = encode(net, test).cpu().numpy()

    start, recent, run = time.time(), 0, torch.arange(len(seeds), device=device)[:, None]
    for step in range(done + 1, steps + 1):
        k = (step - 1) % EVERY
        if k == 0:
            pool = (step - 1) // EVERY
            new = [S.scenes("train", seed, pool, POOL, S.SETS[name], device) for seed in seeds]
            x = torch.stack([cut(n["pictures"]) for n in new])
            factors = torch.as_tensor(np.stack([n["z"] for n in new]), dtype=torch.float32, device=device)
            near = [nearest(c) for c in encode(net, x.transpose(1, 2))] if batches == "similar" else [None] * len(seeds)
            chosen = torch.as_tensor(np.stack([pick(np.random.default_rng([332, 9, seed, pool]), n) for seed, n in zip(seeds, near)]), device=device)
        codes = net(x[run, chosen[:, k]].transpose(1, 2))
        loss = match_loss(codes) if goal == "match" else label_loss(codes, factors[run, chosen[:, k]])
        optimizer.zero_grad(set_to_none=True)
        loss.sum().backward()
        net.clip()
        optimizer.step()
        recent = recent + loss.detach()
        if step % MEAN == 0:
            losses.append((recent / MEAN).cpu().numpy()); recent = 0
        if step in READS:
            reads[step] = encode(net, test).cpu().numpy()
        if step % KEEP == 0 or step == steps:
            now = spent + time.time() - start
            assert np.isfinite(losses).all()
            state = dict(what=what, net=net.state_dict(), optimizer=optimizer.state_dict(), done=step, spent=now, reads=reads, losses=losses)
            replace(out / "state.pt", lambda f: torch.save(state, f))
            print(f"{out.name} step {step}, {now:.0f} s, loss " + " ".join(f"{v:.3f}" for v in losses[-1]) + " (at first: " + " ".join(f"{v:.2f}" for v in losses[0]) + ")", flush=True)
    order = sorted(reads)
    replace(out / "run.npz", lambda f: np.savez(f, steps=np.array(order), codes=np.stack([reads[s] for s in order]), losses=np.stack(losses, 1).astype(np.float32)))
    here = Path(__file__).parent
    about = dict(what, steps=steps, seconds=round(spent + time.time() - start, 1), device=str(device), threads=torch.get_num_threads(), machine=platform.machine(),
                 torch=torch.__version__, held_out=held["sha"], code={n: hashlib.sha256((here / n).read_bytes()).hexdigest()[:12] for n in ("train332.py", "scenes332.py")})
    replace(out / "run.json", lambda f: f.write_text(json.dumps(about, indent=1)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--set", choices=S.SETS, required=True)
    p.add_argument("--goal", choices=("match", "labels"), required=True)
    p.add_argument("--batches", choices=("random", "similar"), default="random")
    p.add_argument("--seeds", required=True, help="for example 1-10, or 101")
    p.add_argument("--steps", type=int, default=50_000)
    p.add_argument("--quarter", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    first, _, last = a.seeds.partition("-")
    train(a.set, a.goal, a.batches, range(int(first), int(last or first) + 1), a.steps, a.out, a.quarter, a.device)
