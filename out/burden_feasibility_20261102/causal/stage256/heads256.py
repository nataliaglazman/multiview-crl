"""Stage 256's two-view heads (rules in causal/stage256/NOTES.md, written 17 Dec 18:42 before this code or any result; the
form fixed by the trial on made-up scans, pilot/): one linear map per box and scan (T1 or FLAIR), from the box's features to
32 units. The loss is stage 213's InfoNCE between a person's two scans, per box, the mean over the boxes. Torch and numpy
only; no label enters.

    train(x, fit, held, ..)     one head: trained on the people `fit`, stopped at the lowest two-view loss on `held`
    crossfit(x, folds, ..)      stage 256's heads: one per outer fold, trained without that fold's people
    untrained(x, fit, seed)     the codes of a head that was never trained (described)

x is (2 scans, boxes, people, channels). Every head standardizes it by its own fitting people, and returns everyone's
codes from both scans.
"""

import numpy as np
import torch
from torch import nn

TAU, UNITS, BATCH, CLIP = 0.1, 32, 64, 2.0  # stage 213's
LR, STEPS, EVERY, PATIENCE = 1e-3, 10000, 100, 1000  # the trial's: at most STEPS; the held-back loss read every EVERY steps;
#                                                      training ends PATIENCE steps after its lowest value
HELD = 0.1  # the share of a head's people held back to stop it


def match(z1, z2):
    """Stage 213's infonce and top1 (box_infonce.py) by matrix products: z1, z2 (boxes, people, units), a person's two
    codes. Each scan's codes standardized over the people, cosine, the other scan's other people as negatives. Returns
    (loss: both directions summed, the mean over the boxes; match rate per box: the share of people whose own other-scan
    code is the nearest, both directions averaged)."""
    h = [(z - z.mean(1, keepdim=True)) / (z.std(1, keepdim=True) + 1e-6) for z in (z1, z2)]
    h = [nn.functional.normalize(z, dim=2, eps=1e-8) for z in h]
    cos = h[0] @ h[1].transpose(1, 2)
    own = torch.arange(z1.shape[1], device=z1.device)
    loss = sum(nn.functional.cross_entropy(c.reshape(-1, len(own)) / TAU, own.repeat(len(z1))) for c in (cos, cos.transpose(1, 2)))
    with torch.no_grad():
        rate = ((cos.argmax(2) == own).float().mean(1) + (cos.argmax(1) == own).float().mean(1)) / 2
    return loss, rate


class Head(nn.Module):
    """One linear map per box and scan, all boxes at once."""

    def __init__(self, boxes, channels, units=None):
        super().__init__()
        self.w = nn.Parameter(torch.randn(2, boxes, channels, units or UNITS) / channels ** 0.5)

    def forward(self, x, scan):
        return x @ self.w[scan]


def standardized(x, fit):
    """x on its device, each scan, box and channel standardized over the people `fit`; and the means and SDs used."""
    mean, sd = x[:, :, fit].mean(2, keepdim=True), x[:, :, fit].std(2, keepdim=True)
    return (x - mean) / (sd + 1e-6), mean, sd


def everyones(net, x):
    with torch.no_grad():
        return torch.stack([net(x[v], v) for v in (0, 1)]).float().cpu().numpy()


def untrained(x, fit, seed, device="cuda"):
    torch.manual_seed(seed)
    x, _, _ = standardized(x.to(device), torch.as_tensor(fit, device=device))
    return everyones(Head(x.shape[1], x.shape[3]).to(device), x)


def train(x, fit, held, seed, device="cuda", steps=STEPS):
    """One head. `x` (2, boxes, people, channels) float tensor on any device; `fit` and `held` index people. Returns
    (codes (2, boxes, people, units) float32 numpy, the trained weights with the inputs' means and SDs, record)."""
    if set(fit.tolist()) & set(held.tolist()):
        raise ValueError("a held-back person is in the fitting set")
    torch.manual_seed(seed)
    fit, held = (torch.as_tensor(i, device=device) for i in (fit, held))
    x, mean, sd = standardized(x.to(device), fit)
    net = Head(x.shape[1], x.shape[3]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    order = torch.Generator(device).manual_seed(seed + 10000)
    best, weights, curve = (np.inf, 0, 0.0), None, []
    for step in range(1, steps + 1):
        i = fit[torch.randperm(len(fit), generator=order, device=device)[:BATCH]]
        loss, _ = match(net(x[0][:, i], 0), net(x[1][:, i], 1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        opt.step()
        if step % EVERY == 0 or step == steps:
            with torch.no_grad():
                now, rate = match(net(x[0][:, held], 0), net(x[1][:, held], 1))
            now = float(now)
            if now < best[0]:
                best, weights = (now, step, float(rate.mean())), net.w.detach().clone()
            curve.append([step, round(float(loss.detach()), 4), round(now, 4)])
            if not np.isfinite(now) or step - best[1] >= PATIENCE:
                break
    if weights is None:
        raise ValueError("the two-view loss is not finite")
    with torch.no_grad():
        net.w.copy_(weights)
    state = {"w": weights.cpu(), "mean": mean.cpu(), "sd": sd.cpu()}
    return everyones(net, x), state, {"seed": seed, "fit": len(fit), "held": len(held), "loss": best[0], "step": best[1],
                                      "top1": best[2], "chance": 1 / len(held), "stopped": step,
                                      "curve": curve[:: max(1, len(curve) // 25)]}


def people_of(fold, everyone, seed):
    """One fold's fitting and held-back people: `everyone` without `fold` (the outer fold's people, as indices into the
    bank), shuffled by `seed`; the first tenth is held back."""
    rest = np.setdiff1d(np.arange(everyone), fold)
    rest = np.random.default_rng(seed).permutation(rest)
    cut = int(round(HELD * len(rest)))
    return np.sort(rest[cut:]), np.sort(rest[:cut])


def crossfit(x, folds, seed, device="cuda", steps=STEPS):
    """Stage 256's heads for one seed: per outer fold, train's (codes, state, record) of a head that never saw the fold's
    people."""
    out = []
    for f, fold in enumerate(folds):
        fit, held = people_of(fold, x.shape[2], seed * 100 + f)
        if (set(fit.tolist()) | set(held.tolist())) & set(np.asarray(fold).tolist()):
            raise ValueError("a head would see a person it is read on")
        codes, state, rec = train(x, fit, held, seed * 100 + f, device, steps)
        out.append((codes, state, {"fold": f, "unseen": len(fold), **rec}))
    return out
