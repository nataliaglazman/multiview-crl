"""Stage 442: what a scan goes through before the encoder, on its own device: made-up head movement (move442.py) and a changed look, stage 266's four kinds at its strong setting (causal/stage266/augment266.py: brightness curve,
uneven brightness, blur, noise). Each scan has its own draws, so a person's T1 and FLAIR are disturbed independently. Everything grows from 0 to full over the first part of the training.

``look`` gives what augment266.intensity gives from the same generator (check442.py); only the blur is computed another way: each axis is one matrix product a scan in place of a grouped 3D convolution.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

import move442

STRONG = {"gamma": 0.5, "bias": 0.2, "blur": 1.0, "noise": 0.1}  # stage 266's strong arm
GRID, EPS = 4, 1e-8


def blurrers(sigma, radius, size):
    """(N, size, size): the matrix that blurs one axis by a Gaussian of each row's SD, zero outside the box."""
    offsets = torch.arange(-radius, radius + 1, dtype=sigma.dtype, device=sigma.device)
    taps = torch.exp(-0.5 * (offsets / sigma.clamp_min(EPS).unsqueeze(1)) ** 2)
    taps = taps / taps.sum(1, keepdim=True)
    taps = torch.where((sigma > 1e-3).unsqueeze(1), taps, (offsets == 0).to(sigma.dtype).expand_as(taps))
    at = torch.arange(size, device=sigma.device)
    apart = at[None] - at[:, None] + radius
    return torch.where((apart >= 0) & (apart <= 2 * radius), taps[:, apart.clamp(0, 2 * radius)], 0)


def smooth(volumes, matrix):
    n, size = len(volumes), volumes.shape[-1]
    x = matrix @ volumes.reshape(n, size, size * size)
    x = matrix.unsqueeze(1) @ x.view(n, size, size, size)
    return x @ matrix.transpose(1, 2).unsqueeze(1)


def spread(values, m, count):
    mean = (values * m).sum((1, 2, 3), keepdim=True) / count
    return mean, (((values - mean) * m) ** 2).sum((1, 2, 3), keepdim=True).div(count).sqrt()


@torch.no_grad()
def look(scan, gamma, bias, blur, noise, generator):
    """(N, D, D, D) standardized scans, 0 outside the brain -> the same with another look, standardized again."""
    n, size, kind = len(scan), scan.shape[-1], {"dtype": scan.dtype, "device": scan.device}
    brain = scan != 0
    m = brain.to(scan.dtype)
    count = m.sum((1, 2, 3), keepdim=True).clamp_min(1)
    lo = torch.where(brain, scan, torch.inf).amin((1, 2, 3), keepdim=True)
    hi = torch.where(brain, scan, -torch.inf).amax((1, 2, 3), keepdim=True)
    u = ((scan - lo) / (hi - lo).clamp_min(EPS)).clamp(0, 1) * m
    if gamma:
        u = u ** torch.exp((torch.rand(n, generator=generator, **kind) * 2 - 1) * gamma).view(n, 1, 1, 1)
    if bias:
        field = torch.randn(n, 1, GRID, GRID, GRID, generator=generator, **kind) * bias
        u = u * torch.exp(F.interpolate(field, size=scan.shape[1:], mode="trilinear", align_corners=True)[:, 0])
    if blur:
        matrix = blurrers(torch.rand(n, generator=generator, **kind) * blur, max(1, math.ceil(3 * blur)), size)
        u = torch.where(brain, smooth(u * m, matrix) / smooth(m, matrix).clamp_min(EPS), u)
    if noise:
        u = u + torch.randn(scan.shape, generator=generator, **kind) * noise * spread(u, m, count)[1]
    mean, sd = spread(u, m, count)
    return (u - mean) / sd.clamp_min(EPS) * m


class Disturber:
    """x (N, 1, D, D, D), step -> a new tensor. All draws come from ``rng``: the look's torch generator is seeded from it at every call, so a run that is started again needs only its state."""

    def __init__(self, rng, steps, move=True, strength=None, chunk=32):
        self.rng, self.steps, self.move, self.strength, self.chunk = rng, steps, move, strength, chunk

    def ramp(self, step):
        return min(1.0, step / (move442.RAMP * self.steps))

    @torch.no_grad()
    def __call__(self, x, step):
        if x.shape[1] != 1:
            raise ValueError("the disturbances are for scans without a second channel")
        ramp = self.ramp(step)
        if self.move:
            x = move442.apply(x, move442.plan(len(x), ramp, x.shape[-1], self.rng))
        if self.strength:
            g = torch.Generator(device=x.device)
            g.manual_seed(int(self.rng.integers(2**62)))
            now = {k: v * ramp for k, v in self.strength.items()}
            x = torch.cat([look(part, generator=g, **now) for part in x[:, 0].split(self.chunk)]).unsqueeze(1)
        return x

    def line(self):
        said = []
        if self.move:
            said.append(f"head movement in {1 - move442.STILL:g} of the scans, nods or jumps, {move442.DEGREES:g} degrees and {move442.MM:g} mm")
        if self.strength:
            said.append("look " + ", ".join(f"{k} {v:g}" for k, v in self.strength.items()))
        return f"disturbances (stage 442), full after the first {move442.RAMP:g} of the steps: " + "; ".join(said)
