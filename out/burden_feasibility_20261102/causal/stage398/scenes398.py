"""Stage 398: stage 332's scenes with the quiet patterns of the pictures turned up. Stands in for `scenes332` inside train332.py (T.S = this module).

One set of patterns a look and a set of scenes, learned without labels on 10,000 scenes that no run trains on and nobody is tested on (kind "calibrate", seed 398, pools 0 to 4).
changed picture = scale * V diag((l + FLOOR l_1)^-EXPONENT) V' (picture - mean). 10,000 scenes for 4,096 pixels: nothing lies outside the patterns.
"""
import functools

import numpy as np
import torch

import scenes332 as S
from scenes332 import FACTORS, FAINT, HELD_OUT, SETS, SIDE, held_out_parts, quarter  # noqa: F401  (train332.py and read332.py use them)

FLOOR, EXPONENT, BACK = .001, .5, False   # BACK: put the mean picture back (only for the check with the exponent 0)
NAME = {"now": None}                      # the set, because train332.scenes hands over a strength and not a name


@functools.lru_cache(4)
def learned(name, floor, exponent):
    x = torch.cat([S.scenes("calibrate", 398, pool, 2000, S.SETS[name], dtype=torch.float64)["pictures"] for pool in range(5)]).flatten(2)   # scene x look x pixel
    out = []
    for l in range(2):
        m = x[:, l].mean(0)
        y = x[:, l] - m
        lam, v = torch.linalg.eigh(y.T @ y / len(y))
        lam = lam.clamp_min(0)
        w, w0 = (lam + floor * lam[-1]) ** -exponent, float((floor * lam[-1]) ** -exponent)
        out.append(dict(mean=m, scale=float((lam.sum() / (lam * w ** 2).sum()) ** .5), outside=w0, matrix=w0 * torch.eye(len(m), dtype=torch.float64) + (v * (w - w0)) @ v.T, variances=lam.flip(0), weights=w.flip(0)))
    return out


@functools.lru_cache(8)
def on(name, floor, exponent, device):
    return [(f["mean"].to(device), f["scale"] * f["matrix"].to(device)) for f in learned(name, floor, exponent)]


def linear(name, pictures, mean=True):
    """scene x look x 64 x 64 -> the same shape and type. mean=False: for images of a factor, which have no mean to take out."""
    x = pictures.flatten(2).double()
    out = torch.stack([(x[:, l] - (m if mean else 0)) @ w + (m if BACK else 0) for l, (m, w) in enumerate(on(name, FLOOR, EXPONENT, str(pictures.device)))], 1)
    return out.reshape(pictures.shape).to(pictures.dtype)


def scenes(kind, seed, pool, count, strength=None, device="cpu", dtype=torch.float32):
    name = NAME["now"]
    assert S.SETS[name] == (strength or {}), (name, strength)
    p = S.scenes(kind, seed, pool, count, strength, device, dtype)
    return dict(p, pictures=linear(name, p["pictures"]))


def held_out(name):
    p = S.held_out(name)
    assert p["sha"] == S.RECORDED[name]
    return dict(p, pictures=linear(name, p["pictures"]))
