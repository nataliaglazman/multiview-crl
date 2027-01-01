"""Stage 387: stage 332's scenes, with only some of the factors shared between a scene's two pictures. Rules: RULES.md; how: NOTES.md.

It stands in for `scenes332` inside train332.py. SHARED names what the two pictures share; the own parts of the other factors are drawn anew for the second picture, from a
stream of their own, and the graph is run forward again. Everything else (first picture, wobble, contrast, brightness, noise) is stage 332's, number for number.
"""
import functools

import numpy as np
import torch

import scenes332 as S
from scenes332 import FACTORS, FAINT, HELD_OUT, SETS, SIDE, compose, quarter  # noqa: F401  (train332.py uses them)

FOUR = {"disc05": ("hill", "house", "disc", "boat"), "stripes05": ("sun", "cloud", "stripes", "boat")}
SHARED = {"now": FACTORS}


def forward(own):
    """The factors that the graph makes of the own parts (the second half of scenes332.draw_factors)."""
    z = own.copy()
    for j, name in enumerate(FACTORS):
        weights = S.CAUSES.get(name, {})
        z[:, j] *= (1 - sum(w ** 2 for w in weights.values())) ** .5
        for cause, w in weights.items():
            z[:, j] += w * z[:, FACTORS.index(cause)]
    return z


def redraw(n, kind, seed, pool, shared):
    """numbers() with the second picture's own2, z2 and seen made from `shared` own parts and new ones."""
    own2, new = n["own"].copy(), [j for j, f in enumerate(FACTORS) if f not in shared]
    if new:
        fresh = np.random.default_rng([387, S.KINDS[kind], seed, pool]).uniform(-3 ** .5, 3 ** .5, own2.shape)
        own2[:, new] = fresh[:, new]
    z2 = forward(own2)
    seen = n["seen"].copy()
    seen[:, 1] += (z2 - n["z"]) / (1 + S.WOBBLE ** 2) ** .5   # exactly 0 for a factor whose own part and causes are shared
    return dict(n, own2=own2, z2=z2, seen=seen)


def parts(kind, seed, pool, count, shared, device="cpu", dtype=torch.float32):
    """scenes332.parts, with redraw() after the numbers."""
    rng = np.random.default_rng([332, S.KINDS[kind], seed, pool])
    n = redraw(S.numbers(rng, count), kind, seed, pool, shared)
    size = (count, 2, SIDE, SIDE)
    if torch.device(device).type == "cpu":
        noise = rng.standard_normal(size, dtype=np.float32)
    else:
        noise = torch.randn(size, device=device, generator=torch.Generator(device).manual_seed(int(rng.integers(2 ** 62))))
    give = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
    drawn = {look: give(n["seen"][:, l]) for l, look in enumerate(S.LOOKS)}
    out = {name: torch.stack([S.layer(drawn[look], look, name) for look in S.LOOKS], 1) for name in FAINT}
    return dict(out, **n, noise=give(noise), objects=torch.stack([S.objects(drawn[look], look) for look in S.LOOKS], 1))


def scenes(kind, seed, pool, count, strength=None, device="cpu", dtype=torch.float32):
    p = parts(kind, seed, pool, count, SHARED["now"], device, dtype)
    return dict(pictures=compose(p, strength), z=p["z"], own=p["own"])


@functools.lru_cache(4)
def held_out_parts(shared):
    return parts("held-out", 0, 0, HELD_OUT, shared, dtype=torch.float64)


def held_out(name, shared=None):
    p = held_out_parts(shared or SHARED["now"])
    whole = torch.round(compose(p, SETS[name]) * 1e4)
    made = S.hashlib.sha256(whole.to(torch.int32).numpy().astype("<i4").tobytes() + np.round(p["own"] * 1e6).astype("<i4").tobytes())
    return dict(pictures=(whole / 1e4).to(torch.float32), z=p["z"], own=p["own"], own2=p["own2"], sha=made.hexdigest()[:16])
