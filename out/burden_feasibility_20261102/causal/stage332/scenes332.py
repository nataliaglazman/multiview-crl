"""Stage 332: small drawn landscapes in two looks, with eight known factors. Two of them can be dimmed and nothing else changes. Rules: NOTES.md.

    scenes(kind, seed, pool, count, strength)   the pictures (count, 2 looks, 64, 64), the factors and their own parts
    python scenes332.py check                   the checksums of the held-out scenes of every set, against the recorded ones

Every random number comes from a stream with a name (kind, seed, pool), so the same scenes, looks and noise come back at every strength.
"""
import functools
import hashlib
import sys

import numpy as np
import torch

SIDE = 64
LOOKS = ("painted", "ink")
FACTORS = ("hill", "sun", "house", "tree", "cloud", "boat", "disc", "stripes")   # causes come before their effects
FAINT = ("disc", "stripes")
CAUSES = {"house": {"hill": .6}, "tree": {"hill": .5, "sun": .5}, "cloud": {"sun": .6}, "disc": {"house": .6}, "stripes": {"cloud": .6}}
STRENGTHS = (1., .2, .1, .05, .02)
SETS = {"full": {}, **{f"{name}{round(100 * s):02d}": {name: s} for name in FAINT for s in STRENGTHS[1:]}}   # disc20 ... stripes02

# At full strength. Chosen so that one SD of the disc or of the stripes changes a picture by the same total amount in either look (test_equal_amounts).
CONTRAST = {("painted", "disc"): -.406, ("painted", "stripes"): -.2135, ("ink", "disc"): .2304, ("ink", "stripes"): .1216}
GAIN, SHIFT, NOISE = .15, .08, .005   # per picture: contrast 1 +- GAIN, brightness +- SHIFT; per pixel: the SD of the noise
WOBBLE = .3   # every factor is drawn with an error of its own in each look: SD .3 of the factor's. The two looks then correlate .92 on it.
KINDS = {"train": 0, "held-out": 1, "calibrate": 2, "example": 3}
HELD_OUT = 1000

PAPER = {"painted": .92, "ink": .10}
INK = .80   # the grey of the outlines
SHORE = 48.
PERIOD = 8.   # pixels from stripe to stripe
# The pixels that an object can reach at all (columns from, to; rows from, to). Nothing is drawn outside its box.
BOX = {"sun": (2, 16, 0, 25), "cloud": (12, 56, 1, 13), "hill": (0, 64, 22, 52), "water": (0, 64, 45, 64), "tree": (27, 40, 24, 52),
       "house": (34, 58, 26, 52), "boat": (7, 57, 47, 63), "disc": (38, 62, 8, 32), "stripes": (0, 64, 0, 64)}


def draw_factors(rng, count):
    """Own parts drawn evenly (mean 0, SD 1) and the factors that the graph makes of them (SD 1 too)."""
    own = rng.uniform(-3 ** .5, 3 ** .5, (count, len(FACTORS)))
    z = own.copy()
    for j, name in enumerate(FACTORS):
        weights = CAUSES.get(name, {})
        z[:, j] *= (1 - sum(w ** 2 for w in weights.values())) ** .5
        for cause, w in weights.items():
            z[:, j] += w * z[:, FACTORS.index(cause)]
    return z, own


def numbers(rng, count):
    """Everything about the scenes but the pixels: the factors, how each look draws them (seen), and each picture's contrast and brightness."""
    z, own = draw_factors(rng, count)
    gain, shift = rng.uniform(1 - GAIN, 1 + GAIN, (count, 2)), rng.uniform(-SHIFT, SHIFT, (count, 2))
    seen = (z[:, None] + WOBBLE * rng.uniform(-3 ** .5, 3 ** .5, (count, 2, len(FACTORS)))) / (1 + WOBBLE ** 2) ** .5   # SD 1 again
    return dict(z=z, own=own, seen=seen, gain=gain, shift=shift)


def soft(inside):
    """1 inside a shape, 0 outside, with an edge about one pixel wide. `inside`: pixels from the edge, positive inside."""
    return torch.sigmoid(inside / .35)


def line(inside):
    """A line about one and a half pixels wide along the edge."""
    return torch.exp(-inside ** 2 / .72)


def ellipse(dx, dy, a, b):
    """About how far a pixel lies inside an ellipse with half axes a and b (the small numbers keep its very centre inside)."""
    rho, slope = ((dx / a) ** 2 + (dy / b) ** 2).sqrt(), ((dx / a ** 2) ** 2 + (dy / b ** 2) ** 2).sqrt()
    return (1 - rho) * (rho + 1e-6) / (slope + 1e-6 / b)


def least(*distances):
    return functools.reduce(torch.minimum, distances)


def reach(z, name):
    """The pixels of an object's box (x to the right, y downwards) and its factor as drawn, ready to be combined."""
    at = torch.arange(SIDE, dtype=z.dtype, device=z.device) + .5
    x0, x1, y0, y1 = BOX[name]
    return at[x0:x1].reshape(1, 1, -1), at[y0:y1].reshape(1, -1, 1), None if name == "water" else z[:, FACTORS.index(name)].reshape(-1, 1, 1)


def shapes(z):
    """The clear objects from back to front: (name, how far each pixel of its box lies inside, its grey in the painted look)."""
    x, y, v = reach(z, "sun")
    yield "sun", 4 - ((x - 9) ** 2 + (y - 12 - 2.3 * v) ** 2).sqrt(), .60
    x, y, v = reach(z, "cloud")
    yield "cloud", ellipse(x - 34 - 3.8 * v, y - 6.5, 7., 2.6), .66
    x, y, v = reach(z, "hill")
    height, bump = 15 + 2.9 * v, torch.exp(-((x - 20) / 13) ** 2)
    slope = height * bump * 2 * (x - 20) / 169
    yield "hill", least((y - SHORE + height * bump) / (1 + slope ** 2).sqrt(), SHORE - y), .62
    x, y, _ = reach(z, "water")
    yield "water", (y - SHORE).expand(len(z), y.shape[1], x.shape[2]), .78
    x, y, v = reach(z, "tree")
    crown = SHORE - 10 - 1.6 * v
    yield "tree", least(.8 - (x - 33).abs(), y - crown, SHORE - y), .30
    yield "tree", ellipse(x - 33, y - crown, 3.2, 4.5), .36
    x, y, v = reach(z, "house")
    half, off = 5 + .85 * v, (x - 46).abs()   # half the width of the house; its height goes with it
    eaves, rise, wide = SHORE - 1.6 * half, .8 * half, half + 1
    yield "house", least(half - off, y - eaves, SHORE - y), .34
    yield "house", least((wide * rise - off * rise - (eaves - y) * wide) / (rise ** 2 + wide ** 2).sqrt(), eaves - y, wide - off), .18
    x, y, v = reach(z, "boat")
    x = x - 32 - 7.5 * v
    yield "boat", least(y - 56, 59 - y, (4.5 - x.abs() - .5 * (y - 56)) / 1.118), .25
    yield "boat", least(x + .3, 55.5 - y, (y - 50.5 - 1.25 * x) / 1.6, y - 50.5, 3.8 - x), .50


def objects(z, look):
    """The six clear factors: filled shapes on light paper, or outlines on dark paper. What lies in front hides what lies behind."""
    canvas = torch.full((len(z), SIDE, SIDE), PAPER[look], dtype=z.dtype, device=z.device)
    for name, inside, grey in shapes(z):
        x0, x1, y0, y1 = BOX[name]
        block, filled = canvas[:, y0:y1, x0:x1], soft(inside)
        block = block * (1 - filled) + (grey if look == "painted" else PAPER["ink"]) * filled
        if look == "ink":
            drawn = line(inside)
            block = block * (1 - drawn) + INK * drawn
        canvas[:, y0:y1, x0:x1] = block
    return canvas


def layer(z, look, name):
    """The disc or the stripes at full strength: what they add to the picture. Filled, or the outline only."""
    x, y, v = reach(z, name)
    if name == "disc":
        inside = 5 + .9 * v - ((x - 50) ** 2 + (y - 20) ** 2).sqrt()
    else:
        inside = (3.2 + .6 * v) / 2 - (torch.remainder((x + y) / 2 ** .5, PERIOD) - PERIOD / 2).abs()
    x0, x1, y0, y1 = BOX[name]
    out = torch.zeros((len(z), SIDE, SIDE), dtype=z.dtype, device=z.device)
    out[:, y0:y1, x0:x1] = CONTRAST[look, name] * (soft(inside) if look == "painted" else line(inside))
    return out


def parts(kind, seed, pool, count, device="cpu", dtype=torch.float32):
    """Everything a set of scenes is made of, before the two faint layers are weighted. seen: the factors as each look draws them."""
    rng = np.random.default_rng([332, KINDS[kind], seed, pool])
    n = numbers(rng, count)
    size = (count, 2, SIDE, SIDE)
    if torch.device(device).type == "cpu":
        noise = rng.standard_normal(size, dtype=np.float32)
    else:   # drawn on the graphics card itself, which is much faster; still from the same named stream
        noise = torch.randn(size, device=device, generator=torch.Generator(device).manual_seed(int(rng.integers(2 ** 62))))
    give = lambda a: torch.as_tensor(a, dtype=dtype, device=device)
    drawn = {look: give(n["seen"][:, l]) for l, look in enumerate(LOOKS)}
    out = {name: torch.stack([layer(drawn[look], look, name) for look in LOOKS], 1) for name in FAINT}
    return dict(out, **n, noise=give(noise), objects=torch.stack([objects(drawn[look], look) for look in LOOKS], 1))


def compose(p, strength=None):
    """The pictures. strength: how strongly a faint factor is drawn, for example {"disc": .1}; 1 for a factor that is not named."""
    strength = strength or {}
    assert not set(strength) - set(FAINT), strength
    give = lambda a: torch.as_tensor(a, dtype=p["noise"].dtype, device=p["noise"].device)[..., None, None]
    drawn = p["objects"] + sum(strength.get(name, 1.) * p[name] for name in FAINT)
    return give(p["gain"]) * drawn + give(p["shift"]) + NOISE * p["noise"]


def scenes(kind, seed, pool, count, strength=None, device="cpu", dtype=torch.float32):
    p = parts(kind, seed, pool, count, device, dtype)
    return dict(pictures=compose(p, strength), z=p["z"], own=p["own"])


@functools.lru_cache(1)
def held_out_parts():
    return parts("held-out", 0, 0, HELD_OUT, dtype=torch.float64)


def held_out(name):
    """The 1,000 scenes of a set that no network is trained on. Drawn in double precision and rounded, so that every machine makes the same ones."""
    p = held_out_parts()
    whole = torch.round(compose(p, SETS[name]) * 1e4)
    made = hashlib.sha256(whole.to(torch.int32).numpy().astype("<i4").tobytes() + np.round(p["own"] * 1e6).astype("<i4").tobytes())
    return dict(pictures=(whole / 1e4).to(torch.float32), z=p["z"], own=p["own"], sha=made.hexdigest()[:16])


def quarter(pictures):
    """Only the upper right quarter, which holds the disc. The rest is blank."""
    out = torch.zeros_like(pictures)
    out[..., :SIDE // 2, SIDE // 2:] = pictures[..., :SIDE // 2, SIDE // 2:]
    return out


# The checksums of the held-out scenes. The Mac (ARM) and the lab PC (Intel) both gave these on 24 Dec 2026.
RECORDED = {"full": "3e0f8afde92a617d", "disc20": "19c8318de8858fa1", "disc10": "bdcfd6b103ee76a9", "disc05": "b1ab391f89e03875", "disc02": "164ca834cc8c9d7d",
            "stripes20": "64ce6a593df59b2d", "stripes10": "e13107dfb453bf00", "stripes05": "603c757c7a2ac53c", "stripes02": "86be0e1c07e17298"}

if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    found = {name: held_out(name)["sha"] for name in SETS}
    for name, sha in found.items():
        print(f"{name:10s} {sha} {'as recorded' if RECORDED.get(name) == sha else 'NOT as recorded'}")
    sys.exit(found != RECORDED)
