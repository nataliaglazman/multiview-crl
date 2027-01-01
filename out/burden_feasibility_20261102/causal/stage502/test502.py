"""Stage 502: unit tests on made-up numbers.   python test502.py cpu | card"""
import sys

import numpy as np

import free502 as F
import new495 as N

P = F.pairs476()
rng = np.random.default_rng(7)


def close(name, a, b, most):
    far = float(np.abs(np.asarray(a) - np.asarray(b)).max())
    print(f"{'ok  ' if far <= most else 'FAIL'} {name}: {far:.1e} (at most {most})", flush=True)
    return far <= most


def cpu():
    good = []
    # the study's own steps (P.choose, P.ask, N.turn_down) and mine give the same numbers
    s = rng.normal(size=(400 + 50, 30))
    raw = [(s @ rng.normal(size=(30, 700)) + 4 * rng.normal(size=(450, 700))).astype(np.float32) for _ in range(2)]
    both = [P.places(F.equal(x.copy(), 400, 1), 400) for x in raw]
    f, got = F.fit(both, 400), P.choose(both, 400)
    told, _ = P.ask(both, 400, got)
    loud = told[0][:400].std(0)
    for t in (0., .5, 1.25):
        a, b = N.turn_down(told, loud, t), F.said(f, t, "share")
        good.append(close(f"turned down by {t}, {b.shape[2]} numbers", a, b, 1e-6) if a.shape == b.shape else print("FAIL shapes", a.shape, b.shape))
    good.append(close("chance level is low and the real strength is not", [f["chance"] < .2, f["s"][0] > .5], [1, 1], 0))
    k = int((f["s"] > f["chance"]).sum())
    print("     shared made up: 30 patterns; above chance:", k, "; chance", round(float(f["chance"]), 3), "; strongest", round(float(f["s"][0]), 3))
    # equal spread: one map at a time as in stage 418, thirteen maps
    x = rng.normal(size=(60, 13 * 40)).astype(np.float32) * np.repeat(rng.uniform(.1, 5, 13), 40).astype(np.float32)
    good.append(close("equal spread, 13 maps", F.equal(x.copy(), 50, 13), N.scaled(x.copy(), 50), 0))
    # Figure 1's reader on a code that is the truth, and on noise
    u = rng.normal(size=(9000, 5))
    good.append(close("reader on the truth", F.straight(u @ np.linalg.qr(rng.normal(size=(5, 5)))[0], u), 1, .001))
    good.append(close("reader on noise", F.straight(rng.normal(size=(9000, 5)), u), 0, .01))
    # vectors: the agreement of the drawn pairs
    a, b = F.drawn(3)
    good.append(close("vectors agree as drawn", [np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(57)], F.RHO, .04))
    # pictures: scipy against torch
    import torch

    v = rng.normal(size=(3, 64, 64))
    f2 = np.random.default_rng(1).normal(size=(12, 3, 3))
    f2 -= f2.mean((1, 2), keepdims=True)
    f2 /= np.sqrt((f2**2).sum((1, 2), keepdims=True))

    def blur(y, sd):
        r = int(4 * sd + .5)
        g = torch.exp(-.5 * (torch.arange(-r, r + 1, dtype=torch.float64) / sd) ** 2)
        g = g / g.sum()
        return torch.nn.functional.conv2d(torch.nn.functional.conv2d(y, g.view(1, 1, -1, 1), padding=(r, 0)), g.view(1, 1, 1, -1), padding=(0, r))

    y, out = torch.as_tensor(v)[:, None], []
    norm = blur(torch.ones(1, 1, 64, 64, dtype=torch.float64), 2.5)
    for m in range(12):
        gap, sd = ((1, 0), (2, .7), (3, 1.4))[m // 4]
        r = torch.nn.functional.conv2d(blur(y, sd) if sd else y, torch.as_tensor(f2[m][::-1, ::-1].copy())[None, None], padding=gap, dilation=gap)
        out.append((blur(r.abs(), 2.5) / norm)[:, 0, ::2, ::2].flatten(1))
    out.append((blur(y, 2.5) / norm)[:, 0, ::2, ::2].flatten(1))
    good.append(close("pictures' numbers, scipy against torch", F.flat_maps(v), torch.cat(out, 1).numpy(), 1e-4))
    # the landscapes: recorded checksums, and training scenes differ from draw to draw
    x, own, look = F.drawings("disc05", 0)
    z, _, _ = F.drawings("disc05", 1)
    good.append(close("held-out scenes the same, training scenes new", [np.abs(x[F.PAIRS:] - z[F.PAIRS:]).max(), np.abs(x[:F.PAIRS] - z[:F.PAIRS]).max() > .1], [0, 1], 0))
    return good


def card():
    from recount502 import by_hand

    good, x = [], rng.normal(size=(2, 40, 44, 36)).astype(np.float32) + 3
    zz = np.stack(np.meshgrid(*(np.linspace(-1, 1, n) for n in x.shape[1:]), indexing="ij"))
    x *= (zz**2).sum(0) < .8
    brain = np.flatnonzero(x[0].ravel() != 0)
    a, maps = F.numbers(x, brain, "P1")
    good.append(close(f"present numbers, {maps} maps, as stage 495 makes them", a, N.numbers(x, brain), 1e-5))
    for v in ("S1", "S2", "P2"):
        a, _ = F.numbers(x, brain, v)
        good.append(close(f"numbers of {v}, card against scipy", a, np.stack([by_hand(y, brain, v) for y in x]), 1e-4))
        print("     gaps", F.sizes(v)[1].tolist(), "averaged over", F.sizes(v)[3].round(1).tolist())
    a, _ = F.numbers(x, brain, "V1")
    good.append(close("voxels", a, x.reshape(2, -1)[:, brain], 0))
    return good


if __name__ == "__main__":
    g = {"cpu": cpu, "card": card}[sys.argv[1]]()
    print(f"{sum(map(bool, g))} of {len(g)} pass")
    sys.exit(not all(g))
