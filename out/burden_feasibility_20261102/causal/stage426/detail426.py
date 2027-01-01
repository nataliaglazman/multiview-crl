"""Stage 426, arm T (rules: RULES.md): a parcel's loudest fine-detail patterns, of the very picture a network is shown. Stage 418's seven maps (fly418.py) in mm on 1 mm voxels: size of the gradient and of the blob filter at
1.4, 2.8 and 5.6 mm, and the picture itself, averaged over 5 mm, a place every 4 mm. Only places 6 mm or more from a neighbouring parcel count, because the cut looks like an edge there. No gradient.
`make`: averages, spreads and patterns from 8 random moves of each training person. The file holds no person's values."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from fly418 import along, table, tap
from torch import nn

SIZES, NEAR, EVERY, CUT, LOW, KINDS = (1.4, 2.8, 5.6), 5.0, 4, 5.0, 5, 7
MOVES, POOL, MOST, LEAST, PEOPLE = 8, 64, 16, 8, .5
FEW, SAME = 20, .99  # gate G5: training scans compared with scipy's filters, and the lowest r


class Detail(nn.Module):
    def __init__(self, clear, d=None):
        """clear: the places that count, (n, n, n); d: what `make` saves for one scan type."""
        super().__init__()
        n = len(clear)
        put = lambda k, x: self.register_buffer(k, torch.as_tensor(np.asarray(x)).float(), persistent=False)
        put("clear", clear[None])
        put("near", table(tap(NEAR, 0), n, EVERY))
        for s, size in enumerate(SIZES):
            for order in range(3):
                put(f"w{s}{order}", table(tap(size, order), n))
        self.register_buffer("keep", torch.as_tensor(clear[::EVERY, ::EVERY, ::EVERY].ravel().copy()), persistent=False)
        self.register_buffer("norm", self.nearby(self.clear).flatten()[self.keep], persistent=False)
        for k, x in (d or {}).items():  # average, spread; middle, matrix; mean, sd
            put(k, x)

    def nearby(self, x):
        for axis in range(3):
            x = along(x, self.near, axis)
        return x

    def maps(self, v):
        """(n, 7 x places): the seven maps before scaling. v: (n, 96, 96, 96)."""
        out = []
        for s in range(len(SIZES)):
            w = [getattr(self, f"w{s}{order}") for order in range(3)]
            a = [along(v, w[i], 0) for i in range(3)]
            still = along(a[0], w[0], 1)
            slope = (along(along(a[1], w[0], 1), w[0], 2) ** 2 + along(along(a[0], w[1], 1), w[0], 2) ** 2 + along(still, w[1], 2) ** 2).sqrt()
            out += [slope, (along(along(a[2], w[0], 1) + along(a[0], w[2], 1), w[0], 2) + along(still, w[2], 2)).abs()]
        return torch.cat([self.nearby(y * self.clear).flatten(1)[:, self.keep] / self.norm for y in (*out, v)], 1)

    def scaled(self, v):
        return ((self.maps(v) - self.average) / self.spread).clamp(-CUT, CUT)

    @torch.no_grad()
    def forward(self, x, few=16):
        """x: (n, 1, 96, 96, 96), what enters the network -> (n, patterns)."""
        with torch.autocast(x.device.type, enabled=False):
            return (torch.cat([(self.scaled(part) - self.middle) @ self.matrix for part in x[:, 0].float().split(few)]) - self.mean) / self.sd


def shares(z):
    """z: people x moves x numbers -> variance between people, corrected for what is left of the moves, over the variance of single moved scans (stage 418's build26b.py)."""
    within = z.var(1, ddof=1).mean(0)
    return (z.mean(1).var(0, ddof=1) - within / z.shape[1]) / z.reshape(-1, z.shape[2]).var(0)


def slow(v, clear):
    """The seven maps of one scan by scipy, as stage 418's local418.py makes them."""
    from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude, gaussian_laplace

    grid = np.zeros(clear.shape, bool)
    grid[::EVERY, ::EVERY, ::EVERY] = True
    keep, norm = grid & clear, gaussian_filter(clear.astype(np.float32), NEAR, mode="constant")
    maps = [np.abs(f(v, s, mode="constant")) for s in SIZES for f in (gaussian_gradient_magnitude, gaussian_laplace)]
    return np.concatenate([gaussian_filter(np.where(clear, y, 0), NEAR, mode="constant")[keep] / norm[keep] for y in (*maps, v)])


def make(train, clear, jitter, shift, degrees, device, out, size=16):
    """train: the parcel's training scans (window330's bank). Returns what is reported; writes the file only if it may be used."""
    n, fixed, note = len(train), {}, {}
    empty = Detail(clear).to(device)

    def moved(v, move):
        """Every training scan of one type under random move number `move`: the training's own mover, a stream of its own."""
        rng = np.random.default_rng([426, v, move])
        for i in range(0, n, size):
            rows = np.arange(i, min(n, i + size))
            yield rows, jitter(train.images(rows, device).chunk(2)[v], shift, degrees, rng)[:, 0]

    with torch.no_grad():
        for v, view in enumerate(("T1", "FLAIR")):
            first = second = 0
            for m in range(MOVES):
                for _, x in moved(v, m):
                    y = empty.maps(x).double()
                    first, second = first + y.sum(0), second + (y**2).sum(0)
            average = first / (n * MOVES)
            sd = (second / (n * MOVES) - average**2).clamp(min=0).sqrt().cpu().numpy()
            sd = np.concatenate([np.maximum(q, np.percentile(q, LOW)) for q in np.split(sd, KINDS)])
            here = {"average": average.cpu().numpy(), "spread": sd}
            fly = Detail(clear, here).to(device)
            person = torch.zeros(n, len(sd), dtype=torch.float64)
            for m in range(MOVES):
                for rows, x in moved(v, m):
                    person[rows] += fly.scaled(x).double().cpu() / MOVES
            middle = person.mean(0)
            lam, u = torch.linalg.eigh((person - middle) @ (person - middle).T)
            k = min(POOL, n - 1)
            lam, u = lam.flip(0)[:k], u.flip(1)[:, :k]
            patterns = ((person - middle).T @ (u / lam.sqrt())).numpy()
            on_card, z = torch.as_tensor(patterns, device=device).float(), np.zeros((n, MOVES, k))
            for m in range(MOVES):
                for rows, x in moved(v, m):
                    z[rows, m] = ((fly.scaled(x) - middle.to(device).float()) @ on_card).cpu().numpy()
            share = shares(z)
            use = np.flatnonzero(share >= PEOPLE)[:MOST]  # the loudest first
            one = z[:, :, use].reshape(-1, len(use))
            here |= {"middle": middle.numpy(), "matrix": patterns[:, use], "mean": one.mean(0), "sd": one.std(0)}
            note[view] = {"places": int(empty.keep.sum()), "patterns": len(use), "of the 64 loudest, people at least half": int((share >= PEOPLE).sum()), "people's share": np.round(share[use], 3).tolist(), "rank by loudness": (use + 1).tolist(),
                          "person variance in the 64 loudest": round(float(lam.sum() / ((person - middle) ** 2).sum()), 3), "in those used": round(float(lam[use].sum() / ((person - middle) ** 2).sum()), 3)}
            if len(use) < LEAST:
                note["refused"] = f"{view} has {len(use)} patterns, {LEAST} needed"
                return note
            rows = np.unique(np.linspace(0, n - 1, FEW).astype(int))
            x = train.images(rows, device).chunk(2)[v]
            mine = Detail(clear, here).to(device)(x).cpu().numpy()
            by_hand = (np.clip((np.stack([slow(y, clear) for y in x[:, 0].cpu().numpy()]) - here["average"]) / sd, -CUT, CUT) - here["middle"]) @ here["matrix"]
            r = [float(np.corrcoef(a, b)[0, 1]) for a, b in zip(mine.T, by_hand.T)]
            note[view]["lowest r with scipy"] = min(r)
            if not min(r) >= SAME:
                note["refused"] = f"{view}: the card's numbers are not scipy's, r {min(r):.4f}"
                return note
            fixed |= {f"{key}_{v}": np.asarray(value, np.float32) for key, value in here.items()}
    part = Path(f"{out}.{os.getpid()}.npz")
    np.savez(part, note=json.dumps(note), clear=clear, **fixed)
    os.replace(part, out)
    return note


def load(path):
    with np.load(path) as d:
        task = [Detail(d["clear"], {k: d[f"{k}_{v}"] for k in ("average", "spread", "middle", "matrix", "mean", "sd")}) for v in range(2)]
    return task, hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
