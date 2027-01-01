"""Stage 477 (RULES.md), arm C: stage 418's three levels of detail (levels418.levels) of the very scans that a training step uses, worked out on the card, then one fixed matrix learned
on the unmoved training scans. As fly418.Fly does it for the local patterns; no gradient, no random draw. Both: 128 local patterns and 384 of the three levels, side by side."""
import fly418
import numpy as np
import torch
from torch import nn

SIGMAS, CUT, LOCAL = (1.0, 2.5), 5.0, 128


class Levels(nn.Module):
    def __init__(self, d):
        """d: what targets477.py saves for one scan type."""
        super().__init__()
        self.kind, self.shape = str(d["kind"]), tuple(int(s) for s in d["shape"])
        put = lambda k, x, t=torch.float32: self.register_buffer(k, torch.as_tensor(np.asarray(x)).to(t), persistent=False)
        for k in ("matrix", "middle", "mean", "sd", "average", "spread"):   # patterns; their own mean; the numbers' mean and spread; the levels' mean and spread
            put(k, d[k])
        mask = np.zeros(self.shape, bool)
        mask.ravel()[d["brain"]] = True
        ends = [np.flatnonzero(mask.any(tuple(j for j in range(3) if j != i))) for i in range(3)]
        self.box = tuple(slice(int(e[0]), int(e[-1]) + 1) for e in ends)
        put("inside", mask[self.box][None])
        put("at", np.flatnonzero(mask[self.box].ravel()), torch.long)
        for k in ("centre", "size"):   # each voxel's mean and spread over the training people
            full = np.zeros(self.shape, np.float32) + (k == "size")
            full.ravel()[d["brain"]] = d[k]
            put(k, full[self.box][None])
        for s, sigma in enumerate(SIGMAS):
            for axis, n in enumerate(mask[self.box].shape):
                self.register_buffer(f"w{s}{axis}", fly418.table(fly418.tap(sigma, 0), n), persistent=False)
            put(f"norm{s}", self.blur(self.inside, s).flatten()[self.at])

    def blur(self, x, s):
        for axis in range(3):
            x = fly418.along(x, getattr(self, f"w{s}{axis}"), axis)
        return x

    def maps(self, v):
        """(n, 3 x brain voxels): what is finer than 2 mm, between 2 and 5 mm, and coarser. v: (n, *shape)."""
        z = ((v[(slice(None), *self.box)] - self.centre) / self.size).clamp(-CUT, CUT) * self.inside
        g1, g2 = (self.blur(z, s).flatten(1)[:, self.at] / getattr(self, f"norm{s}") for s in range(2))
        z = z.flatten(1)[:, self.at]
        return torch.cat([z - g1, g1 - g2, g2], 1)

    @torch.no_grad()
    def forward(self, x, few=16):
        """x: (n, 1, *shape) -> (n, numbers), at mean 0 and spread 1 over the unmoved training people."""
        with torch.autocast(x.device.type, enabled=False):
            out = [((self.maps(part) - self.average) / self.spread - self.middle) @ self.matrix for part in x[:, 0].float().split(few)]
            return (torch.cat(out) - self.mean) / self.sd


class Both(nn.Module):
    """The first LOCAL of the local patterns, then all of the three levels'."""

    def __init__(self, local, levels):
        super().__init__()
        self.local, self.levels, self.shape = local, levels, local.shape
        self.kind = f"{LOCAL} {local.kind} + {levels.matrix.shape[1]} {levels.kind}"
        self.matrix = torch.empty(0, LOCAL + levels.matrix.shape[1])   # only its width is asked for
        if local.shape != levels.shape:
            raise SystemExit("REFUSED: two kinds of patterns of scans of other sizes")

    @torch.no_grad()
    def forward(self, x):
        return torch.cat([self.local(x)[:, :LOCAL], self.levels(x)], 1)


def of(path, cls):
    """The two scan types' patterns saved in a file."""
    with np.load(path) as d:
        return [cls({k[:-2]: d[k] for k in d.files if k.endswith(f"_{v}")}) for v in range(2)]


def pair(local, levels):
    return [Both(a, b) for a, b in zip(of(local, fly418.Fly), of(levels, Levels))]
