"""Stage 418, attempt L (rules: RULES_L.md): the loudest local-detail patterns of the very scan that a network sees, worked out on the card: RULES_LOCAL.md's seven maps (local418.seven), its averages, spreads and
cut, then one fixed matrix, all learned on the unmoved training scans. "plain": the loudest patterns of the scans as they are. No gradient, no random draw."""
import numpy as np
import torch
from scipy.ndimage._filters import _gaussian_kernel1d
from torch import nn

SIZES, NEAR, CUT = (.7, 1.4, 2.8), 2.5, 5.0


def tap(sigma, order):
    """scipy's gaussian_filter1d as the weights of a correlation."""
    return torch.tensor(_gaussian_kernel1d(sigma, order, int(4 * sigma + .5))[::-1].copy(), dtype=torch.float32)


def table(w, n, every=1):
    """(kept places, n): the filter along an axis of n voxels as a matrix, zero outside as scipy's mode constant. A plain product is many times faster on the card than a convolution with one channel."""
    out, r = torch.zeros(n, n), len(w) // 2
    for k, x in enumerate(w):
        i = torch.arange(max(0, r - k), min(n, n + r - k))
        out[i, i + k - r] = x
    return out[::every]


def along(x, m, axis):
    """x: (n, a, b, c)."""
    if axis == 0:
        return (m @ x.flatten(2)).view(len(x), len(m), *x.shape[2:])
    return m @ x if axis == 1 else x @ m.T


class Fly(nn.Module):
    def __init__(self, d):
        """d: what targets418.py saves for one scan type."""
        super().__init__()
        self.kind, self.shape = str(d["kind"]), tuple(int(s) for s in d["shape"])
        put = lambda k, x, t=torch.float32: self.register_buffer(k, torch.as_tensor(np.asarray(x)).to(t), persistent=False)
        for k in ("matrix", "middle", "mean", "sd"):   # patterns x numbers; the patterns' own mean; the numbers' mean and spread
            put(k, d[k])
        if self.kind == "plain":
            put("at", d["at"], torch.long)
            return
        mask = np.zeros(self.shape, bool)
        mask.ravel()[d["brain"]] = True
        corner = [(int(np.flatnonzero(mask.any(tuple(j for j in range(3) if j != i)))[0]) // 2 * 2, int(np.flatnonzero(mask.any(tuple(j for j in range(3) if j != i)))[-1]) + 1) for i in range(3)]   # even starts: the grid stays every second voxel
        self.box = tuple(slice(*c) for c in corner)
        cut = mask[self.box]
        put("inside", cut[None])
        for axis, n in enumerate(cut.shape):
            self.register_buffer(f"near{axis}", table(tap(NEAR, 0), n, 2), persistent=False)
            for s, size in enumerate(SIZES):
                for order in range(3):
                    self.register_buffer(f"w{axis}{s}{order}", table(tap(size, order), n), persistent=False)
        near = self.nearby(self.inside)
        self.register_buffer("keep", torch.as_tensor(cut[::2, ::2, ::2].ravel()), persistent=False)
        put("norm", near.flatten()[self.keep])
        put("average", d["average"]), put("spread", d["spread"])   # of the seven maps' numbers over the training people

    def nearby(self, x):
        for axis in range(3):
            x = along(x, getattr(self, f"near{axis}"), axis)
        return x

    def maps(self, v):
        """(n, 7 x kept voxels): the seven maps before scaling. v: (n, *shape)."""
        v = v[(slice(None), *self.box)] * self.inside
        out = []
        for s in range(len(SIZES)):
            w = lambda axis, order: getattr(self, f"w{axis}{s}{order}")
            a = [along(v, w(0, i), 0) for i in range(3)]
            still = along(a[0], w(1, 0), 1)
            slope = (along(along(a[1], w(1, 0), 1), w(2, 0), 2) ** 2 + along(along(a[0], w(1, 1), 1), w(2, 0), 2) ** 2 + along(still, w(2, 1), 2) ** 2).sqrt()
            blob = along(along(a[2], w(1, 0), 1) + along(a[0], w(1, 2), 1), w(2, 0), 2) + along(still, w(2, 2), 2)
            out += [slope, blob.abs()]
        return torch.cat([self.nearby(y * self.inside).flatten(1)[:, self.keep] / self.norm for y in (*out, v)], 1)

    @torch.no_grad()
    def forward(self, x, few=16):
        """x: (n, 1, *shape), what enters the network -> (n, numbers), at mean 0 and spread 1 over the unmoved training people."""
        with torch.autocast(x.device.type, enabled=False):
            out = []
            for part in x[:, 0].float().split(few):
                y = part.flatten(1)[:, self.at] if self.kind == "plain" else ((self.maps(part) - self.average) / self.spread).clamp(-CUT, CUT)
                out.append((y - self.middle) @ self.matrix)
            return (torch.cat(out) - self.mean) / self.sd
