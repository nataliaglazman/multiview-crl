"""Stage 476 (RULES.md): numbers of a scan that the T1-FLAIR pairs choose. The maths, and the versions that run on the card. No label is used anywhere.
x: (people, numbers) of one scan type, at equal spread over the training people and cut, the n training people first."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import fly418 as Y

ALPHAS, FOLDS, KEEP, MOST = np.logspace(-3, 2, 21), 5, .99, 512
CUT, SPACING = 5.0, ((1, None), (2, .7), (3, 1.4))   # random418's: voxels between a filter's weights, blur before it


# --- the pairs choose --------------------------------------------------------------------------------------------------


def places(x, n):
    """Everybody's place on all patterns of the training people. A straight line fitted on people sees their numbers only through products, so nothing is lost.
    turn: numbers -> places is (x - middle) @ (x[:n] - middle).T @ turn."""
    middle, g = x[:n].mean(0, dtype=np.float64), np.zeros((len(x), n))
    for i in range(0, x.shape[1], 32768):
        y = x[:, i:i + 32768] - middle[i:i + 32768]
        g += y @ y[:n].T
    lam, u = np.linalg.eigh(g[:n])
    on = lam > 1e-9 * lam[-1]
    lam, u = lam[on][::-1], u[:, on][:, ::-1]
    return dict(z=g @ (u / np.sqrt(lam)), size=lam / n, turn=u / np.sqrt(lam), middle=middle)


def cov(a, b):
    return (a - a.mean(0)).T @ (b - b.mean(0)) / len(a)


class Pairs:
    """Pairs of directions that agree best in `rows`; alpha: how strongly the search is held back, in units of the mean size of a pattern."""

    def __init__(self, both, rows):
        z = [b["z"][rows] for b in both]
        self.unit = [float(b["size"].mean()) for b in both]
        eig = [np.linalg.eigh(cov(a, a)) for a in z]
        on = [e > 1e-9 * e[-1] for e, _ in eig]
        self.e, self.q = [e[k] for (e, _), k in zip(eig, on)], [q[:, k] for (_, q), k in zip(eig, on)]
        self.c = self.q[0].T @ cov(*z) @ self.q[1]

    def at(self, alpha):
        """Through the symmetric product, not numpy's svd: MKL's gives up on some of these matrices. Pairs that agree less than a millionth as much as the first are left out."""
        less = [(e + alpha * m) ** -.5 for e, m in zip(self.e, self.unit)]
        m = less[0][:, None] * self.c * less[1]
        e, u = np.linalg.eigh(m @ m.T)
        r = np.sqrt(np.maximum(e, 0))[::-1]
        on = r > 1e-6 * r[0]
        u, r = u[:, ::-1][:, on], r[on]
        return self.q[0] @ (less[0][:, None] * u), self.q[1] @ (less[1][:, None] * (m.T @ u / r))


def alike(a, b):
    """Correlation of each column of a with the same column of b."""
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a**2).sum(0) * (b**2).sum(0) + 1e-300)


def falling(r):
    """The closest numbers that never rise (pool adjacent violators), not below 0."""
    tops, sizes = [], []
    for x in r:
        tops.append(float(x)), sizes.append(1)
        while len(tops) > 1 and tops[-1] > tops[-2]:
            x, k = tops.pop(), sizes.pop()
            tops[-1] = (tops[-1] * sizes[-1] + x * k) / (sizes[-1] + k)
            sizes[-1] += k
    return np.maximum(np.repeat(tops, sizes), 0)


def choose(both, n, others=None, say=lambda *_: None):
    """Penalty and strengths from people left out: five folds of the training people, or `others` (rows), who were never seen by the network that made the numbers."""
    if others is None:
        parts = np.array_split(np.random.default_rng(476).permutation(n), FOLDS)
        runs = [(Pairs(both, np.setdiff1d(np.arange(n), o)), o) for o in parts]
    else:
        runs = [(Pairs(both, np.arange(n)), others)]
    r = []
    for alpha in ALPHAS:
        each = []
        for pairs, o in runs:
            a = pairs.at(alpha)
            each.append(alike(*(b["z"][o] @ w for b, w in zip(both, a))))
        k = min(map(len, each))
        r.append(np.mean([x[:k] for x in each], 0))
        say(f"held back {alpha:8.3f}: shared in people left out {float((np.maximum(r[-1], 0) ** 2).sum()):.1f}")
    count = [float((np.maximum(x, 0) ** 2).sum()) for x in r]
    best = int(np.argmax(count))
    return dict(alpha=float(ALPHAS[best]), edge="high" if best == len(ALPHAS) - 1 else "low" if best == 0 else "", count=count, strength=falling(r[best]))


def ask(both, n, chosen):
    """What each code would have to say, for everybody: [T1's, FLAIR's] numbers, and what turns places into them. Mean spread 1 over the training people."""
    s = chosen["strength"]
    share = np.cumsum(s**2) / (s**2).sum()
    k = min(int(np.searchsorted(share, KEEP) + 1), MOST, int((s > 0).sum()))
    s, turn = s[:k] / np.sqrt((s[:k] ** 2).mean()), []
    for b, w in zip(both, Pairs(both, np.arange(n)).at(chosen["alpha"])):
        w = w[:, :k]
        turn.append(w / (b["z"][:n] @ w).std(0) * s)
    return [b["z"] @ w for b, w in zip(both, turn)], turn


def matrix(x, n, b, turn):
    """(numbers, k): from one scan's numbers straight to what is asked for."""
    w, y = b["turn"] @ turn, np.empty((x.shape[1], turn.shape[1]), np.float32)
    for i in range(0, x.shape[1], 32768):
        y[i:i + 32768] = (x[:n, i:i + 32768] - b["middle"][i:i + 32768]).T @ w
    return y


# --- on the card: the numbers of the very scan that a network is shown ---------------------------------------------------


class Asked(nn.Module):
    """Buffers only: nothing here is trained or saved with the network."""

    def __init__(self, d):
        super().__init__()
        self.kind, self.shape = str(d["kind"]), tuple(int(s) for s in d["shape"])
        for k in ("matrix", "middle", "average", "spread"):
            self.put(k, d[k])

    def put(self, name, x, t=torch.float32):
        self.register_buffer(name, torch.as_tensor(np.asarray(x)).to(t), persistent=False)

    @torch.no_grad()
    def forward(self, x, few=16):
        """x: (people, 1, *shape), what enters the network."""
        with torch.autocast(x.device.type, enabled=False):
            return torch.cat([((((self.numbers(part) - self.average) / self.spread).clamp(-CUT, CUT)) - self.middle) @ self.matrix for part in x.float().split(few)])


def spaced(v, w, step):
    """F.conv3d(v[:, None], w, padding=step, dilation=step), v: (people, a, b, c), w: (k, 1, 3, 3, 3). The card is ten times slower with gaps between a filter's weights, so the scan is cut into step^3
    interleaved smaller scans, on which the filter has no gaps."""
    if step == 1:
        return F.conv3d(v[:, None], w, padding=1)
    n, size, k = len(v), v.shape[1:], len(w)
    a, b, c = (-(-q // step) for q in size)
    x = F.pad(v, (0, c * step - size[2], 0, b * step - size[1], 0, a * step - size[0])).view(n, a, step, b, step, c, step)
    y = F.conv3d(x.permute(0, 2, 4, 6, 1, 3, 5).reshape(n * step**3, 1, a, b, c), w, padding=1)
    y = y.view(n, step, step, step, k, a, b, c).permute(0, 4, 5, 1, 6, 2, 7, 3).reshape(n, k, a * step, b * step, c * step)
    return y[:, :, :size[0], :size[1], :size[2]]


class Random(Asked):
    """random418.maps: twelve random filters, sign dropped, averaged nearby, and the brightness, at every second voxel of the brain."""

    def __init__(self, d):
        super().__init__(d)
        mask = np.zeros(self.shape, bool)
        mask.ravel()[d["brain"]] = True
        self.box = []
        for i, size in enumerate(self.shape):   # 4 voxels round the brain: the widest filter reaches 3; even starts keep the grid
            on = np.flatnonzero(mask.any(tuple(j for j in range(3) if j != i)))
            self.box.append(slice(max(0, on[0] - 4) // 2 * 2, min(size, on[-1] + 5)))
        self.box = tuple(self.box)
        cut = mask[self.box]
        self.put("inside", cut[None])
        self.put("keep", cut[::2, ::2, ::2].ravel(), torch.bool)
        for axis, size in enumerate(cut.shape):
            self.register_buffer(f"near{axis}", Y.table(Y.tap(Y.NEAR, 0), size, 2), persistent=False)
            for s, (_, blur) in enumerate(SPACING):
                if blur:
                    self.register_buffer(f"blur{s}{axis}", Y.table(Y.tap(blur, 0), size), persistent=False)
        self.put("filters", np.ascontiguousarray(np.asarray(d["filters"])[:, None, ::-1, ::-1, ::-1]))   # scipy's convolve turns the filter round, torch's does not
        self.put("norm", self.through(self.inside, "near").flatten()[self.keep].numpy())

    def through(self, x, name):
        for axis in range(3):
            x = Y.along(x, getattr(self, f"{name}{axis}"), axis)
        return x

    def nearby(self, y):
        return self.through(y * self.inside, "near").flatten(1)[:, self.keep] / self.norm

    def numbers(self, x):
        v, out = x[:, 0][(slice(None), *self.box)] * self.inside, []
        for s, (step, blur) in enumerate(SPACING):
            y = spaced(self.through(v, f"blur{s}") if blur else v, self.filters[4 * s:4 * s + 4], step).abs()
            out += [self.nearby(y[:, m]) for m in range(4)]
        return torch.cat([*out, self.nearby(v)], 1)


class Inner(Asked):
    """The first network's 8 mm layer (its first two convolutions), averaged in the 256 boxes."""

    def __init__(self, d):
        super().__init__(d)
        for k in ("w0", "b0", "w1", "b1", "share"):
            self.put(k, d[k])

    def numbers(self, x):
        for i in range(2):
            x = F.gelu(F.conv3d(x, getattr(self, f"w{i}"), getattr(self, f"b{i}"), stride=2, padding=1))
        return (x.flatten(2) @ self.share.T).transpose(1, 2).flatten(1)


KINDS = {"random": Random, "inner": Inner}


def load(path):
    """[of T1, of FLAIR] and the training people's check word."""
    with np.load(path) as d:
        return [KINDS[str(d["kind_0"])]({k[:-2]: d[k] for k in d.files if k.endswith(f"_{v}")}) for v in range(2)], str(d["ids"])
