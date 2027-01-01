"""Stage 493 (RULES.md): the numbers that a network of 1 mm scans would have to say. Stage 476's twelve random filters and the brightness, on the scan's 2x2x2 averages (stage 476's own numbers), and
the four smallest filters on the 1 mm scan itself; sign dropped; averaged nearby as in stage 476 (5 mm) or over half that distance; at the same places for all. No label is used anywhere."""
import numpy as np
import torch
from torch.nn import functional as F

import fly418 as Y
import pairs476 as P

START = (-1, 0, -1)   # where on the 1 mm grid the 2x2x2 blocks begin whose averages are the 2 mm scans (r .99, looked at on 31 Dec 2026)
PARTS = {"2w": 13, "2s": 13, "1w": 4, "1s": 4}   # numbers a place; 2 or 1: the averaged or the 1 mm scan; w: averaged over stage 476's distance, s: over half of it
SETS = {"A": ("2w",), "B": ("2w", "1w"), "C": ("2w", "2s"), "D": ("2w", "2s", "1w", "1s")}


def lined_up(x):
    """x: (people, 1, a, b, c), moved so that the blocks begin at 0. What leaves at the far end is empty in every scan."""
    out = F.pad(x, [q for s in START[::-1] for q in (-s, 0)])
    return out[(slice(None), slice(None), *(slice(0, n) for n in x.shape[2:]))]


class Finer(P.Random):
    """places: the shape of the averaged scan; brain and filters: stage 476's, on that scan's grid; parts: which numbers, in this order."""

    def __init__(self, d):
        super().__init__({**d, "shape": d["places"]})
        self.shape, self.parts = tuple(int(s) for s in d["shape"]), tuple(str(q) for q in d["parts"])
        if self.shape != tuple(2 * int(s) for s in d["places"]) or not set(self.parts) <= set(PARTS) or START != (-1, 0, -1):
            raise SystemExit("REFUSED: the scan is not twice as fine as the places, or unknown numbers")
        self.wide = tuple(slice(2 * b.start, 2 * b.stop) for b in self.box)
        fine = self.inside[0]
        for axis in range(3):
            fine = fine.repeat_interleave(2, axis)
            self.register_buffer(f"sharp{axis}", Y.table(Y.tap(Y.NEAR / 2, 0), self.inside.shape[axis + 1], 2), persistent=False)
        self.put("fine", fine[None])
        self.put("sharpnorm", self.through(self.inside, "sharp").flatten()[self.keep].numpy())

    def averaged(self, y, how):
        return self.nearby(y) if how == "w" else self.through(y * self.inside, "sharp").flatten(1)[:, self.keep] / self.sharpnorm

    def numbers(self, x):
        x, got = lined_up(x), {q: [] for q in self.parts}

        def add(scan, y):
            for how in "ws":
                if scan + how in got:
                    got[scan + how].append(self.averaged(y, how))

        v = F.avg_pool3d(x, 2)[:, 0][(slice(None), *self.box)] * self.inside
        for s, (step, blur) in enumerate(P.SPACING):
            y = P.spaced(self.through(v, f"blur{s}") if blur else v, self.filters[4 * s:4 * s + 4], step).abs()
            for m in range(4):
                add("2", y[:, m])
        add("2", v)
        if any(q[0] == "1" for q in self.parts):
            y = F.conv3d((x[:, 0][(slice(None), *self.wide)] * self.fine)[:, None], self.filters[:4], padding=1).abs_()
            y = F.avg_pool3d(y, 2)
            for m in range(4):
                add("1", y[:, m])
        return torch.cat([z for q in self.parts for z in got[q]], 1)


def bare(old, v, edge, parts):
    """The numbers of one scan type before anything is learned from people; old: stage 481's file, for stage 476's places and filters."""
    one = np.zeros(1, np.float32)
    return dict(kind="finer", shape=np.array([edge] * 3), places=old[f"shape_{v}"], brain=old[f"brain_{v}"], filters=old[f"filters_{v}"], parts=np.array(parts), average=one, spread=one + 1, middle=one, matrix=np.zeros((1, 1), np.float32))


def load(path):
    """[of T1, of FLAIR] and the training people's check word."""
    with np.load(path) as d:
        if {str(d[f"kind_{v}"]) for v in range(2)} != {"finer"}:
            raise SystemExit(f"REFUSED: {path} holds other numbers")
        return [Finer({k[:-2]: d[k] for k in d.files if k.endswith(f"_{v}")}) for v in range(2)], str(d["ids"])
