"""Within-batch assignment and bidirectional four-way loss. No learned parameters."""
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from patterns435 import digest

SAME = np.arange(32)[:, None] // 4 == np.arange(32)[None, :] // 4


def partition(scores, arm, seed, step):
    order = np.random.default_rng([435, seed, step]).permutation(32)
    if arm == "R":
        return order.reshape(8, 4)
    if arm != "M":
        raise ValueError("unknown assignment")
    for _ in range(32):
        x = scores[order]
        # For a swap i,j, half the gain below is the decrease in within-group SSE.
        others = x.reshape(8, 4, -1).sum(1).repeat(4, 0) - x
        cross = others @ x.T
        old = cross.diagonal()
        gain = cross + cross.T - old[:, None] - old[None, :]
        gain[SAME] = 0
        i, j = divmod(gain.argmax(), 32)
        if gain[i, j] <= 1e-10:
            break
        order[i], order[j] = order[j], order[i]
    return order.reshape(8, 4)


def loss4(pair, groups):
    z = (pair - pair.mean(1, keepdim=True)) / (pair.std(1, keepdim=True) + 1e-6)
    x = z.index_select(1, torch.as_tensor(groups.ravel(), device=z.device)).reshape(2, 8, 4, -1)
    a, b = F.normalize(x - x.mean(2, keepdim=True), dim=-1).unbind()
    logits = (a @ b.transpose(1, 2)) / .1
    right = torch.arange(4, device=z.device).expand(8, -1)
    both = torch.stack((logits, logits.transpose(1, 2)))
    loss = 2 * F.cross_entropy(both.reshape(-1, 4), right.repeat(2, 1).flatten())
    return loss, (both.detach().argmax(-1) == right).float().mean()


class Fours:
    def __init__(self, args):
        self.arm, self.seed = os.environ["S435_ARM"], args.seed
        if self.arm not in ("M", "R") or f"_four435{self.arm}_" not in str(args.out):
            raise ValueError("inconsistent arm")
        n, ids = digest(Path(args.bank))
        with np.load(os.environ["S435_SCORES"]) as f:
            self.scores = f["scores"]
            if str(f["ids"]) != ids or self.scores.shape != (n, 10) or not np.isfinite(self.scores).all():
                raise ValueError("training scores, count or order differs")
        print("four-way match", self.arm, "seed", self.seed, "rows", n, flush=True)

    def __call__(self, pair, indices, step):
        if pair.shape != (2, 32, 512) or indices.shape != (32,) or len(np.unique(indices)) != 32:
            raise ValueError("expected 32 distinct pairs")
        scores = self.scores[indices]
        groups = partition(scores, self.arm, self.seed, step)
        share = scores[groups].var(1, ddof=1).mean() / scores.var(0, ddof=1).mean()
        loss, accuracy = loss4(pair, groups)
        if not np.isfinite(share) or not torch.isfinite(loss).item():
            raise FloatingPointError("invalid four-way loss or spread")
        return loss, accuracy, share
