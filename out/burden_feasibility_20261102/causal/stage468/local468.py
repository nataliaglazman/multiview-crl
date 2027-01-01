"""Stage 468 (rules: NOTES.md), arm S: the style code, the two rebuilt pictures and what keeps content and style apart.

Content c is the trainer's code (512 numbers a scan). Style s is a second linear map from the same features that c's own last linear map reads, one map per scan type.
  rebuilt   scan v's decoder takes (c, s) of scan v, and (c of the SAME person's other scan, s of scan v). Both must give scan v, unmoved.
  apart     cs: squared correlations over the batch between every style number and every content number of the same scan; ss: between the T1 styles and the FLAIR styles. For each style number the
            mean squared correlation counts only above what unrelated numbers give in a batch of B people, 1 / (B - 1). floor: a style number whose spread over the batch falls under half of its scan
            type's mean spread at step 1 pays for the missing part.
Weight of `apart`: set once at step 1, so that the plain mean squared correlations (chance left in) weigh as much as the InfoNCE there. With chance taken out the value at step 1 can be almost 0
and the weight without bound (639 on made-up scans); with it in, the weight is at most the InfoNCE times (B - 1) / 2. Weight and floor are buffers, so a stopped run goes on with them.
"""
import numpy as np
import torch
from torch import nn


def standard(x):
    return (x - x.mean(0)) / (x.std(0, unbiased=False) + 1e-6)


def shared(a, b):
    """Mean squared correlation of each column of a with the columns of b, above chance; the same for b's columns; and the plain mean of all: (a's mean, b's mean, all)."""
    n = len(a)
    r2 = (standard(a).T @ standard(b) / n).square()
    return (r2.mean(1) - 1 / (n - 1)).clamp(min=0).mean(), (r2.mean(0) - 1 / (n - 1)).clamp(min=0).mean(), r2.mean()


class Style(nn.Module):
    def __init__(self, model, units):
        super().__init__()
        last = [net.net[-1] for net in (model.encoder, model.encoder_v1)]
        self.heads = nn.ModuleList(nn.Linear(x.in_features, units) for x in last)
        self.register_buffer("floor", torch.full((2,), float("nan")))
        self.register_buffer("weight", torch.tensor(float("nan")))
        self.on, self.seen = False, [None, None]
        for v, x in enumerate(last):
            x.register_forward_pre_hook(lambda module, given, v=v: self.keep(v, given[0]))

    def keep(self, view, features):
        if self.on:
            self.seen[view] = features

    def forward(self):
        """(2, B, units): the styles of the pass that has just been kept."""
        out = torch.stack([head(x) for head, x in zip(self.heads, self.seen)])
        self.seen = [None, None]
        return out

    def rebuilt(self, decoders, pair, kept, clean, loss):
        b, own, other = pair.shape[1], [], []
        for v in range(2):
            target = clean[v * b : (v + 1) * b, :1]
            own.append(loss(decoders[v](torch.cat([pair[v], kept[v]], 1)), target))
            other.append(loss(decoders[v](torch.cat([pair[1 - v], kept[v]], 1)), target))
        return sum(own) / 2, sum(other) / 2

    def apart(self, pair, kept, step):
        spread = kept.std(1, unbiased=False)
        if step == 1:
            self.floor.copy_(spread.detach().mean(1) / 2)
        within, across = [shared(kept[v], pair[v]) for v in range(2)], shared(kept[0], kept[1])
        cs, ss = (within[0][0] + within[1][0]) / 2, (across[0] + across[1]) / 2
        self.plain = float((within[0][2] + within[1][2]) / 2 + across[2])
        floor = (1 - spread / self.floor[:, None]).clamp(min=0).mean()
        return {"cs": cs, "ss": ss, "floor": floor, "apart": cs + ss + floor}

    def weighed(self, term, main, step):
        if step == 1:
            self.weight.fill_(float(main.detach()) / self.plain)
            print("apart weight set at step 1 to", float(self.weight), "spread floors", self.floor.tolist(), flush=True)
        return self.weight * term


@torch.no_grad()
def heldout(model, pool, decoders, style, bank, units, device, loss, batch=32):
    """Rebuilding error of unmoved validation scans: from the scan's own numbers, and with the content or the style of another person (the next in the batch) or, for S, the other scan's content.
    No random stream is touched. Group means only."""
    parts = [m for m in (model, pool, decoders, style) if m is not None]
    was = [(m, m.training) for m in parts]
    for m in parts:
        m.eval()
    total, count = {}, 0
    for start in range(0, len(bank) - 1, batch):
        rows = np.arange(start, min(start + batch, len(bank)))
        if len(rows) < 2:
            continue
        x, b = bank.images(rows, device), len(rows)
        if style is not None:
            style.on = True
        c = torch.stack(pool(model._encode(x, 2, None))[:, :units].chunk(2))
        s = None
        if style is not None:
            style.on = False
            s = style()
        for v in range(2):
            both = lambda a, z: a if z is None else torch.cat([a, z], 1)
            sv = None if s is None else s[v]
            tries = {"own": both(c[v], sv), "content of another person": both(c[v].roll(1, 0), sv)}
            if s is not None:
                tries |= {"content of the other scan": both(c[1 - v], sv), "style of another person": both(c[v], sv.roll(1, 0))}
            for k, z in tries.items():
                total[k] = total.get(k, 0.0) + float(loss(decoders[v](z), x[v * b : (v + 1) * b, :1])) * b / 2
        count += b
    for m, flag in was:
        m.train(flag)
    return {k: round(t / count, 5) for k, t in total.items()}
