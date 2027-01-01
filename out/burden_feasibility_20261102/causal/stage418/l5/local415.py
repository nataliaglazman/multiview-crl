"""Stage 415 (rules: causal/stage415/NOTES.md): one whole-brain code that must answer many small matches.

In each of stage 212's 256 boxes, one scan's code (standardised over the batch as in the usual loss, then one linear map to 256 x 8 numbers) must pick the same person's box in the OTHER scan among
the batch: that scan's 8 mm layer averaged in the box, through one linear map per box to 8 numbers. Both ways round; the mean over boxes and ways. Chance is log(batch). The gradient reaches both networks
through the code and through the 8 mm layer. The heads are used in training only and are no part of the code.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WEIGHT = None  # set by whole415.py
SMALL, TAU, LAYER, EDGE = 8, 0.1, 3, 4  # numbers a box; temperature; the 8 mm layer (second convolution and its GELU) in FlatEncoder.net at 2 mm; its cells in voxels
CHECK = 256  # people for the early warning


def shares(labels, edge=EDGE):
    """(boxes, cells): the share of each cell's cube inside each box, over the box; rows sum to 1 (stage 406's shares and average)."""
    labels = labels.astype(np.int64)  # the saved boxes are int16, too small for the cell numbers below
    n = labels.shape[0] // edge
    cell = np.arange(labels.shape[0]) // edge
    at = (cell[:, None, None] * n + cell[None, :, None]) * n + cell[None, None, :]
    count, on = labels.max() + 1, labels >= 0
    w = np.bincount(labels[on] * n**3 + at[on], minlength=count * n**3).reshape(count, -1).astype(np.float64)
    if (w.sum(1) == 0).any():
        raise SystemExit("REFUSED: an empty box")
    return w / w.sum(1, keepdims=True)


def standard(x):
    """The trainer's standardize_contrastive_code over the batch, people on dimension 1."""
    return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)


class SmallMatches(nn.Module):
    def __init__(self, units, channels, weight):
        super().__init__()
        boxes = len(weight)
        self.register_buffer("weight", torch.as_tensor(weight, dtype=torch.float32), persistent=False)
        self.ask = nn.ModuleList(nn.Linear(units, boxes * SMALL) for _ in range(2))
        self.box = nn.ParameterList(nn.Parameter(torch.randn(boxes, channels, SMALL) / channels**0.5) for _ in range(2))
        self.seen, self.on = [None, None], False

    def watch(self, encoders):
        """Keep each network's 8 mm layer of the pass that the trainer makes anyway."""
        for view, net in enumerate(encoders):
            def keep(_, __, out, view=view):
                if self.on:
                    self.seen[view] = out
            net.net[LAYER].register_forward_hook(keep)

    def answers(self):
        """(2 scans, boxes, people, SMALL)."""
        out = []
        for view, maps in enumerate(self.seen):
            means = torch.einsum("pcn,bn->bpc", maps.flatten(2), self.weight)
            out.append(standard(torch.bmm(means, self.box[view])))
        self.seen = [None, None]
        return out

    def scores(self, pair):
        """pair: (2, people, units). Two (boxes, people, people) tables of cosine over temperature: question from scan v, answers from the other."""
        code, answers = standard(pair), self.answers()
        out = []
        for view in range(2):
            ask = self.ask[view](code[view]).view(pair.shape[1], -1, SMALL).transpose(0, 1)
            out.append(torch.bmm(F.normalize(standard(ask), dim=-1), F.normalize(answers[1 - view], dim=-1).transpose(1, 2)) / TAU)
        return out

    def losses(self, pair):
        """(2, boxes) mean loss and share of right picks."""
        who = torch.arange(pair.shape[1], device=pair.device)
        loss, right = [], []
        for s in self.scores(pair):
            loss.append(F.cross_entropy(s.transpose(1, 2), who.expand(len(s), -1), reduction="none").mean(1))
            right.append((s.detach().argmax(2) == who).float().mean(1))
        return torch.stack(loss), torch.stack(right)

    def forward(self, pair):
        return self.losses(pair)[0].mean()


def prepare(model, units, args):
    import os

    labels = np.load(os.environ["S415_BOXES"])["GEO256"]
    edge = np.load(f"{args.bank}/train_t1.npy", mmap_mode="r").shape[1]
    if labels.shape != (edge,) * 3 or WEIGHT is None:
        raise SystemExit("REFUSED: boxes of another size than the scans, or no weight")
    channels = model.encoder.net[LAYER - 1].out_channels
    with torch.random.fork_rng(devices=[]):  # as stage 206's decoders: every later draw is as in a run without the heads
        torch.manual_seed(args.seed + 41500)
        small = SmallMatches(units, channels, shares(labels))
    small.watch((model.encoder, model.encoder_v1))
    print(f"small matches: {len(small.weight)} boxes, {channels} channels at 8 mm, {SMALL} numbers a box, temperature {TAU}, weight {WEIGHT}", flush=True)
    return small.to(args.device)


@torch.no_grad()
def look(small, model, pool, banks, units, device, batch=32):
    """The early warning: batches of 32 in a fixed random order, unmoved scans, nothing trained, no random stream touched. Group numbers only."""
    was = [(m, m.training) for m in (model, pool, small)]
    for m, _ in was:
        m.eval()
    out = {}
    for name, bank in banks.items():
        order = np.random.default_rng(415).permutation(len(bank))[:CHECK]
        loss, right = [], []
        for i in range(0, len(order) - batch + 1, batch):
            small.on = True
            code = torch.cat([part.flatten(1) for part in pool.pooled(model._encode(bank.images(order[i : i + batch], device), 2, None))])
            small.on = False
            a, b = small.losses(torch.stack(code[:, :units].chunk(2)))
            loss.append(a)
            right.append(b)
        a, b = torch.stack(loss).mean(0), torch.stack(right).mean(0)
        out[name] = {"loss": round(float(a.mean()), 4), "right": round(float(b.mean()), 4), "right T1 asks": round(float(b[0].mean()), 4), "right FLAIR asks": round(float(b[1].mean()), 4),
                     "boxes above twice chance": int((b.mean(0) > 2 / batch).sum())}
    for m, flag in was:
        m.train(flag)
    return out
