"""Stage 427 (rules: causal/stage427/NOTES.md): stage 415's small matches in the 1 mm autoencoder, answered by the scan's own UNMOVED picture.

The code (of the moved scan) asks, in each of stage 212's 256 boxes, for the same person's box in the same scan type. The answers are the unmoved scan (the picture that the autoencoder must rebuild) through
the first three convolutions, gradient on. T1's network runs forward and backward, then FLAIR's (stage 313's way); each scan type's loss is halved, so their sum is stage 420's mean over the two.
Questions, heads, boxes, temperature and the heads' start are stage 415's and 421's.

Weight: the small matches' gradient at the code (root mean square over both scans' codes) is held at SHARE times the main loss's, as in stage 420; SHARE is measured in stage 421's network of the same seed.
Measured at step 1 and every 50 steps; the new weight counts from the next step on, because the two scan types run one after the other. So step 1 trains without the small matches. WEIGHT 0 switches them off.
"""
import os

import numpy as np
import torch
from torch.nn import functional as F

import local415 as L

WEIGHT, SHARE, SAVE = None, None, 1000  # set by whole427.py: one of the first two; steps between saves for a stopped run
EVERY, PULL = 50, .7  # stage 420's
L.LAYER, EDGE, CHANNELS = 5, 8, 64  # stage 421's: the 8 mm layer at 1 mm


def settings():
    return "own scan, unmoved, " + (f"weight {WEIGHT}" if SHARE is None else f"share {SHARE:.6g}")


def grad_square(x, code):
    return float(torch.autograd.grad(x, code, retain_graph=True)[0].float().square().mean())


class Unmoved(L.SmallMatches):
    def __init__(self, units, channels, weight):
        super().__init__(units, channels, weight)
        self.register_buffer("now", torch.tensor(0. if WEIGHT is None else float(WEIGHT)))

    def one(self, view, code, net, picture):
        """(boxes,) mean loss and share of right picks of one scan type."""
        means = torch.einsum("pcn,bn->bpc", net.net[: L.LAYER + 1](picture).flatten(2), self.weight)
        answers = L.standard(torch.bmm(means, self.box[view]))
        ask = L.standard(self.ask[view](L.standard(code[None])[0]).view(len(code), -1, L.SMALL).transpose(0, 1))
        s = torch.bmm(F.normalize(ask, dim=-1), F.normalize(answers, dim=-1).transpose(1, 2)) / L.TAU
        who = torch.arange(len(code), device=code.device)
        return F.cross_entropy(s.transpose(1, 2), who.expand(len(s), -1), reduction="none").mean(1), (s.detach().argmax(2) == who).float().mean(1)

    def begin(self, step):
        self.step, self.terms, self.sizes = step, [], []

    def add(self, main, view, code, net, picture):
        """This scan type's part of the training loss; on a steering step also the two gradients at the code."""
        term = self.one(view, code, net, picture)[0].mean() / 2
        if SHARE is not None and (self.step == 1 or self.step % EVERY == 0):
            self.sizes.append((grad_square(term, code), grad_square(main, code)))
        self.terms.append(term.detach())
        return main + self.now * term

    def end(self):
        if self.sizes:
            a, b = (sum(x) ** .5 for x in zip(*self.sizes))
            want, old = SHARE * b / max(a, 1e-30), float(self.now)
            self.now.fill_(want if self.step == 1 else float(np.exp((1 - PULL) * np.log(old) + PULL * np.log(want))))
            if not np.isfinite(float(self.now)):
                raise SystemExit("REFUSED: the small matches' weight is not finite")
        return sum(self.terms)


def prepare(model, units, args):
    if (WEIGHT is None) == (SHARE is None) or not args.recon_only or not args.one_scan_type_at_a_time:
        raise SystemExit("REFUSED: one weight or one share, in the autoencoder, one scan type at a time")
    labels = np.load(os.environ["S421_BOXES"])["GEO256"]
    edge = np.load(f"{args.bank}/train_t1.npy", mmap_mode="r").shape[1]
    first = [m for m in model.encoder.net if isinstance(m, torch.nn.Conv3d)][:3]
    if labels.shape != (edge,) * 3 or model.encoder.net[L.LAYER - 1] is not first[2] or first[2].out_channels != CHANNELS:
        raise SystemExit("REFUSED: boxes of another size than the scans, or another network")
    with torch.random.fork_rng(devices=[]):  # every later draw is as in a run without the heads
        torch.manual_seed(args.seed + 41500)
        small = Unmoved(units, CHANNELS, L.shares(labels, EDGE))
    print(f"small matches: {len(small.weight)} boxes, {CHANNELS} channels at 8 mm, {L.SMALL} numbers a box, temperature {L.TAU}, {settings()}", flush=True)
    return small.to(args.device)


@torch.no_grad()
def look(small, model, pool, banks, units, device, move, batch=32):
    """How often the small matches are right, as in training: codes of moved scans (fixed moves), answers of the unmoved ones. No random stream touched. Group numbers only."""
    was = [(m, m.training) for m in (model, pool, small)]
    for m, _ in was:
        m.eval()
    out = {"weight now": float(small.now)}
    for name, bank in banks.items():
        order, rng = np.random.default_rng(415).permutation(len(bank))[: L.CHECK], np.random.default_rng(420)
        got = []
        for i in range(0, len(order) - batch + 1, batch):
            x = bank.images(order[i : i + batch], device)
            code = torch.cat([part.flatten(1) for part in pool.pooled(model._encode(move(x, rng), 2, None))])[:, :units]
            got.append(torch.stack([torch.stack(small.one(v, code[v * batch : (v + 1) * batch], net, x[v * batch : (v + 1) * batch])) for v, net in enumerate((model.encoder, model.encoder_v1))]))
        a, b = torch.stack(got).mean(0).unbind(1)  # (2 scans, boxes)
        out[name] = {"loss": round(float(a.mean()), 4), "right": round(float(b.mean()), 4), "right T1": round(float(b[0].mean()), 4), "right FLAIR": round(float(b[1].mean()), 4),
                     "boxes above twice chance": int((b.mean(0) > 2 / batch).sum())}
    for m, flag in was:
        m.train(flag)
    return out
