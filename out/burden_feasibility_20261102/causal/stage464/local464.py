"""Stage 464 (rules: causal/stage464/NOTES.md): stage 421's 1 mm contrastive network, its small matches answered by the scan's own UNMOVED picture, with stage 427's own function (local427.Unmoved.one).

The code of the moved scan asks; the same person's unmoved scan of the same type, through the first three convolutions with the gradient on, answers. The mean over the two scan types, times WEIGHT.
AGAIN: the second pass's middle results are computed again in the backward pass in place of being kept (torch.utils.checkpoint); test464.py shows that no number changes.
"""
import os

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

import local427 as U

L, SAVE, EDGE, CHANNELS = U.L, U.SAVE, U.EDGE, U.CHANNELS
AGAIN = os.environ.get("S464_AGAIN", "1") == "1"  # 0 in a test only
settings, look = U.settings, U.look  # U.WEIGHT is set by whole464.py


class Again:
    """Stands for an encoder in local427's function: net.net[: layer](picture) is computed again in the backward pass."""

    def __init__(self, encoder):
        self.layers = encoder.net

    @property
    def net(self):
        return self

    def __getitem__(self, some):
        return lambda x: checkpoint(self.layers[some], x, use_reentrant=False)


def term(small, encoders, pair, clean):
    """pair (2 scans, people, numbers): codes of the moved scans; clean: the unmoved scans, T1 first. The small matches' loss."""
    n = pair.shape[1]
    if len(clean) != 2 * n:
        raise SystemExit("REFUSED: other scans than codes")
    return sum(small.one(v, pair[v], Again(net) if AGAIN else net, clean[v * n : (v + 1) * n])[0].mean() for v, net in enumerate(encoders)) / 2


def prepare(model, units, args):
    if U.WEIGHT is None or U.SHARE is not None or args.recon_only or not (args.jitter and args.rotate):
        raise SystemExit("REFUSED: one weight, in the contrastive network, on moved scans")
    labels = np.load(os.environ["S421_BOXES"])["GEO256"]
    edge = np.load(f"{args.bank}/train_t1.npy", mmap_mode="r").shape[1]
    first = [m for m in model.encoder.net if isinstance(m, torch.nn.Conv3d)][:3]
    if labels.shape != (edge,) * 3 or model.encoder.net[L.LAYER - 1] is not first[2] or first[2].out_channels != CHANNELS:
        raise SystemExit("REFUSED: boxes of another size than the scans, or another network")
    with torch.random.fork_rng(devices=[]):  # every later draw is as in a run without the heads
        torch.manual_seed(args.seed + 41500)
        small = U.Unmoved(units, CHANNELS, L.shares(labels, EDGE))
    print(f"small matches: {len(small.weight)} boxes, {CHANNELS} channels at 8 mm, {L.SMALL} numbers a box, temperature {L.TAU}, {settings()}", flush=True)
    return small.to(args.device)
