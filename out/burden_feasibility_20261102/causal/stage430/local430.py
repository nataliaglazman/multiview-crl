"""Stage 430 (rules: causal/stage430/NOTES.md): stage 415's small matches (local415.py, imported unchanged) with other boxes, or with what all boxes of a person share taken out.

Settings, by name of the run: 64, 1024: so many boxes; cell: every 8 mm cell is a box; avg: stage 212's 256 boxes, and the mean over the boxes of a person's box features (32 numbers) is taken out of every
box's features before the linear map that gives the answer; 256: stage 415 itself (gate P). Everything else, the total weight of 4 as a mean over the boxes too, is stage 415's.
"""
import os

import numpy as np
import torch

import local415 as L

BOXES = {"64": "G64", "256": "G256", "1024": "G1024", "cell": "CELL", "avg": "G256"}
SETTING = None  # set by whole430.py


class Apart(L.SmallMatches):
    def answers(self):
        """Stage 415's answers, after taking out each person's mean over the boxes."""
        out = []
        for view, maps in enumerate(self.seen):
            means = torch.einsum("pcn,bn->bpc", maps.flatten(2), self.weight)
            out.append(L.standard(torch.bmm(means - means.mean(0, keepdim=True), self.box[view])))
        self.seen = [None, None]
        return out


def prepare(model, units, args):
    """Stage 415's prepare with this stage's boxes: same seed for the heads, same random streams for everything else."""
    with np.load(os.environ["S430_BOXES"]) as d:
        labels = d[BOXES[SETTING]]
    edge = np.load(f"{args.bank}/train_t1.npy", mmap_mode="r").shape[1]
    if labels.shape != (edge,) * 3 or L.WEIGHT is None:
        raise SystemExit("REFUSED: boxes of another size than the scans, or no weight")
    channels = model.encoder.net[L.LAYER - 1].out_channels
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed + 41500)
        small = (Apart if SETTING == "avg" else L.SmallMatches)(units, channels, L.shares(labels))
    small.watch((model.encoder, model.encoder_v1))
    print(f"small matches: {len(small.weight)} boxes, {channels} channels at 8 mm, {L.SMALL} numbers a box, temperature {L.TAU}, weight {L.WEIGHT}", flush=True)
    print(f"stage 430 setting {SETTING}: boxes {BOXES[SETTING]}, what all boxes share {'taken out' if SETTING == 'avg' else 'kept'}", flush=True)
    return small.to(args.device)
