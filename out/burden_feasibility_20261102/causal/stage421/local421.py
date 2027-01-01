"""Stage 421 (rules: causal/stage421/NOTES.md): stage 415's small matches (local415.py, imported unchanged) in the 1 mm network. What differs is the size alone: the 8 mm layer is the third convolution
with its GELU, 64 channels, cells of 8 voxels; stage 212's boxes are drawn on the 1 mm grid (boxes421.npz, by stage 406's boxes_1mm)."""
import os

import numpy as np
import torch

import local415 as L

WEIGHT, SAVE = None, 1000  # set by whole421.py; steps between saves for a stopped run
L.LAYER, EDGE, CHANNELS = 5, 8, 64
look = L.look


def prepare(model, units, args):
    labels = np.load(os.environ["S421_BOXES"])["GEO256"]
    edge = np.load(f"{args.bank}/train_t1.npy", mmap_mode="r").shape[1]
    first = [m for m in model.encoder.net if isinstance(m, torch.nn.Conv3d)][:3]
    if labels.shape != (edge,) * 3 or WEIGHT is None or model.encoder.net[L.LAYER - 1] is not first[2] or first[2].out_channels != CHANNELS or args.recon_only:
        raise SystemExit("REFUSED: boxes of another size than the scans, another network, or no weight")
    with torch.random.fork_rng(devices=[]):  # every later draw is as in a run without the heads
        torch.manual_seed(args.seed + 41500)
        small = L.SmallMatches(units, CHANNELS, L.shares(labels, EDGE))
    small.watch((model.encoder, model.encoder_v1))
    print(f"small matches: {len(small.weight)} boxes, {CHANNELS} channels at 8 mm, {L.SMALL} numbers a box, temperature {L.TAU}, weight {WEIGHT}", flush=True)
    return small.to(args.device)
