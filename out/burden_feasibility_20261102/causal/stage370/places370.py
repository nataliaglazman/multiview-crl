"""Stage 370's patch term (rules in causal/stage370/NOTES.md). The third convolution's map of each scan (8 x 8 x 8 places of 8 voxels, 64 channels) is put back in the unmoved scan's frame, projected by a small head per scan type and
matched place by place: positive = the same place in the same person's other scan, negatives = the same place in the other people of the batch, both directions, in the form of the trainer's whole-region term."""

import torch
import torch.nn.functional as F
from torch import nn

LAYER, CHANNELS, CELL, KEEP = 5, 64, 8, 0.5  # encoder.net[5]: the third convolution's output after its GELU


class Heads(nn.ModuleList):
    """One head per scan type (0 T1, 1 FLAIR), the same at every place, dropped after training."""

    def __init__(self, hidden=64, out=32):
        super().__init__(nn.Sequential(nn.Conv3d(CHANNELS, hidden, 1), nn.GELU(), nn.Conv3d(hidden, out, 1)) for _ in range(2))


class Tap:
    """Keeps the layer's last output of each scan type's network."""

    def __init__(self, model):
        self.maps = {}
        for view, net in enumerate((model.encoder.net, model.encoder_v1.net)):
            net[LAYER].register_forward_hook(lambda _m, _i, out, view=view: self.maps.__setitem__(view, out))

    def take(self):
        out = torch.cat([self.maps.pop(0), self.maps.pop(1)])
        return out


def undo(maps, theta):
    """The trainer's jitter reads the scan at A p + t for output place p (theta = [A | t], in units of half the volume). So what stood at q in the unmoved scan is at A^-1 (q - t) in the moved one: maps are read there. The same call works at any
    map size, because every convolution here (kernel 4, stride 2, padding 1) keeps the volume's centre."""
    a, t = theta[:, :, :3], theta[:, :, 3:]
    back = torch.linalg.inv(a)
    inverse = torch.cat([back, -back @ t], 2).to(maps.dtype).to(maps.device)
    grid = F.affine_grid(inverse, list(maps.shape), align_corners=False)
    return F.grid_sample(maps, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def places(clean, theta):
    """(8, 8, 8) bool: the places used in this batch: at least half of the place's 8-voxel block is not background in the unmoved scan, and at least half of its value is read from inside the moved map, in both scans of everyone in the batch."""
    tissue = F.avg_pool3d((clean[:, :1] != 0).float(), CELL)
    inside = undo(torch.ones_like(tissue), theta)
    return ((tissue >= KEEP) & (inside >= KEEP)).all(0)[0]


def match(z, tau):
    """z: (2 B, C, places), T1 first. The trainer's whole-region term at each place (each number standardized over the batch per scan, cosine, temperature, both directions summed), averaged over places."""
    z = torch.stack(z.chunk(2))  # scan, person, channel, place
    z = (z - z.mean(1, keepdim=True)) / (z.std(1, keepdim=True) + 1e-6)
    a, b = F.normalize(z, dim=2).permute(0, 3, 1, 2)
    logits = a @ b.transpose(1, 2) / tau  # place, person, person
    truth = torch.arange(logits.shape[1], device=z.device).expand(logits.shape[0], -1)
    return F.cross_entropy(logits.transpose(1, 2), truth) + F.cross_entropy(logits, truth)


def term(maps, theta, clean, heads, tau):
    keep = places(clean, theta)
    if not keep.any():
        raise SystemExit("no place is left to match")
    back = undo(maps, theta)
    z = torch.cat([head(part) for head, part in zip(heads, back.chunk(2))])
    return match(z[:, :, keep], tau), int(keep.sum())
