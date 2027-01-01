"""A controlled size comparison on paired 3D simulated brain scans."""

from pathlib import Path

import numpy as np
import torch

BANK = Path(__file__).resolve().parents[2] / "bank_causal_nofield_fixedpos"
SPLITS = {"train": 2000, "val": 400, "test": 1000}
SEEDS = range(4010, 4016)
SIZES = (2, 4, 6)
SIDE = 24
CENTRES = [(12 + x, 12 + y, 12 + z) for y, z in [(-6, -6), (6, -6), (0, 7)] for x in (-7, 7)]


def load_bank():
    images, anatomy = [], []
    for split, n in SPLITS.items():
        pair = []
        for name in ("t1_04", "flair"):
            raw = np.load(BANK / f"{split}_{name}.npy", mmap_mode="r")
            crop = raw.reshape(n, 1, 64, 64, 64)[:, :, 20:44, 20:44, 20:44]
            pair.append(torch.from_numpy(crop.astype("f")))
        images.append(torch.stack(pair))
        anatomy.append(np.load(BANK / f"{split}_zc.npy")[:, :2])
    return torch.cat(images, 1), np.concatenate(anatomy)


def planted_scans(bank, seed):
    """Each site covers each size twice. The labels record contrast, independent of anatomy."""
    gen = torch.Generator().manual_seed(100_000 + seed)
    n = bank.size(1)
    strength = (torch.rand(n, 6, generator=gen) * 2 - 1) * (3**0.5)
    shift = (torch.rand(n, 6, 3, generator=gen) - 0.5) * 0.8
    diameters = np.roll(SIZES, seed - SEEDS.start).repeat(2)
    scans = bank.clone()
    # Voxel centres lie at half integers. The soft edge is one voxel wide.
    coords = torch.arange(-4, 4) + 0.5
    grid = torch.stack(torch.meshgrid(coords, coords, coords, indexing="ij"), -1)
    for j, (centre, diameter) in enumerate(zip(CENTRES, diameters)):
        d = (grid - shift[:, j, None, None, None]).norm(dim=-1)
        signal = (0.5 + diameter / 2 - d).clamp(0, 1) * (0.20 * strength[:, j, None, None, None])
        signal = signal.to(scans.device)
        site = tuple(slice(c - 4, c + 4) for c in centre)
        scans[0, :, 0][(slice(None), *site)] += signal
        scans[1, :, 0][(slice(None), *site)] -= signal
    return scans, strength.numpy(), diameters
