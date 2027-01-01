"""Stage 401's loss on a 1 mm bank. Compute targets in slabs, with a halo for pooling."""

import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from detail401 import DetailLoss, standardize

BLOCK, SCALES, DRAWS, WEIGHT = 6, (1, 2), 64, 4.0


def basis(volumes, device):
    pooled = torch.cat(
        [F.adaptive_avg_pool3d(part.to(device).float()[:, None], 3).flatten(1) for part in volumes.split(8)]
    )
    x = pooled.cpu().double()
    u, s, _ = torch.linalg.svd(x - x.mean(0), full_matrices=False)
    return (u[:, :4] * (s[:4] > 1e-7)).float().to(device)


def differences(volumes, u, begin, scale):
    """Include one patch on either side. Cut down to one 6-voxel slab after pooling."""
    first = max(0, begin - scale)
    offset = (begin - first) // scale
    end = offset + BLOCK // scale
    x = volumes[:, first : begin + BLOCK + scale].contiguous().to(u.device).float()[:, None]

    def patches(a):
        return F.avg_pool3d(a, scale, scale) if scale > 1 else a

    def around(a):
        return F.avg_pool3d(a, 3, 1, padding=1, count_include_pad=False)[:, :, offset:end]

    mask = around(patches((x != 0).float().mean(0, keepdim=True))).flatten() >= 0.90
    p = patches(x)
    flat = (p[:, :, offset:end] - around(p)).flatten(1)
    flat -= flat.mean(0)
    flat -= u @ (u.T @ flat)
    return standardize(flat), mask


def slab(views, bases, begin, scale):
    (a, ma), (b, mb) = [differences(x, u, begin, scale) for x, u in zip(views, bases)]
    score = ((a * b).sum(0) / (len(a) - 1)).square()
    score[~(ma & mb)] = 0
    side = BLOCK // scale
    h, w = views[0].shape[-2:]
    grid = score.view(1, 1, side, h // scale, w // scale)
    weights, ix = F.max_pool3d(grid, side, return_indices=True)
    return torch.stack([a[:, ix.flatten()], b[:, ix.flatten()]]), weights.flatten()


@torch.no_grad()
def fit(views, device):
    n, d, h, w = views[0].shape
    if n < 8 or views[1].shape != views[0].shape or any(s % BLOCK for s in (d, h, w)):
        raise ValueError("expected paired volumes tiled by 6-voxel blocks")
    bases = [basis(x, device) for x in views]
    targets, mass = [], []
    for scale in SCALES:
        pieces, weights = zip(*(slab(views, bases, i, scale) for i in range(0, d, BLOCK)))
        targets.append(torch.cat(pieces, -1))
        mass.append(torch.cat(weights))
    mass = torch.stack(mass)
    active = (mass > 0).any(0)
    if not torch.isfinite(mass).all() or (mass.sum(1) <= 0).any():
        raise ValueError("invalid training targets")
    p = mass[:, active]
    return torch.cat(bases, dim=1), torch.stack([t[:, :, active] for t in targets], 2), p / p.sum(1, keepdim=True)


def training_views(bank, device):
    """Cache the training scans on cards with room for scans and activations."""
    if not isinstance(bank.t1, np.ndarray) or len(bank) != len(bank.t1):
        raise ValueError("expected the unmodified training bank")
    cache = torch.device(device).type == "cuda" and torch.cuda.mem_get_info()[0] > 64 * 2**30
    views = []
    for raw in (bank.t1, bank.flair):
        if cache:
            view = torch.empty(raw.shape, dtype=torch.from_numpy(raw[:1].copy()).dtype, device=device)
            for i in range(0, len(raw), 32):
                view[i : i + 32].copy_(torch.from_numpy(raw[i : i + 32].copy()))
        else:
            view = torch.from_numpy(np.array(raw, copy=True))
        views.append(view)
    if cache:

        def images(indices, device):
            rows = torch.as_tensor(indices, dtype=torch.long, device=device)
            return torch.cat([x.index_select(0, rows) for x in views])[:, None].float()

        sample = np.array([0, len(bank) - 1, 1])
        if not torch.equal(images(sample, device), bank.images(sample, device)):
            raise ValueError("cached scans differ from the study loader")
        bank.images = images
    print("training scans cached on", views[0].device, flush=True)
    return views


def prepare(train, units, args):
    """Keep the exact same targets and sampling schedule if the job is moved."""
    path = Path(args.out) / "local.pt"
    views = training_views(train, args.device)
    if path.exists():
        fitted, places = torch.load(path, map_location="cpu", weights_only=True)
    else:
        fitted = tuple(t.cpu() for t in fit(views, args.device))
        places = None
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(args.seed + 40200)
        loss = DetailLoss(units, fitted)
    if places is None:
        places = loss.sample(args.steps, torch.Generator().manual_seed(args.seed + 20000), count=DRAWS)
        torch.save((fitted, places), path.with_suffix(".tmp"))
        os.replace(path.with_suffix(".tmp"), path)
    if places.shape != (args.steps, DRAWS * len(SCALES)) or len(fitted[0]) != len(train):
        raise ValueError("other schedule or training population")
    print("detail402 active locations", (fitted[2] > 0).sum(1).tolist(), "weight", WEIGHT, flush=True)
    return loss.to(args.device), places.to(args.device)
