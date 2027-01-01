"""The local task's answers, computed as detail402 computed them for training people, and for anyone else too.

detail402 keeps the training people's answers but not where each place lies or how the answers were scaled. Here the same
steps are run again and kept: patch minus surroundings, minus the training mean, minus four broad patterns, divided by the
training spread, and in each block and scale the place where T1 and FLAIR agree most over the training people.
"""

import torch
from torch.nn import functional as F


def pooled(volumes, device):
    return torch.cat([F.adaptive_avg_pool3d(p.to(device).float()[:, None], 3).flatten(1) for p in volumes.split(8)]).cpu().double()


class Broad:
    """The four broad patterns of one scan type, fitted on training people."""

    def __init__(self, volumes, device):
        x = pooled(volumes, device)
        self.mean = x.mean(0)
        _, s, vh = torch.linalg.svd(x - self.mean, full_matrices=False)
        self.map = vh[:4].T / s[:4].clamp_min(1e-300) * (s[:4] > 1e-7)
        self.device = device

    def __call__(self, volumes):
        return ((pooled(volumes, self.device) - self.mean) @ self.map).float().to(self.device)


def raw_slab(volumes, begin, scale, block, device):
    """People x locations of one slab: patch mean minus the mean of its 3 x 3 x 3 patches, and how full the area is."""
    first = max(0, begin - scale)
    offset = (begin - first) // scale
    end = offset + block // scale
    x = volumes[:, first : begin + block + scale].contiguous().to(device).float()[:, None]
    if scale > 1:
        full = F.avg_pool3d((x != 0).float().mean(0, keepdim=True), scale, scale)
        p = F.avg_pool3d(x, scale, scale)
    else:
        full, p = (x != 0).float().mean(0, keepdim=True), x

    def around(a):
        return F.avg_pool3d(a, 3, 1, padding=1, count_include_pad=False)[:, :, offset:end]

    return (p[:, :, offset:end] - around(p)).flatten(1), around(full).flatten()


def places(views, bases, scales, block, device, others=()):
    """Fit on ``views`` (T1, FLAIR of the fitting people); the same places read in every pair of ``others``.

    Returns per scale: weights (blocks), and answers [2, people, blocks] for the fitting people and each other group."""
    n, d, h, w = views[0].shape
    u = [b(v) for b, v in zip(bases, views)]
    u_other = [[b(v) for b, v in zip(bases, pair)] for pair in others]
    out = []
    for scale in scales:
        weight, own, rest = [], [], [[] for _ in others]
        side = block // scale
        for begin in range(0, d, block):
            fitted, stats, masks = [], [], []
            for v in range(2):
                flat, full = raw_slab(views[v], begin, scale, block, device)
                mean = flat.mean(0)
                flat = flat - mean
                coef = u[v].T @ flat
                flat = flat - u[v] @ coef
                mean2, sd = flat.mean(0), flat.std(0).clamp_min(1e-6)
                fitted.append((flat - mean2) / sd)
                stats.append((mean, coef, mean2, sd))
                masks.append(full >= 0.90)
            score = ((fitted[0] * fitted[1]).sum(0) / (n - 1)).square()
            score[~(masks[0] & masks[1])] = 0
            grid = score.view(1, 1, side, h // scale, w // scale)
            best, ix = F.max_pool3d(grid, side, return_indices=True)
            ix = ix.flatten()
            weight.append(best.flatten())
            own.append(torch.stack([f[:, ix] for f in fitted]).cpu())
            for g, pair in enumerate(others):
                got = []
                for v in range(2):
                    flat, _ = raw_slab(pair[v], begin, scale, block, device)
                    mean, coef, mean2, sd = stats[v]
                    got.append(((flat[:, ix] - mean[ix]) - u_other[g][v] @ coef[:, ix] - mean2[ix]) / sd[ix])
                rest[g].append(torch.stack(got).cpu())
        out.append((torch.cat(weight).cpu(), torch.cat(own, -1), [torch.cat(r, -1) for r in rest]))
    coarse = torch.cat(u, 1).cpu(), [torch.cat(x, 1).cpu() for x in u_other]
    return out, coarse


def active(out):
    """detail402's bookkeeping: blocks used at any scale, weights summing to 1 per scale, answers [2, people, scales, blocks]."""
    mass = torch.stack([o[0] for o in out])
    keep = (mass > 0).any(0)
    p = mass[:, keep]
    own = torch.stack([o[1][:, :, keep] for o in out], 2)
    others = [torch.stack([o[2][g][:, :, keep] for o in out], 2) for g in range(len(out[0][2]))]
    return p / p.sum(1, keepdim=True), own, others


def shared(answers, p):
    """Squared T1-FLAIR correlation of the answers over these people, averaged with the training's weights, per scale."""
    a = answers - answers.mean(1, keepdim=True)
    r = (a[0] * a[1]).sum(0) / (a[0].square().sum(0) * a[1].square().sum(0)).sqrt().clamp_min(1e-12)
    return (r.square() * p).sum(1), r


def nearest(coarse, k=7):
    d = torch.cdist(coarse, coarse, compute_mode="donot_use_mm_for_euclid_dist")
    d.fill_diagonal_(float("inf"))
    return torch.cat([torch.arange(len(coarse), device=coarse.device)[:, None], d.topk(k, largest=False).indices], 1)


def local_loss(pred, answers, coarse, batches, p, device):
    """The training's loss for each group of 32, at every place weighted by its chance of being drawn. ``pred(rows)``
    gives the two scans' predictions [2, people, places] of the OTHER scan's answers. ``answers`` [2, people, places]."""
    w = (p / len(p)).flatten().to(device)
    total = 0.0
    for rows in batches:
        people = nearest(coarse[rows].to(device))
        guess = pred(rows)
        for v in range(2):
            target = answers[1 - v, rows].to(device)
            s = -(guess[v][:, None] - target[people]).square()
            total += float((-(s.log_softmax(1)[:, 0]).mean(0) * w).sum())
    return total / len(batches)


def held(train, new, k, p):
    """Share of the new people's variation in the answers that the k best directions of the training people hold.
    train, new: people x places of one scan, both centred on the training people."""
    w = (p / len(p)).flatten().sqrt()
    a, b = (train - train.mean(0)) * w, (new - train.mean(0)) * w
    gram = (a @ a.T).double()
    vals, vecs = torch.linalg.eigh(gram)
    keep = vals.argsort(descending=True)[:k]
    axes = (a.T.double() @ vecs[:, keep]) / vals[keep].clamp_min(1e-12).sqrt()
    b = b.double()
    return float((b @ axes).square().sum() / b.square().sum()), float(vals[keep].sum() / vals.sum())
