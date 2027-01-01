"""Cross-view matching of local differences using only the final code."""

import torch
from torch import nn
from torch.nn import functional as F


def standardize(x):
    return (x - x.mean(0)) / x.std(0).clamp_min(1e-6)


def coarse_basis(x):
    """Left singular vectors span the first four coarse components of this scan type."""
    coarse = F.adaptive_avg_pool3d(x, 3).flatten(1).double()
    u, s, _ = torch.linalg.svd(coarse - coarse.mean(0), full_matrices=False)
    return (u[:, :4] * (s[:4] > 1e-7)).float()


def local_differences(x, basis, scale):
    patch = F.avg_pool3d(x, scale, scale) if scale > 1 else x
    surround = F.avg_pool3d(patch, 3, 1, padding=1, count_include_pad=False)
    diff = (patch - surround).flatten(1)
    diff -= diff.mean(0)
    diff -= basis @ (basis.T @ diff)
    return standardize(diff)


@torch.no_grad()
def training_targets(scans, scales=(1, 2), block=6):
    """Input is two aligned training banks (people x 1 x depth x height x width).

    Return just the coarse coordinates, selected standardized targets and their
    sampling probabilities. All fitting and location selection use training scans.
    """
    if scans.ndim != 6 or scans.shape[0] != 2 or scans.shape[2] != 1 or scans.shape[1] < 8:
        raise ValueError("need two paired single-channel training banks with >=8 people")
    shape = scans.shape[-3:]
    if any(n % block for n in shape) or any(block % scale for scale in scales):
        raise ValueError("block must tile the scans and contain whole patches")
    bases = [coarse_basis(x) for x in scans]
    targets, probabilities = [], []
    for scale in scales:
        a, b = [local_differences(x, u, scale) for x, u in zip(scans, bases)]
        squared_corr = ((a * b).sum(0) / (len(a) - 1)).square()
        grid = squared_corr.view(1, 1, *(n // scale for n in shape))
        weight, place = F.max_pool3d(grid, block // scale, return_indices=True)
        weight, place = weight.flatten(), place.flatten()
        if not torch.isfinite(weight).all() or weight.sum() == 0:
            raise ValueError("no finite shared variation to sample")
        targets.append(torch.stack([a[:, place], b[:, place]]))
        probabilities.append(weight / weight.sum())
    return torch.cat(bases, dim=1), torch.stack(targets, dim=2), torch.stack(probabilities)


def candidates(coarse, alternatives=7):
    """The true match in column zero, plus other people close in broad anatomy."""
    distance = torch.cdist(coarse, coarse, compute_mode="donot_use_mm_for_euclid_dist")
    distance.fill_diagonal_(float("inf"))
    nearest = distance.topk(alternatives, largest=False).indices
    same = torch.arange(len(coarse), device=coarse.device)
    return torch.cat([same[:, None], nearest], dim=1)


def match(prediction, target, people):
    """One classification per person and location. The score is minus squared error."""
    scores = -(prediction[:, None, :] - target[people]).square()
    return -scores.log_softmax(dim=1)[:, 0].mean()


class DetailLoss(nn.Module):
    """Training-only heads. No path from an intermediate feature map to a prediction."""

    def __init__(self, units, fitted):
        super().__init__()
        coarse, targets, weights = fitted
        self.register_buffer("coarse", coarse, persistent=False)
        self.register_buffer("targets", targets, persistent=False)
        self.register_buffer("weights", weights, persistent=False)
        self.heads = nn.ModuleList(nn.Linear(units, weights.numel()) for _ in range(2))

    def sample(self, steps, generator, count=8):
        draws = torch.multinomial(self.weights, steps * count, replacement=True, generator=generator)
        offsets = torch.arange(len(self.weights), device=draws.device) * self.weights.shape[1]
        return (draws + offsets[:, None]).reshape(len(offsets), steps, count).transpose(0, 1).flatten(1)

    def forward(self, codes, rows, places):
        people = candidates(self.coarse[rows])
        # Each view must predict the same places in the OTHER scan.
        return sum(
            match(head(standardize(code))[:, places], self.targets[1 - v, rows].flatten(1)[:, places], people)
            for v, (head, code) in enumerate(zip(self.heads, codes))
        )
