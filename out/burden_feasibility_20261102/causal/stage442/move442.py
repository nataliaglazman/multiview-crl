"""Stage 442: made-up head movement for a batch of 2 mm scans, on the scans' own device. The numbers were frozen 29 Dec 2026, 17:16 GMT, before any network saw a public scan.

Half of the scans stay as they are. Each of the others gets a strength s = uniform(0, 1) x ramp (0 to 1 over the first RAMP of the steps) and one of two kinds, half and half:
  NODS   3 to 10 short excursions, each over 1 to 5% of the lines at a random place, left out where it would cover the centre line; the head comes back in between. All nods of a scan use two positions: a turn about one
         direction (mostly left-right, nodding) of 5 degrees x 1.7 x s x b x uniform(.6, 1.4) and a shift along one direction of 3 mm x 1.7 x s x b x uniform(.6, 1.4), b = .7 + .5 |normal| for the scan.
  JUMPS  1 to 3 lasting changes at random lines. The position at the centre line is the true one; every other: turns normal(3) x 5 degrees x s / 3, shifts normal(3) x 3 mm x s / 3.
The lines run along front-back (.6), foot-head (.2) or left-right (.2) and are read from the lowest to the highest frequency, each from the position the head had. Then the absolute value, 0 outside the scan's own
brain, and mean 0 and spread 1 inside it, as the loader does (adni_bank.standardize).

The scans' axes are left-right, front-back, foot-head. They come standardized (0 outside the brain, both signs inside), so each is first raised to start at 0 inside the brain; the last step takes that back.
All draws come from the numpy generator that is handed in.
"""
import numpy as np
import torch
import torch.nn.functional as F

DEGREES, MM, VOXEL_MM = 5.0, 3.0, 2.0
STILL, RAMP, NOD = 0.5, 0.4, 0.5
AXES = (0.2, 0.6, 0.2)  # left-right, front-back, foot-head
SUMS = (0.2, 0.8)


def rotation(vector):
    """The turn about ``vector`` by its length in radians (Rodrigues)."""
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = vector / angle
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def pose(degrees, mm, size):
    """The 3 x 4 matrix for torch's grid of a turn (degrees about each axis of the array) and a shift (mm along each); torch counts the axes from the last to the first."""
    return np.column_stack([rotation(np.deg2rad(degrees)[::-1]), np.asarray(mm)[::-1] / VOXEL_MM * 2 / size])


def nods(size, s, rng):
    direction, along = rng.standard_normal(3) * (1, 0.4, 0.4), rng.standard_normal(3)
    direction, along = direction / np.linalg.norm(direction), along / np.linalg.norm(along)
    b = 0.7 + 0.5 * abs(rng.standard_normal())
    places = [pose(direction * DEGREES * 1.7 * s * b * rng.uniform(0.6, 1.4), along * MM * 1.7 * s * b * rng.uniform(0.6, 1.4), size) for _ in range(2)]
    held = np.full(size, -1)
    for _ in range(int(rng.integers(3, 11))):
        length = max(1, int(round(size * rng.uniform(0.01, 0.05))))
        start, which = int(rng.integers(size - length + 1)), int(rng.integers(2))
        if not start <= size // 2 < start + length:
            held[start : start + length] = which
    return [(held == k, places[k]) for k in range(2) if (held == k).any()]


def jumps(size, s, rng):
    edges = np.r_[0, np.sort(rng.integers(1, size, int(rng.integers(1, 4)))), size]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        place = pose(rng.standard_normal(3) * DEGREES * s / 3, rng.standard_normal(3) * MM * s / 3, size)
        if lo < hi and not lo <= size // 2 < hi:
            held = np.zeros(size, bool)
            held[lo:hi] = True
            out.append((held, place))
    return out


def plan(n, ramp, size, rng, still=STILL, strength=None, kind=None):
    """Per scan None (still) or (axis of the lines, [(the lines read from a position, that position)])."""
    out = []
    for _ in range(n):
        moved, s, nod, axis = rng.random() >= still, rng.random() * ramp, rng.random() < NOD, int(np.searchsorted(SUMS, rng.random(), side="right"))
        s, nod = s if strength is None else strength, nod if kind is None else kind == "nods"
        parts = (nods if nod else jumps)(size, s, rng) if moved and s > 0 else []
        out.append((axis, parts) if parts else None)
    return out


KEPT = {}


def lines_apart(size, kind, device):
    """The real and the imaginary part of (size, size x size): row f holds the matrix that takes a scan's axis to line f alone (lowest frequency first, the centre at size // 2) and back."""
    key = (size, kind, str(device))
    if key not in KEPT:
        at = np.arange(size)
        turns = np.exp(2j * np.pi * (at - size // 2)[:, None, None] * (at[:, None] - at[None]) / size) / size
        KEPT[key] = tuple(torch.as_tensor(np.ascontiguousarray(part.reshape(size, -1)), dtype=kind, device=device) for part in (turns.real, turns.imag))
    return KEPT[key]


def along(volumes, matrix, axis):
    """(N, D, D, D) volumes with their own (N, D, D) matrix applied along one axis."""
    n, size = len(volumes), volumes.shape[-1]
    if axis == 0:
        return (matrix @ volumes.reshape(n, size, -1)).view(volumes.shape)
    return matrix.unsqueeze(1) @ volumes if axis == 1 else volumes @ matrix.transpose(1, 2).unsqueeze(1)


def where_read(theta, size):
    """F.affine_grid(theta, a cube of this size, align_corners=False), added up axis by axis: much faster on the card."""
    at = (2 * torch.arange(size, dtype=theta.dtype, device=theta.device) + 1) / size - 1
    t = theta[:, None, None, None]  # (N, 1, 1, 1, 3, 4)
    return (t[..., 0] * at.view(1, 1, 1, -1, 1) + t[..., 3]) + t[..., 1] * at.view(1, 1, -1, 1, 1) + t[..., 2] * at.view(1, -1, 1, 1, 1)


@torch.no_grad()
def apply(x, plans, chunk=16):
    """x (N, 1, D, D, D) with plan()'s moves; a scan without one is returned bit for bit."""
    size, out = x.shape[-1], x.clone()
    for axis in range(3):
        jobs = [(i, *part) for i, p in enumerate(plans) if p is not None and p[0] == axis for part in p[1]]
        if not jobs:
            continue
        rows = sorted({j[0] for j in jobs})
        where = {i: k for k, i in enumerate(rows)}
        scan = x[rows]
        brain = scan != 0
        inside = brain.to(x.dtype)
        count = inside.sum((1, 2, 3, 4), keepdim=True)
        low = torch.where(brain, scan, torch.inf).amin((1, 2, 3, 4), keepdim=True)
        scan = (scan - low) * inside
        real, imaginary = scan[:, 0].clone(), torch.zeros_like(scan[:, 0])
        waves = lines_apart(size, x.dtype, x.device)
        for at in range(0, len(jobs), chunk):  # the scan's lines, less its own where the head was elsewhere, plus those of the turned head
            now = jobs[at : at + chunk]
            k = torch.as_tensor([where[j[0]] for j in now], device=x.device)
            grid = where_read(torch.as_tensor(np.stack([j[2] for j in now]), dtype=x.dtype, device=x.device), size)
            change = F.grid_sample(scan[k], grid, mode="bilinear", padding_mode="zeros", align_corners=False) - scan[k]
            read = torch.as_tensor(np.stack([j[1] for j in now]), dtype=x.dtype, device=x.device)
            for total, wave in ((real, waves[0]), (imaginary, waves[1])):  # one matrix a position: to the lines, only those it covers, and back
                total.index_add_(0, k, along(change[:, 0], (read @ wave).view(len(now), size, size), axis))
        new = torch.hypot(real, imaginary).unsqueeze(1) * inside
        mean = new.sum((1, 2, 3, 4), keepdim=True) / count
        sd = (((new - mean) * inside).square().sum((1, 2, 3, 4), keepdim=True) / count).sqrt()
        out[rows] = (new - mean) / sd.clamp_min(1e-8) * inside
    return out
