"""Stage 266's image augmentation (rules in causal/stage266/NOTES.md, written 18 Dec before this code or any run).

Each row of a view-major training batch (one view of one person) gets its own random intensity change on its scan
channel, inside its own brain (the voxels that are not 0; outside stays 0):
  1. the brain's values rescaled to [0, 1] by their own minimum and maximum;
  2. gamma: raised to the power exp(u), u uniform in [-g, g];
  3. brightness field: multiplied by exp(f), f normal values with SD b on a 4^3 grid of control points, upsampled
     trilinearly (corners aligned) to the volume;
  4. blur: a Gaussian of SD sigma voxels, sigma uniform in [0, blur], within the brain (the blurred image divided by the
     blurred brain mask);
  5. noise: normal noise of SD n times the row's brain SD at that point;
  6. z-scored again over the brain (adni_bank.py's step 4).
Then, when the batch has a residual channel, each row's residual is recomputed from its new scan as residual_bank.py
computes it (``Residual``). The trainer's own jitter() moves both channels afterwards.

Every draw comes from one torch.Generator on the batch's device, seeded once, so torch's global random state and the
trainer's numpy streams are untouched.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

GRID = 4  # the brightness field's control points per axis
COMPONENTS = 16  # residual_bank.py's K
CHECK_ROWS = 16  # training rows used to find the population mask and the scale, and to check the recomputation
TOLERANCE = (1e-3, 1e-4)  # |recomputed - stored| <= rel * |stored| + abs: the stored residual is float16 (2^-11 relative)
EPS = 1e-8


def gaussian_taps(sigma, radius):
    """(N, 2 radius + 1) normalised Gaussian taps, one row per SD; an SD of 0 gives the identity."""
    offsets = torch.arange(-radius, radius + 1, dtype=sigma.dtype, device=sigma.device)
    s = sigma.clamp_min(EPS).unsqueeze(1)
    taps = torch.exp(-0.5 * (offsets / s) ** 2)
    taps = taps / taps.sum(1, keepdim=True)
    identity = (offsets == 0).to(sigma.dtype).expand_as(taps)
    return torch.where((sigma > 1e-3).unsqueeze(1), taps, identity)


def smooth(volumes, sigma, radius):
    """Each of (N, D, H, W) volumes blurred by its own separable Gaussian, zero outside the box."""
    n = len(volumes)
    taps = gaussian_taps(sigma, radius)
    x = volumes.unsqueeze(0)  # (1, N, D, H, W): one group per row
    for axis in range(3):
        shape = [n, 1, 1, 1, 1]
        shape[2 + axis] = 2 * radius + 1
        pad = [0, 0, 0]
        pad[axis] = radius
        x = F.conv3d(x, taps.view(shape), padding=tuple(pad), groups=n)
    return x[0]


def brain_stats(values, brain):
    """Per row, the mean and SD (ddof 0) of ``values`` over its brain voxels, shaped (N, 1, 1, 1)."""
    m = brain.to(values.dtype)
    count = m.sum((1, 2, 3), keepdim=True).clamp_min(1)
    mean = (values * m).sum((1, 2, 3), keepdim=True) / count
    sd = (((values - mean) * m) ** 2).sum((1, 2, 3), keepdim=True).div(count).sqrt()
    return mean, sd


def intensity(scan, brain, gamma=0.0, bias=0.0, blur=0.0, noise=0.0, generator=None):
    """Steps 1-6 on (N, D, H, W) scans with (N, D, H, W) boolean brains; each row its own draw. Returns new scans,
    z-scored over each brain, 0 outside."""
    n, dtype, device = len(scan), scan.dtype, scan.device
    m = brain.to(dtype)
    big = torch.finfo(dtype).max
    lo = torch.where(brain, scan, torch.full_like(scan, big)).amin((1, 2, 3), keepdim=True)
    hi = torch.where(brain, scan, torch.full_like(scan, -big)).amax((1, 2, 3), keepdim=True)
    u = ((scan - lo) / (hi - lo).clamp_min(EPS)).clamp(0, 1) * m
    if gamma:
        g = torch.exp((torch.rand(n, generator=generator, device=device, dtype=dtype) * 2 - 1) * gamma)
        u = u ** g.view(n, 1, 1, 1)
    if bias:
        field = torch.randn(n, 1, GRID, GRID, GRID, generator=generator, device=device, dtype=dtype) * bias
        field = F.interpolate(field, size=scan.shape[1:], mode="trilinear", align_corners=True)[:, 0]
        u = u * torch.exp(field)
    if blur:
        sigma = torch.rand(n, generator=generator, device=device, dtype=dtype) * blur
        radius = max(1, math.ceil(3 * blur))
        u = torch.where(brain, smooth(u * m, sigma, radius) / smooth(m, sigma, radius).clamp_min(EPS), u)
    if noise:
        _, sd = brain_stats(u, brain)
        u = u + torch.randn(scan.shape, generator=generator, device=device, dtype=dtype) * noise * sd
    u = u * m
    mean, sd = brain_stats(u, brain)
    return (u - mean) / sd.clamp_min(EPS) * m


class Residual:
    """residual_bank.py's normative residual, recomputed on the batch's device: the scan z-scored over its brain (the
    voxels that are not 0), minus the training mean image, minus its projection on the 16 largest training PCA
    directions (``{bank}/basis_{key}.npz``), divided by the bank's residual scale, 0 outside the population mask.

    The population mask and the scale are read off the bank's own stored training residuals (the voxels any of the
    first CHECK_ROWS rows leaves non-zero; the least-squares ratio of the unscaled to the stored residual), so the
    recomputation matches the residuals the bank holds whatever its size. ``check`` recomputes those rows from their
    clean scans and compares them with the stored residuals."""

    def __init__(self, root, keys, device, components=COMPONENTS, rows=CHECK_ROWS):
        self.keys, self.device = tuple(keys), device
        self.mask, self.means, self.bases, self.scales, self.report = None, [], [], [], {}
        stored, scans = [], []
        for key in self.keys:
            stored.append(np.asarray(np.load(f"{root}/train_{key}_res.npy", mmap_mode="r")[:rows], dtype=np.float32))
            scans.append(np.asarray(np.load(f"{root}/train_{key}.npy", mmap_mode="r")[:rows], dtype=np.float32))
        mask = np.any(np.concatenate(stored) != 0, axis=0)
        self.mask = torch.as_tensor(mask, device=device)
        for key, res, scan in zip(self.keys, stored, scans):
            data = np.load(f"{root}/basis_{key}.npz")
            mean, basis = data["mean"].astype(np.float32), data["basis"][:, :components].astype(np.float32)
            if mean.shape != (mask.sum(),) or basis.shape != (mask.sum(), components):
                raise SystemExit(
                    f"basis_{key}: mean {mean.shape} and basis {basis.shape} do not fit the stored residuals' mask "
                    f"({int(mask.sum())} voxels)"
                )
            self.means.append(torch.as_tensor(mean, device=device))
            self.bases.append(torch.as_tensor(basis, device=device))
            raw = self.unscaled(torch.as_tensor(scan, device=device), len(self.bases) - 1).double()
            target = torch.as_tensor(res, device=device)[:, self.mask].double()
            self.scales.append(float((raw * target).sum() / (target * target).sum()))
        self.report = self.check(scans, stored)

    def unscaled(self, scans, view):
        """(N, mask voxels): residual_bank.remove_anatomy of each row, before the scale."""
        brain = scans != 0
        mean, sd = brain_stats(scans, brain)
        z = ((scans - mean) / sd.clamp_min(EPS))[:, self.mask]
        delta = z - self.means[view]
        basis = self.bases[view]
        return delta - (delta @ basis) @ basis.T

    def __call__(self, scans, views):
        """(N, D, H, W) scans and (N,) view indices (0 the first key, 1 the second) -> (N, D, H, W) residuals."""
        out = torch.zeros_like(scans)
        for view in range(len(self.keys)):
            rows = views == view
            if bool(rows.any()):
                part = torch.zeros(int(rows.sum()), *scans.shape[1:], dtype=scans.dtype, device=scans.device)
                part[:, self.mask] = (self.unscaled(scans[rows], view) / self.scales[view]).to(scans.dtype)
                out[rows] = part
        return out

    def check(self, scans, stored):
        """Recompute the CHECK_ROWS training rows from their clean scans: the worst |recomputed - stored| against
        TOLERANCE, per key."""
        rel, absolute = TOLERANCE
        out = {"mask_voxels": int(self.mask.sum()), "scales": self.scales, "keys": list(self.keys), "worst": [],
               "worst_ratio": []}
        for view, (scan, res) in enumerate(zip(scans, stored)):
            s = torch.as_tensor(scan, device=self.device)
            r = torch.as_tensor(res, device=self.device)
            got = self(s, torch.full((len(s),), view, device=self.device))
            gap = (got - r).abs()
            out["worst"].append(float(gap.max()))
            out["worst_ratio"].append(float((gap / (rel * r.abs() + absolute)).max()))
        out["passes"] = all(w <= 1.0 for w in out["worst_ratio"])
        return out

    def line(self):
        r = self.report
        return (
            f"residual recomputed from each augmented scan: population mask {r['mask_voxels']} voxels; scales "
            + ", ".join(f"{k} {s:.6g}" for k, s in zip(r["keys"], r["scales"]))
            + "; clean training rows against the stored residuals: worst "
            + ", ".join(f"{k} {w:.3g} ({q:.3f} of the tolerance)" for k, w, q in zip(r["keys"], r["worst"], r["worst_ratio"]))
            + (" PASSES" if r["passes"] else " FAILS")
        )


class Augmenter:
    """The trainer's hook: (2B, C, D, H, W) view-major images (rows 0..B-1 T1, B..2B-1 FLAIR; channel 0 the scan,
    channel 1 its residual when C is 2) -> a new tensor, each row with its own intensity draw and, with a residual
    channel, its residual recomputed from the new scan."""

    def __init__(self, gamma, bias, blur, noise, seed, device, residual=None):
        self.settings = {"gamma": float(gamma), "bias": float(bias), "blur": float(blur), "noise": float(noise)}
        self.residual = residual
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(int(seed))

    def __call__(self, x):
        if x.shape[1] not in (1, 2):
            raise ValueError(f"expected one or two channels, got {x.shape[1]}")
        if x.shape[1] == 2 and self.residual is None:
            raise ValueError("the batch has a residual channel but no Residual was given")
        scan = x[:, 0]
        new = intensity(scan, scan != 0, generator=self.generator, **self.settings)
        if x.shape[1] == 1:
            return new.unsqueeze(1)
        views = (torch.arange(len(x), device=x.device) >= len(x) // 2).long()
        return torch.stack([new, self.residual(new, views)], 1)

    def line(self):
        s = self.settings
        return (f"augmentation per row: gamma exp(U(-{s['gamma']:g}, {s['gamma']:g})), brightness field SD {s['bias']:g} "
                f"on a {GRID}^3 grid, blur SD U(0, {s['blur']:g}) voxels, noise {s['noise']:g} brain SDs; then z-scored")
