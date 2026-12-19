"""Stage 267 arm V (rules in causal/stage267/NOTES.md, written 19 Dec before this code or any run): VICReg as Bardes,
Ponce and LeCun (ICLR 2022) give it in their Algorithm 1 and released code (facebookresearch/vicreg, main_vicreg.py),
on the two views' codes of one batch:

  invariance  the mean squared difference between the views' codes;
  variance    per view, the mean over units of relu(1 - sqrt(var + 1e-4)), var over the batch (n - 1); views averaged;
  covariance  per view, the summed squares of the off-diagonal entries of the batch covariance (codes centred, / (n - 1)),
              divided by the number of units; views summed;
  loss        25 x invariance + 25 x variance + 1 x covariance.

Torch; no random numbers.
"""

import torch
import torch.nn.functional as F

SIM, STD, COV = 25.0, 25.0, 1.0  # the paper's coefficients (main_vicreg.py's defaults)
EPS = 1e-4


def off_diagonal(m):
    """The off-diagonal entries of a square matrix, flattened (main_vicreg.py's)."""
    n, k = m.shape
    if n != k:
        raise ValueError(f"off_diagonal needs a square matrix, got {tuple(m.shape)}")
    return m.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def vicreg(z1, z2, sim=SIM, std=STD, cov=COV, eps=EPS):
    """(loss, terms) for codes z1, z2 of shape (batch, units); terms holds the unweighted invariance, variance and
    covariance terms, detached, for the log."""
    if z1.dim() != 2 or z1.shape != z2.shape or z1.shape[0] < 2:
        raise ValueError(f"vicreg needs two (batch >= 2, units) codes of one shape, got {tuple(z1.shape)}, "
                         f"{tuple(z2.shape)}")
    n, d = z1.shape
    inv = F.mse_loss(z1, z2)
    x, y = z1 - z1.mean(dim=0), z2 - z2.mean(dim=0)
    std_x, std_y = torch.sqrt(x.var(dim=0) + eps), torch.sqrt(y.var(dim=0) + eps)
    var = torch.mean(F.relu(1 - std_x)) / 2 + torch.mean(F.relu(1 - std_y)) / 2
    cov_x, cov_y = (x.T @ x) / (n - 1), (y.T @ y) / (n - 1)
    covariance = off_diagonal(cov_x).pow(2).sum().div(d) + off_diagonal(cov_y).pow(2).sum().div(d)
    loss = sim * inv + std * var + cov * covariance
    return loss, {"inv": inv.detach(), "var": var.detach(), "cov": covariance.detach()}


def covariance_floor(batch, units):
    """The least covariance term (both views) when every unit's batch variance is 1: the covariance has rank at most
    batch - 1, so its squared entries sum to at least units^2 / (batch - 1), of which the diagonal holds units."""
    return 2 * (units / (batch - 1) - 1) if units > batch - 1 else 0.0


def line():
    return (f"objective: VICReg (stage 267 V), invariance {SIM:g}, variance {STD:g}, covariance {COV:g}, eps {EPS:g}, "
            "on the code as output; the InfoNCE logged without gradient")
