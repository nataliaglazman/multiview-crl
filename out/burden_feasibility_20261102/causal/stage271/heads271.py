"""Stage 271's pairwise heads (rules: causal/stage271/NOTES.md). No labels.

For every pair of parcels (i, j) one head pair: f_A on parcel i's input, f_B on parcel j's, each an MLP
(in -> HIDDEN -> HIDDEN -> d, SiLU), trained together on the training subjects with the recipe's InfoNCE (temperature
.1, cosine on codes standardized per batch, the other side's codes as negatives, both directions) plus ALIGN times the
mean squared difference of the two sides' per-batch-standardized codes (the stage's method H; ALIGN 0 is method I,
InfoNCE alone). The two sides always
see different modalities: each step and subject, side A gets parcel i's T1 or FLAIR input at random and side B parcel
j's other one, so nothing a modality's scan adds (style) is shared. Full batch (every training subject every step),
Adam. All pairs train at once as one batched model; each pair has its own weights and its own loss, so pairs do not
interact (the summed loss gives each pair exactly its own gradient).
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

HIDDEN = 128
TEMPERATURE = 0.1
LR = 1e-3
STEPS = 3000
ALIGN = 10.0  # fixed from the toy before the rules (NOTES item 7)


class PairHeads(torch.nn.Module):
    """2 sides x P pairs of MLPs; outputs padded to the widest pair, unused units masked to zero."""

    def __init__(self, pairs, in_dim, widths, seed, hidden=HIDDEN):
        super().__init__()
        g = torch.Generator().manual_seed(int(seed))
        self.widths = list(widths)
        dmax = max(self.widths)

        def linear(i, o):  # torch.nn.Linear's default init: U(-1/sqrt(i), 1/sqrt(i)) for weights and bias
            bound = 1.0 / math.sqrt(i)
            w = (torch.rand(2, pairs, i, o, generator=g) * 2 - 1) * bound
            b = (torch.rand(2, pairs, 1, o, generator=g) * 2 - 1) * bound
            return torch.nn.Parameter(w), torch.nn.Parameter(b)

        self.w1, self.b1 = linear(in_dim, hidden)
        self.w2, self.b2 = linear(hidden, hidden)
        self.w3, self.b3 = linear(hidden, dmax)
        mask = torch.zeros(pairs, dmax)
        for p, d in enumerate(self.widths):
            mask[p, :d] = 1.0
        self.register_buffer("mask", mask)

    def forward(self, x):
        """x: (2, P, n, in) -> (2, P, n, dmax), masked."""
        h = F.silu(torch.matmul(x, self.w1) + self.b1)
        h = F.silu(torch.matmul(h, self.w2) + self.b2)
        return (torch.matmul(h, self.w3) + self.b3) * self.mask[None, :, None, :]


def infonce(out, mask, temperature=TEMPERATURE):
    """Per pair: standardize each unit over the batch, L2-normalize rows over the pair's units, symmetric InfoNCE.
    out: (2, P, n, dmax); returns (P,) losses."""
    m = mask[None, :, None, :]
    mu = out.mean(2, keepdim=True)
    sd = out.std(2, keepdim=True).clamp_min(1e-6)
    z = (out - mu) / sd * m
    z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    logits = torch.matmul(z[0], z[1].transpose(1, 2)) / temperature  # (P, n, n)
    target = torch.arange(logits.shape[1], device=logits.device)
    p, n = logits.shape[:2]
    rows = F.cross_entropy(logits.reshape(p * n, n), target.repeat(p), reduction="none").view(p, n).mean(1)
    cols = F.cross_entropy(logits.transpose(1, 2).reshape(p * n, n), target.repeat(p), reduction="none").view(p, n).mean(1)
    return 0.5 * (rows + cols)


def alignment(out, mask):
    """Per pair: the mean over subjects and the pair's units of the squared difference of the two sides' codes, each
    unit standardized over the batch (2 (1 - correlation), averaged over units). out: (2, P, n, dmax) -> (P,)."""
    m = mask[None, :, None, :]
    z = (out - out.mean(2, keepdim=True)) / out.std(2, keepdim=True).clamp_min(1e-6) * m
    return ((z[0] - z[1]) ** 2).sum(-1).mean(-1) / mask.sum(1)


def loss_fn(out, mask, align=ALIGN, temperature=TEMPERATURE):
    loss = infonce(out, mask, temperature)
    return loss + align * alignment(out, mask) if align else loss


def train(inputs, pair_list, widths, seed, device, steps=STEPS, lr=LR, hidden=HIDDEN, temperature=TEMPERATURE,
          rows=None, log_every=0, align=ALIGN):
    """Fit one head pair per (i, j) in ``pair_list``. inputs: {parcel: (2, n, in)} float32 arrays (T1, FLAIR rows,
    already standardized); ``rows`` limits training to those subjects. Returns (model, final per-pair losses)."""
    names = sorted({c for p in pair_list for c in p})
    idx = {c: k for k, c in enumerate(names)}
    x_all = torch.from_numpy(np.stack([inputs[c] for c in names]).astype(np.float32)).to(device)  # (C, 2, n, in)
    if rows is not None:
        x_all = x_all[:, :, torch.as_tensor(np.asarray(rows), device=device)]
    n, in_dim = x_all.shape[2], x_all.shape[3]
    ai = torch.tensor([idx[i] for i, _ in pair_list], device=device)
    bi = torch.tensor([idx[j] for _, j in pair_list], device=device)
    model = PairHeads(len(pair_list), in_dim, widths, seed, hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator(device=device).manual_seed(int(seed) + 7919)
    ar = torch.arange(n, device=device)
    losses = None
    for step in range(steps):
        v = torch.randint(0, 2, (len(pair_list), n), generator=g, device=device)  # side A's modality per pair, subject
        xa = x_all[ai[:, None], v, ar[None, :]]  # (P, n, in)
        xb = x_all[bi[:, None], 1 - v, ar[None, :]]
        loss = loss_fn(model(torch.stack([xa, xb])), model.mask, align, temperature)
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        opt.step()
        losses = loss.detach()
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(f"  step {step} loss median {losses.median().item():.3f} max {losses.max().item():.3f}", flush=True)
    return model, losses.cpu().numpy()


def untrained(inputs, pair_list, widths, seed, device, hidden=HIDDEN):
    """The heads at their start (the floor)."""
    in_dim = np.asarray(next(iter(inputs.values()))).shape[-1]
    return PairHeads(len(pair_list), in_dim, widths, seed, hidden).to(device)


@torch.no_grad()
def embed(model, inputs, pair_list, device):
    """Each pair's head outputs on every subject of ``inputs`` ({parcel: (2, n, in)}): (P, side, view, n, d_p) as a
    list of arrays [P][side][view] -> (n, d)."""
    out = []
    for p, (i, j) in enumerate(pair_list):
        d = model.widths[p]
        row = []
        for side, c in enumerate((i, j)):
            x = torch.from_numpy(np.asarray(inputs[c], np.float32)).to(device)  # (2, n, in)
            h = F.silu(torch.matmul(x, model.w1[side, p]) + model.b1[side, p])
            h = F.silu(torch.matmul(h, model.w2[side, p]) + model.b2[side, p])
            y = torch.matmul(h, model.w3[side, p]) + model.b3[side, p]
            row.append([y[v, :, :d].cpu().numpy().astype(np.float64) for v in range(2)])
        out.append(row)
    return out
