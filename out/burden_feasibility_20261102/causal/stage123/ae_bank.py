"""Stage 123 (rules in HANDOFF section 6, written 4 Dec about 11:35, before any result): a reconstruction baseline on a
synthetic bank, with the recipe's encoder.

The encoder is warm.py's, built as code_audit.load_run rebuilds a run: T.build_encoder(warm.run_args()) seeded with the
run's seed, widened for the residual channel, and TailCode pooling (--pool tail) whose head's first N outputs are the
code. So `causal_bundle.py --untrained` rebuilds exactly this run's starting encoder as its floor. One decoder per view
rebuilds that view's scan (channel 0) from its own N units: a linear map to 64 x 4^3, then four stride-2 transposed
convolutions to 64^3. Loss: squared error weighted 1.1 where the scan is non-zero and .1 elsewhere, averaged within each
subject. AdamW at warm.py's lr (1e-4), batches of 32 subjects drawn uniformly, no jitter and no contrastive term.

The run is saved in warm.py's format: RUN/model.pt holds "model" and "pool" (and "decoders"), RUN/report.json the
arguments the scoring tools read and each eval's losses, and the log ends in DONE. So causal_bundle.py, pool_check.py,
style_audit.py and the causal benchmark read it unchanged. warm.py is imported read-only (PYTHONPATH must hold the
experiment folder).

    python ae_bank.py BANK RUN STEPS EVERY --content-units N --seed S [--t1key t1_04] [--device cuda]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import warm

T = warm.T


class Decoder(nn.Module):
    """N units -> 64^3: a linear map to 64 x 4^3, then four stride-2 transposed convolutions."""

    def __init__(self, units):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(units, 64 * 4**3), nn.GELU(), nn.Unflatten(1, (64, 4, 4, 4)),
            nn.ConvTranspose3d(64, 64, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(64, 32, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(32, 16, 4, stride=2, padding=1), nn.GELU(),
            nn.ConvTranspose3d(16, 1, 4, stride=2, padding=1),
        )

    def forward(self, z):
        return self.net(z)


def weighted(rebuilt, target):
    """The ADNI baselines' loss: squared error weighted 1.1 where the scan is non-zero and .1 elsewhere, per subject."""
    weight = (target != 0).to(target.dtype) + 0.1
    return (((rebuilt - target).square() * weight).flatten(1).sum(1) / weight.flatten(1).sum(1)).mean()


def build(bank, units, seed, residual=True):
    """The encoder and TailCode in code_audit.load_run's order and seeding, so its untrained floor is this start."""
    args = warm.run_args()
    torch.manual_seed(seed)
    model = T.build_encoder(args)
    if residual:
        warm.widen_input(model)
    pool = warm.TailCode(warm.interior_cells(bank), latent=units + args.latent_dim - args.content_channels,
                         thresholds=warm.TailCode.THRESHOLDS, gauge="batch", units=units, regional=False)
    pool.main = units
    return args, model, pool


def reconstruction(model, pool, decoders, x, units):
    """The two views' losses for a view-major batch (T1 rows, then FLAIR rows)."""
    code = pool(model._encode(x, 2, None))[:, :units]
    return [weighted(dec(z), target) for dec, z, target in zip(decoders, code.chunk(2), x[:, :1].chunk(2))]


@torch.no_grad()
def validation(model, pool, decoders, bank, units, device, batch=32):
    states = [(m, m.training) for m in (model, pool, decoders)]
    for m, _ in states:
        m.eval()
    total, n = np.zeros(2), 0
    for start in range(0, len(bank), batch):
        indices = np.arange(start, min(start + batch, len(bank)))
        losses = reconstruction(model, pool, decoders, bank.images(indices, device), units)
        total += len(indices) * np.array([float(v) for v in losses])
        n += len(indices)
    for m, flag in states:
        m.train(flag)
    return (total / n).tolist()


def run_args_record(a):
    """The arguments the scoring tools read, written as warm.py writes them (strings)."""
    return {
        "bank": a.bank, "out": str(a.run), "init": "cold", "steps": str(a.steps), "every": str(a.every),
        "pool": "tail", "gauge": "batch", "residual": "True", "t1key": a.t1key, "content_units": str(a.content_units),
        "remainder_units": "None", "seed": str(a.seed), "code_batches": "None", "queue": "None", "uniform": "True",
        "shared_jitter": "False", "jitter": "0", "rotate": "0", "real": "False", "test_subjects": "1000",
        "contrastive_loss_type": "none", "objective": "reconstruction (stage 123's ae_bank.py)",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bank")
    p.add_argument("run", type=Path)
    p.add_argument("steps", type=int)
    p.add_argument("every", type=int)
    p.add_argument("--content-units", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--t1key", default="t1_04")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    if a.run.exists():
        raise SystemExit(f"{a.run} exists")
    device = torch.device(a.device)
    units = a.content_units
    args, model, pool = build(a.bank, units, a.seed)
    torch.manual_seed(a.seed + 1)  # the decoders' start, drawn after the encoder's
    decoders = nn.ModuleList([Decoder(units) for _ in range(2)])
    model, pool, decoders = model.to(device), pool.to(device), decoders.to(device)
    train = warm.Bank(a.bank, "train", a.t1key, residual=True)
    val = warm.Bank(a.bank, "val", a.t1key, residual=True)
    optimizer = torch.optim.AdamW([*model.parameters(), *pool.parameters(), *decoders.parameters()], lr=args.lr)
    rng = np.random.default_rng(a.seed)
    a.run.mkdir(parents=True)
    report = {"args": run_args_record(a), "history": []}
    print(f"reconstruction baseline: {units} units, seed {a.seed}, lr {args.lr}, batch {a.batch}, {len(train)} train / "
          f"{len(val)} val subjects, interior cells {int(pool.keep.sum())}", flush=True)

    def save(step, running):
        val_losses = validation(model, pool, decoders, val, units, device)
        report["history"].append({"step": step, "loss": {"train": running, "t1": val_losses[0],
                                                         "flair": val_losses[1]}})
        (a.run / "report.json").write_text(json.dumps(report, indent=1))
        torch.save({"model": model.state_dict(), "pool": pool.state_dict(), "decoders": decoders.state_dict(),
                    "step": step}, a.run / "model.pt")
        print(f"step {step:5d} train {running if running is None else round(running, 4)} validation "
              f"T1 {val_losses[0]:.4f} FLAIR {val_losses[1]:.4f} ({time.time() - start:.0f} s)", flush=True)

    start = time.time()
    model.train()
    pool.train()
    save(0, None)
    running = []
    for step in range(1, a.steps + 1):
        x = train.images(np.sort(rng.choice(len(train), a.batch, replace=False)), device)
        loss = sum(reconstruction(model, pool, decoders, x, units))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running.append(float(loss))
        if step % a.every == 0 or step == a.steps:
            save(step, float(np.mean(running)))
            running = []
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
