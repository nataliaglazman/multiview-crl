"""Stage 265, described only (rules in causal/stage265/NOTES.md): in a tail arm's exported code, how much of each view's
variance over the new subjects (validation and test) comes from the TailCode branch. The code is the linear map's part
L plus the branch's part B (tail map of the gauged TailCode features, the gauge recomputed over the clean training
images as the export does). Per view: share = sum of B's unit variances / sum of the code's; B's and L's shares; and
the units' median correlation of B with L. Aggregates only.

  python tailshare265.py OUT_JSON RUN BANK

Run with this folder first on PYTHONPATH (warm is this stage's copy), then stage90 and the stage root.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

import export265
import warm


def parts(model, pool, bank, device, batch=32):
    """Per view, (L, B) over every subject of ``bank``: the linear map's part and the branch's part of the code."""
    out = [([], []), ([], [])]
    model.eval()
    pool.eval()
    with torch.no_grad():
        for start in range(0, len(bank), batch):
            maps = model._encode(bank.images(np.arange(start, min(start + batch, len(bank))), device), 2, None)
            for view, part in enumerate(maps.chunk(2)):
                linear = pool.encoders[view].linear(part)
                branch = pool.pooled_view(part, view, update=False) - linear  # the code, less the linear map's part
                out[view][0].append(linear.double().cpu().numpy())
                out[view][1].append(branch.double().cpu().numpy())
    return [(np.concatenate(a), np.concatenate(b)) for a, b in out]


def shares(linear, branch):
    code = linear + branch
    total = code.var(0).sum()
    lc, bc = linear - linear.mean(0), branch - branch.mean(0)
    denom = np.sqrt((lc**2).sum(0) * (bc**2).sum(0))
    r = np.where(denom > 0, (lc * bc).sum(0) / np.where(denom > 0, denom, 1), np.nan)
    return {"branch_share": float(branch.var(0).sum() / total), "linear_share": float(linear.var(0).sum() / total),
            "median_r": float(np.nanmedian(r)) if np.isfinite(r).any() else None, "subjects": int(len(code))}


def main():
    out, run, root = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    device = warm.pick_device()
    report, model, pool, residual, step = export265.load(run, device)
    if not hasattr(pool, "tail_maps"):
        raise SystemExit(f"{run} has no TailCode branch")
    t1key = report["args"]["t1key"]
    train = warm.Bank(root, "train", t1key, None, residual, real=True)
    fresh = warm.recalibrated_pool(model, pool, train, device)  # as adni_width.export gauges the code
    rows = {}
    for split in ("val", "test"):
        bank = warm.Bank(root, split, t1key, None, residual, real=True)
        for view, (linear, branch) in enumerate(parts(model, fresh, bank, device)):
            rows.setdefault(view, []).append((linear, branch))
    result = {"run": run.name, "step": step}
    for view, name in enumerate(("T1", "FLAIR")):
        linear = np.concatenate([a for a, _ in rows[view]])
        branch = np.concatenate([b for _, b in rows[view]])
        result[name] = shares(linear, branch)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
