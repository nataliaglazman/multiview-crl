"""Stage 170's gate cost, fixed before submission by a label-free calibration (rules in HANDOFF section 6, written
9 Dec 22:43): on the reference arm's seed-166 model, for each parcel and each of its 8 block units, the increase in
that parcel's InfoNCE when the unit's standardized column is zeroed (gated_loss with that gate at 0; with every block
gate at 1 it is the recipe's loss), averaged over 20 training batches drawn as that arm draws them (whole-code
neighbourhoods, or each parcel's own with --parcel-batches; samplers seeded 170) with its augmentation (generator 170).
The model is in training mode, as the loss sees it, with TailCode's running statistics left alone (update=False) and
no gradient. lambda is the median of the 128 increases. No label is read.

    python calibrate_cost.py RUN OUT_JSON [--checkpoint model.pt] [--batches 20] [--device cuda] [--parcels FILE]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

import parcel_warm as P

C = P.C
SEED = 170


def run(run_dir, out, checkpoint="model.pt", batches=20, device="cuda", parcels=None):
    import data.cluster_batches as cb

    warm = C.load_warm()
    report = json.loads((Path(run_dir) / "report.json").read_text())
    r = report["args"]
    if report.get("gates") or report.get("readout", "tail") != "tail":
        raise SystemExit("the calibration reads a stage 167 (reference) run")
    a = argparse.Namespace(bank=r["bank"], parcels=str(parcels or r["parcels"]), key=r["key"], jitter=float(r["jitter"]),
                           rotate=float(r["rotate"]))
    names, masks, margin = P.setup(a)
    if names != report["parcels"] or P.masks_sha256(a.parcels) != report["masks_sha256"]:
        raise SystemExit("the parcels differ from the run's")
    units = int(report["units"])
    args, model, pools, box = P.build(warm, int(r["seed"]), units, r["t1key"], a.bank, device, names, masks, margin)
    state = torch.load(Path(run_dir) / checkpoint, map_location=device)
    model.load_state_dict(state["model"])
    pools.load_state_dict(state["pools"])
    masks_t = P.mask_tensors(names, masks, device)
    bank = warm.Bank(a.bank, "train", r["t1key"], residual=True)
    code = P.codes(model, pools, bank, device, names, masks_t, box, units)
    count = int(r["code_neighbours"])
    parcel_batches = bool(report.get("parcel_batches"))
    if parcel_batches:
        samplers = P.parcel_samplers(P.parcel_neighbours(code, names, units, count), args.batch_size, SEED, 0)
        draws = [iter(s) for s in samplers]
    else:
        sampler = iter(cb.NeighbourhoodBatchSampler(cb.nearest_neighbours(np.concatenate(code, 1), count),
                                                    args.batch_size, SEED, 0.0))
    aug = np.random.default_rng(SEED)
    sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
    latent = next(iter(pools.values())).head[-1].out_features
    base_gate = torch.zeros(latent, device=device)
    base_gate[:units] = 1
    gains = np.zeros((batches, len(names), units))
    base = np.zeros((batches, len(names)))
    model.train()
    pools.train()
    with torch.no_grad():
        for t in range(batches):
            if parcel_batches:
                crops = {}
                for i, (c, m) in enumerate(zip(names, masks_t)):
                    x = bank.images(np.asarray(next(draws[i])), device)
                    crops.update(P.cut(x, [c], [m], box, warm, a.jitter, a.rotate, aug))
            else:
                x = bank.images(np.asarray(next(sampler)), device)
                crops = P.cut(x, names, masks_t, box, warm, a.jitter, a.rotate, aug)
            for i, c in enumerate(names):
                image, seen = crops[c]
                h = model._encode(image, 2, None)
                parts = [pools[c].pooled_view(hv, v, visible=sv, update=False)
                         for v, (hv, sv) in enumerate(zip(h.chunk(2), seen.chunk(2)))]
                pooled = torch.cat([pools[c].head(p) for p in parts], 0)
                full = float(P.gated_loss(pooled, base_gate, args, sim, crit))
                base[t, i] = full
                for k in range(units):
                    gate = base_gate.clone()
                    gate[k] = 0
                    gains[t, i, k] = float(P.gated_loss(pooled, gate, args, sim, crit)) - full
    mean = gains.mean(0)
    lam = float(np.median(mean))
    res = {
        "run": str(run_dir), "checkpoint": checkpoint, "step": int(state["step"]), "parcel_batches": parcel_batches,
        "batches": batches, "seed": SEED, "lambda": lam,
        "quantiles": {q: float(np.quantile(mean, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "base_loss": {c: float(base[:, i].mean()) for i, c in enumerate(names)},
        "increase": {c: [round(float(x), 5) for x in mean[i]] for i, c in enumerate(names)},
    }
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(f"lambda (median of {mean.size} unit increases) {lam:.4f}; quantiles "
          + " ".join(f"{q}: {v:.4f}" for q, v in res["quantiles"].items()))
    for i, c in enumerate(names):
        print(f"{c} base {base[:, i].mean():.3f} increases " + " ".join(f"{x:+.3f}" for x in mean[i]))
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--checkpoint", default="model.pt")
    p.add_argument("--batches", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--parcels", default=None)
    e = p.parse_args()
    sys.exit(0 if run(e.run, e.out, e.checkpoint, e.batches, e.device, e.parcels) else 1)
