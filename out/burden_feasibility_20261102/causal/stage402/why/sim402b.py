"""Extra versions of sim402.py's simulation (EXTRA.md), chosen after seeing its first results. Described only.

  python sim402b.py run OUT --variants pair08 --seeds 4010
  python sim402b.py report OUT [MAIN]
"""

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import sim402 as S

T, D = S.T, S.D
EXTRA = dict(
    pair08=dict(pair=0.8),
    people1=dict(displaced=1),
    people2=dict(displaced=2),
    steps=dict(steps=20000),
    fewer=dict(people=1121),
    base48=dict(width=48),
    crowded48=dict(extra=40, width=48),
    crowded_w1=dict(extra=40, weight=1.0),
    crowded_w025=dict(extra=40, weight=0.25),
    crowded_split=dict(extra=40, width=24, split=12),
    base_split=dict(width=24, split=12),
    crowded24=dict(extra=40, width=24),
)
SPEC = {}


def displacements(seed, n, spec):
    """sim402's, with the T1-FLAIR offsets scaled when ``pair`` is a number (their median in voxels)."""
    size = spec.get("pair")
    if not isinstance(size, float):
        return ORIGINAL(seed, n, spec)
    rng = np.random.default_rng(500_000 + seed)
    length = np.minimum(1.6 * np.exp(rng.standard_normal(n) * np.log(4.5 / 1.6) / 1.2816), 8.0) * size / 1.6
    way = rng.standard_normal((n, 3))
    flair = np.rint(way / np.linalg.norm(way, axis=1, keepdims=True) * length[:, None]).astype(int)
    return np.stack([np.zeros((n, 3), int), flair])


def train(arm, start, window, fitted, schedule, seed, spec):
    """sim402.train with another weight, or (split) the usual loss on the first numbers and the local one on the rest."""
    device, weight, split = window.device, spec.get("weight", 4.0), spec.get("split")
    nets = copy.deepcopy(start).to(device)
    model, detail = nn.ModuleList([nets]), None
    if arm == "detail":
        detail = D.DetailLoss(T.WIDTH - (split or 0), fitted).to(device)
        spots = detail.sample(len(schedule), torch.Generator(device=device).manual_seed(seed + 20000))
        model.append(detail)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, fused=device.type == "cuda")
    still, kept = S.crop(window)[:, :, None].contiguous(), []
    for step, rows in enumerate(schedule.unbind()):
        optimizer.zero_grad(set_to_none=True)
        z = [net(scan) for net, scan in zip(nets, still[:, rows].unbind())]
        apart = split if split and detail is not None else None
        main = T.global_match([c[:, :apart] for c in z])
        local = detail([c[:, split or 0 :] for c in z], rows, spots[step]) if detail is not None else main.new_zeros(())
        (main + weight * local).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        kept.append(torch.stack((main.detach(), local.detach())))
    if detail is not None and split:
        heads = detail.heads
        for i, h in enumerate(heads):  # so that the local loss can be read from the whole code
            whole = nn.Linear(T.WIDTH, h.out_features).to(device)
            with torch.no_grad():
                whole.weight.zero_()
                whole.weight[:, split:] = h.weight
                whole.bias.copy_(h.bias)
            heads[i] = whole
    return nets, detail, torch.stack(kept).cpu().numpy()


ORIGINAL = S.displacements


def main():
    what, out = sys.argv[1], Path(sys.argv[2])
    rest = sys.argv[3:]
    if what == "report":
        S.VARIANTS = {k: v for k, v in S.VARIANTS.items()} | EXTRA
        for extra in rest:  # the main simulation's runs beside them
            for f in Path(extra).glob("*.json"):
                if not (out / f.name).exists():
                    (out / f.name).symlink_to(f.resolve())
        return S.report(out)
    names = rest[rest.index("--variants") + 1 : rest.index("--seeds") if "--seeds" in rest else None]
    seeds = [int(x) for x in rest[rest.index("--seeds") + 1 :]] if "--seeds" in rest else list(S.B.SEEDS)
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.allow_tf32 = False
    S.displacements, S.train, S.VARIANTS = displacements, train, S.VARIANTS | EXTRA
    whole, anatomy = S.volumes()
    for name in names:
        T.WIDTH = EXTRA[name].get("width", 12)
        for seed in seeds:
            path = out / f"{name}_{seed}.json"
            if path.exists():
                continue
            row = S.one(whole, anatomy, seed, name, torch.device("cuda"))
            path.write_text(json.dumps(row, allow_nan=False))
            print(time.strftime("%H:%M:%S"), name, seed, {k: [round(x, 3) for x in np.min(v["r2"], 0)] for k, v in row["arms"].items()},
                  "s", [round(v["seconds"]) for v in row["arms"].values()], flush=True)


if __name__ == "__main__":
    main()
