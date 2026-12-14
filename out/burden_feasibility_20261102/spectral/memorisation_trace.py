"""Described only, no rule: S6's batch-32 code at s = .4, width 10, on the fixed 2,000 subjects or on fresh draws,
read at checkpoints through training. Same RNG order as resolution_sim.run, so the last checkpoint must equal the
stored S6 (fixed) and S16 (fresh) runs. Usage: python memorisation_trace.py fixed|fresh SEED OUT_DIR"""
import json
import os
import sys
import time

SPECTRAL = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/spectral"
sys.path.insert(0, SPECTRAL)

import numpy as np
import torch

import bank_like_sim as B
import resolution_sim as R
import spectral_sim as S

CHECKS = [250, 1000, 2000, 4000, 8000, 12000, 19999]


def agreement(encs, xs):
    """InfoNCE in batches of 32, and top-1 among all rows (lower direction)."""
    with torch.no_grad():
        raw = [e(x) for e, x in zip(encs, xs)]
        u = S.on_sphere(torch.stack(raw))
        sim = u[0] @ u[1].T
        diag = torch.arange(len(sim))
        top1 = min(float((sim.argmax(1) == diag).float().mean()), float((sim.argmax(0) == diag).float().mean()))
        loss = float(np.mean([float(S.infonce(S.on_sphere(torch.stack([c[i : i + 32] for c in raw])), R.TAU))
                              for i in range(0, len(raw[0]) - 31, 32)]))
    return loss, top1


def main(mode, seed, out):
    torch.set_num_threads(2)
    fixed = mode == "fixed"
    scale, width, batch, steps = 0.4, R.WIDTH, 32, R.STEPS
    R.set_scale(scale)
    x_test2k = None
    # resolution_sim.run's order from here on
    start = time.time()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    gs = [S.mixing(len(B.NAMES) + B.STYLE, s) for s in B.MIX_SEEDS]
    if fixed:
        data = torch.Generator().manual_seed(30_005)
        z_train, _ = B.content(B.TRAIN, data)
        x_train, _ = B.views(z_train, data, gs)
    encs = [B.encoder(width) for _ in range(2)]
    opt = torch.optim.Adam([p for e in encs for p in e.parameters()], lr=1e-3)
    if fixed:
        perm, pos = torch.randperm(B.TRAIN, generator=gen), 0
    draw = torch.Generator().manual_seed(R.FRESH_SEED + seed)
    rows = []
    for step in range(steps):
        if fixed:
            if pos + batch > B.TRAIN:
                perm, pos = torch.randperm(B.TRAIN, generator=gen), 0
            idx = perm[pos : pos + batch]
            pos += batch
            xs = [x[idx] for x in x_train]
        else:
            xs = R.fresh(batch, draw, gs)
        u = S.on_sphere(torch.stack([e(x) for e, x in zip(encs, xs)]))
        loss = S.infonce(u, R.TAU)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in CHECKS:
            if x_test2k is None:  # built with the run's own mixing, after training's RNG is set up
                test = torch.Generator().manual_seed(20_005)
                z_test, _ = B.content(B.TEST, test)
                x_test2k = [x[:2000] for x in B.views(z_test, test, gs)[0]]
                if not fixed:
                    held = torch.Generator().manual_seed(30_005)
                    z_train, _ = B.content(B.TRAIN, held)
                    x_train, _ = B.views(z_train, held, gs)
            r = R.read(encs, gs)
            code, ceiling = np.array(r["kernel_r2_code"]), np.array(r["kernel_r2_ceiling"])
            train_loss, train_top1 = agreement(encs, x_train)
            test_loss, test_top1 = agreement(encs, x_test2k)
            rows.append({
                "step": step,
                "ratio": (code / ceiling).min(0).round(4).tolist(),
                "kernel_r2_code": r["kernel_r2_code"],
                "complete": r["complete"],
                "train2k_loss": train_loss, "train2k_top1": train_top1,
                "test2k_loss": test_loss, "test2k_top1": test_top1,
            })
            print(mode, seed, step, round(train_loss, 3), round(test_loss, 3), round(train_top1, 3), round(test_top1, 3),
                  np.round(rows[-1]["ratio"], 2).tolist(), flush=True)
    os.makedirs(out, exist_ok=True)
    json.dump({"mode": mode, "seed": seed, "names": B.NAMES, "rows": rows, "seconds": round(time.time() - start, 1)},
              open(os.path.join(out, f"{mode}_s{seed}.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
