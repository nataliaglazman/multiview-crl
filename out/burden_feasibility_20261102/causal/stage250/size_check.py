"""Stage 250's size check (reading in NOTES.md, written before it ran): check S16's simulation on a fixed 20,000 subjects.

spectral/memorisation_trace.py's fixed arm (S6's batch-32 code at s = .4, width 10: no jitter, no code batches, no
prediction term) with TRAIN fixed training subjects in place of 2,000, everything else the same. Compare with
spectral/s16_trace.txt: on the fixed 2,000 subjects 0 of 3 codes are complete at step 20,000, on new subjects at every
step 3 of 3.

    python size_check.py OUT_DIR [--train 20000] [--seeds 0 1 2] [--threads 2]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SPECTRAL = Path(__file__).resolve().parents[2] / "spectral"
sys.path.insert(0, str(SPECTRAL))
import bank_like_sim as B  # noqa: E402
import resolution_sim as R  # noqa: E402
import spectral_sim as S  # noqa: E402
from memorisation_trace import agreement  # noqa: E402

CHECKS = (2000, 8000, 12000, 19999)
BATCH = 32


def run(seed, n_train, steps=R.STEPS, checks=CHECKS):
    """One code on n_train fixed subjects, in resolution_sim.run's random-number order; at n_train = 2,000 it is S6's."""
    R.set_scale(0.4)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    gs = [S.mixing(len(B.NAMES) + B.STYLE, s) for s in B.MIX_SEEDS]
    data = torch.Generator().manual_seed(30_005)
    z_train, _ = B.content(n_train, data)
    x_train, _ = B.views(z_train, data, gs)
    encs = [B.encoder(R.WIDTH) for _ in range(2)]
    opt = torch.optim.Adam([p for e in encs for p in e.parameters()], lr=1e-3)
    perm, pos = torch.randperm(n_train, generator=gen), 0
    test = torch.Generator().manual_seed(20_005)
    z_test, _ = B.content(B.TEST, test)
    x_test = [x[:2000] for x in B.views(z_test, test, gs)[0]]
    rows = []
    for step in range(steps):
        if pos + BATCH > n_train:
            perm, pos = torch.randperm(n_train, generator=gen), 0
        idx = perm[pos : pos + BATCH]
        pos += BATCH
        u = S.on_sphere(torch.stack([e(x[idx]) for e, x in zip(encs, x_train)]))
        loss = S.infonce(u, R.TAU)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in checks:
            r = R.read(encs, gs)
            ratio = (np.array(r["kernel_r2_code"]) / np.array(r["kernel_r2_ceiling"])).min(0)
            train_loss, train_top1 = agreement(encs, [x[:2000] for x in x_train])
            test_loss, test_top1 = agreement(encs, x_test)
            rows.append(
                {
                    "step": step,
                    "complete": bool(r["complete"]),
                    "ratio": ratio.round(4).tolist(),
                    "kernel_r2_code": r["kernel_r2_code"],
                    "train2k_loss": train_loss,
                    "test2k_loss": test_loss,
                    "train2k_top1": train_top1,
                    "test2k_top1": test_top1,
                }
            )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--train", type=int, default=20_000)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    last = []
    for seed in a.seeds:
        start = time.time()
        rows = run(seed, a.train)
        (a.out / f"fixed{a.train}_s{seed}.json").write_text(
            json.dumps({"train": a.train, "seed": seed, "names": B.NAMES, "rows": rows}, indent=1)
        )
        for r in rows:
            print(
                f"{a.train} subjects s{seed} step {r['step']:5d} {'complete' if r['complete'] else 'incomplete'} "
                f"top-1 train {r['train2k_top1']:.3f} test {r['test2k_top1']:.3f} loss {r['train2k_loss']:.3f} "
                f"{r['test2k_loss']:.3f} ratio {np.round(r['ratio'], 2).tolist()}",
                flush=True,
            )
        last.append(rows[-1])
        print(f"   s{seed}: {time.time() - start:.0f} s", flush=True)
    done = sum(r["complete"] for r in last)
    print(f"complete at the last step: {done} of {len(last)}")


if __name__ == "__main__":
    main()
