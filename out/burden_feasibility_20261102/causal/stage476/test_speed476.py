"""Stage 476: the faster version of the card's random filters against the one of the check, full size, on made-up scans; and its time a step."""
import time

import numpy as np
import torch

import pairs476 as P
import pairs476_check as Q
import random418 as R

rng, size, ok = np.random.default_rng(0), (96,) * 3, True
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False   # as on the cluster's V100, which has no such shortcut
g = np.stack(np.meshgrid(*[np.linspace(-1, 1, 96)] * 3, indexing="ij"))
for name, mask in (("inside the scan", (g[0] / .72) ** 2 + (g[1] / .86) ** 2 + (g[2] / .7) ** 2 < 1), ("touching the edges", (g[0] / 1.02) ** 2 + (g[1] / .9) ** 2 + ((g[2] + .2) / .83) ** 2 < 1)):
    n = 13 * int(mask[::2, ::2, ::2].sum())
    d = dict(kind="random", shape=np.array(size), brain=np.flatnonzero(mask.ravel()), filters=R.filters(1), average=rng.normal(size=n) * .01, spread=np.full(n, .5), middle=np.zeros(n), matrix=(rng.normal(size=(n, 512)) / n**.5).astype(np.float32))
    x = torch.randn(32, 1, *size) + 2
    old, new = Q.Random(d).cuda(), P.Random(d).cuda()
    a, b = old(x.cuda()), new(x.cuda())
    raw = float((old.numbers(x[:4].cuda()) - new.numbers(x[:4].cuda())).abs().max())
    gap = float((a - b).abs().max() / a.std())
    ok &= gap < 1e-3 and raw < 1e-3
    x = x.cuda()
    for net in (old, new):
        torch.cuda.synchronize(); t = time.time()
        for _ in range(6):
            net(x), net(x)
        torch.cuda.synchronize(); print(f"{name}, {n} numbers, {'check' if net is old else 'fast'}: {(time.time() - t) / 6 * 1000:.0f} ms a step")
    print(f"  largest gap {gap:.1e} of a spread; before scaling {raw:.1e}", flush=True)
print("SAME NUMBERS" if ok else "WRONG: OTHER NUMBERS")
raise SystemExit(not ok)
