"""Seconds and memory of the disturbances on this PC's card, on made-up scans: stage 266's look, the rewritten one, the movement.   python time442.py"""
import sys, time
from pathlib import Path
import numpy as np, torch
H = Path(__file__).resolve().parent
sys.path[:0] = [str(H), str(H.parent / "stage266")]
import augment266 as A, disturb442 as L, move442 as M
n = 128
g = torch.Generator("cuda").manual_seed(0)
x = torch.nn.functional.interpolate(torch.randn(n, 1, 12, 12, 12, generator=g, device="cuda"), size=96, mode="trilinear")
c = torch.stack(torch.meshgrid(*[torch.arange(96.0, device="cuda") - 47.5] * 3, indexing="ij"))
x = torch.where((c / torch.tensor([36.0, 44, 38], device="cuda").view(3, 1, 1, 1)).square().sum(0) < 1, x, 0)
def clock(name, f, k=5):
    f(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated(); t = []
    for _ in range(k):
        a = time.time(); f(); torch.cuda.synchronize(); t.append(time.time() - a)
    print(f"{name}: median {np.median(t):.3f} s, fastest {min(t):.3f} s for {n} scans; {(torch.cuda.max_memory_allocated() - base) / 2**20:.0f} MiB on top", flush=True)
scan = x[:, 0]
for k, v in L.STRONG.items():
    old = {k: v}
    clock(f"266 {k}", lambda: [A.intensity(p, p != 0, generator=g, **old) for p in scan.split(32)], 3)
    now = {q: 0 for q in L.STRONG} | old
    clock(f"442 {k}", lambda: [L.look(p, generator=g, **now) for p in scan.split(32)], 3)
r = np.random.default_rng(0)
clock("442 look, all four", lambda: [L.look(p, generator=g, **L.STRONG) for p in scan.split(32)])
clock("442 movement, full", lambda: M.apply(x, M.plan(n, 1, 96, r)))
d = L.Disturber(r, 100, True, L.STRONG)
clock("442 movement and look", lambda: d(x, 100), 9)
import torch.nn.functional as F
p = M.plan(n, 1, 96, r); print("resamplings", sum(len(q[1]) for q in p if q), "of", n, "scans")
y = x[:16]
theta = torch.eye(3, 4, device="cuda").repeat(16, 1, 1) + 1e-3
clock("16: affine_grid", lambda: F.affine_grid(theta, [16, 1, 96, 96, 96], align_corners=False))
grid = F.affine_grid(theta, [16, 1, 96, 96, 96], align_corners=False)
clock("16: grid_sample", lambda: F.grid_sample(y, grid, align_corners=False))
for d in (2, 3, 4):
    clock(f"16: fft and back, axis {d}", lambda: torch.fft.ifft(torch.fft.fft(y, dim=d), dim=d))
import numpy
sys.path.insert(0, "out/burden_feasibility_20261102/causal/stage442"); sys.path[:0] = ["out/burden_feasibility_20261102", "out/regional_pilot_20261028/shim", "."]
import warm
clock("128: the recipe's jitter", lambda: warm.jitter(x, 1.5, 3, r))
clock("16: the grid added up by axis", lambda: M.where_read(theta, 96))
print("equal to affine_grid within", float((M.where_read(theta, 96) - grid).abs().max()))
import time as T; a = T.time(); [M.plan(n, 1, 96, r) for _ in range(20)]; print("drawing the moves", (T.time() - a) / 20, "s")
