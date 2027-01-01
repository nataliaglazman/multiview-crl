"""How far each region's tissue really moves in training, from the trainer's own jitter() applied to coordinate volumes (no scans).

    python out/burden_feasibility_20261102/causal/stage330/moves330.py      # from the repo root, CLAUDE.md's PYTHONPATH; 40 s
"""
import importlib.util, sys
from pathlib import Path
import numpy as np, torch
C = Path("out/burden_feasibility_20261102/causal")
spec = importlib.util.spec_from_file_location("w", C / "stage301/warm.py"); w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
torch.set_num_threads(2)
geo = np.load(C / "stage305/geo16.npz")["GEO16"]
n, draws, rows = geo.shape[0], 60, {}
def field(shift, voxel, points, seed):
    """mean displacement in mm at the given voxel (of an n-cube) over draws: three coordinate volumes moved with the same draws"""
    out = []
    for axis in range(3):
        rng = np.random.default_rng(seed)
        ramp = torch.arange(n, dtype=torch.float32).reshape([n if a == axis else 1 for a in range(3)]).expand(n, n, n)
        got = []
        for d in range(0, draws, 10):
            x = ramp[None, None].repeat(10, 1, 1, 1, 1)
            y = w.jitter(x, shift, 3.0, rng)
            got.append(torch.stack([y[:, 0, i, j, k] - x[:, 0, i, j, k] for i, j, k in points], 1))
        out.append(torch.cat(got))
    return (torch.stack(out).pow(2).sum(0).sqrt() * voxel).numpy()  # draws x points
centres = [tuple(int(round(v)) for v in np.argwhere(geo == g).mean(0)) for g in range(16)]
er, s16 = field(3.0, 2, centres, 0), field(1.5, 2, centres, 0)
b16 = field(3.0, 1, [(48, 48, 48)], 0)[:, 0]
print("mean move of a region's centre in mm (range over the 16 regions):")
for name, x in (("ER  (2 mm, 3 voxels)", er), ("S16 (2 mm, 1.5 voxels)", s16)):
    m = x.mean(0); print(f"  {name}: {m.mean():.2f} ({m.min():.2f} to {m.max():.2f})")
print(f"  1 mm windows (3 voxels): {b16.mean():.2f}")
print("  distance of the regions' centres from the box's centre, mm:", sorted(round(2 * float(np.linalg.norm(np.array(c) - 47.5))) for c in centres))
