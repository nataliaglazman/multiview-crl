"""Stage 430's boxes, from stage 212's and by stage 156's own function; no person's data.   python boxes430.py PARCELS212 OUT
G64 and G256 are stage 212's; G1024 is the same k-means on the same voxels' coordinates with the same seed; CELL: every 8 mm cell (4 voxels a side) of which at least half lies in those voxels is a box by itself."""
import ast
import sys
from pathlib import Path

import numpy as np

source = (Path(__file__).resolve().parents[1] / "stage156/region_adni.py").read_text()
space = {"np": np}
for part in ast.parse(source).body:  # only the function and its seed: the module itself needs the cluster
    if (isinstance(part, ast.FunctionDef) and part.name == "geometric") or (isinstance(part, ast.Assign) and getattr(part.targets[0], "id", "") == "SEED"):
        exec(compile(ast.Module([part], []), "region_adni.py", "exec"), space)
geometric = space["geometric"]


def cells(domain, enough=.5):
    n, e = len(domain) // 4, 4
    held = domain.reshape(n, e, n, e, n, e).mean((1, 3, 5)) >= enough
    out = np.full(held.shape, -1, np.int16)
    out[held] = np.arange(held.sum())
    return out.repeat(e, 0).repeat(e, 1).repeat(e, 2)


if __name__ == "__main__":
    d = np.load(sys.argv[1])
    domain = d["domain"].astype(bool)
    assert (geometric(domain, 64) == d["GEO64"]).all(), "stage 212's 64 boxes do not come out again"
    out = {"G64": d["GEO64"], "G256": d["GEO256"], "G1024": geometric(domain, 1024), "CELL": cells(domain)}
    for k, x in out.items():
        size = np.bincount(x[x >= 0])
        assert x.dtype == np.int16 and size.min() > 0 and x.shape == (96,) * 3 and (k == "CELL" or ((x >= 0) == domain).all())
        print(k, "boxes", len(size), "voxels a box: median", int(np.median(size)), "smallest", size.min(), "largest", size.max(), "; a cube of the median volume has an edge of", round(2 * float(np.median(size)) ** (1 / 3), 1), "mm")
    print("share of the voxels that lie in a kept cell", round(float((out["CELL"][domain] >= 0).mean()), 4))
    np.savez_compressed(sys.argv[2], **out)
