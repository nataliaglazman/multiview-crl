import sys, warnings, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
D = "out/burden_feasibility_20261102"
sys.path[:0] = [f"{D}/causal/stage283", f"{D}/causal/stage278"]
import effect as E, spot as S
RADII = (0.1, 0.09, 0.08, 0.07, 0.06, 0.05)
SIZES = {"train": 2000, "val": 400, "test": 1000}

def chunk(job):
    import torch
    split, start, stop = job
    torch.set_num_threads(1)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds, _ = E.dataset(split, SIZES[split], {}, None)
        r = ds._inner.renderer
        real = r.render_structure
        kept = {}
        def structure(*a, **k):
            tissue, load = real(*a, **k)
            kept["tissue"] = tissue
            return tissue, load
        r.render_structure = structure
        spacing = 2.0 / (r.res - 1)
        for i in range(start, stop):
            ds[i]
            white = kept["tissue"].numpy() == 2
            row = {"split": split, "i": i, "white": int(white.sum())}
            for radius in RADII:
                try:
                    lesion, voxel = S.place(white, spacing, r.lesion_radius, radius)
                    row[str(radius)] = [int(v) for v in voxel]
                    row["lesion"] = [int(v) for v in lesion]
                except S.SpotPlacementError:
                    row[str(radius)] = None
            rows.append(row)
    return rows

if __name__ == "__main__":
    jobs = []
    for split, n in SIZES.items():
        step = n // 12
        jobs += [(split, s, min(s + step, n)) for s in range(0, n, step)]
    rows = []
    with ProcessPoolExecutor(6) as pool:
        for part in pool.map(chunk, jobs):
            rows += part
    json.dump(rows, open(sys.argv[1], "w"))
    print("subjects", len(rows))
    for radius in RADII:
        ok = [r for r in rows if r[str(radius)] is not None]
        v = np.array([r[str(radius)] for r in ok], float); l = np.array([r["lesion"] for r in ok], float)
        vals, counts = np.unique(v, axis=0, return_counts=True)
        print(f"radius {radius}: no room {len(rows) - len(ok)} of {len(rows)}; spot voxel SD {np.sqrt(v.var(0).sum()):.1f} voxels, most common {vals[counts.argmax()].astype(int).tolist()} in {counts.max() / len(ok):.0%}; "
              f"gap to lesion min {np.linalg.norm(v - l, axis=1).min():.1f} median {np.median(np.linalg.norm(v - l, axis=1)):.1f}")
    l = np.array([r["lesion"] for r in rows if "lesion" in r], float)
    print("lesion voxel SD", round(float(np.sqrt(l.var(0).sum())), 1), "white matter voxels min/median", min(r["white"] for r in rows), int(np.median([r["white"] for r in rows])))
