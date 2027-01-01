"""Stage 400, the GPU job (rules in causal/stage400/NOTES.md): averages of two inner layers of stage 330's 16 region networks in small pieces of the brain. Nothing is trained.

  python export400.py --adni A --out O [--limit SECONDS]

Pieces: stage 212's 256 boxes cut at the borders of the 16 regions, 0.5 ml or more. For every region and network, one pass over the 1,552 people's cut scans gives
  avg/{run}_{region}.npz     p4: the 4 mm layer (32 channels), p8: the 8 mm layer (64 channels), each (2 scans, people, pieces, channels)
  layers/{run}_{region}.npz  the last layer before the code, untrained seeds 1 and 2 only (stage 384 kept the others)
A cell counts with the share of its 4 (or 8) mm cube that lies inside the piece.
Gates, each stops the job: E1 the averages are right on made-up maps, against a sum over 1 mm voxels; E2 people as in stage 384; E3 the same pass gives the saved codes (for the
untrained networks, rebuilt from their seed, the saved step-0 codes) within .001 of a unit's spread; E4 every number is finite.
Files with one row a person stay in O on the cluster; report.json and the log hold group results only. Finished files are kept, so a pod that is started again goes on.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import export384 as Q

SPLITS, VIEWS, REGIONS, WINDOW = Q.SPLITS, Q.VIEWS, Q.REGIONS, Q.WINDOW
RUNS = {"c0": ("aeenc", 42), "c1": ("aeenc", 1), "c2": ("aeenc", 2), "a": ("aerecon", 42), "u0": (None, 42), "u1": (None, 1), "u2": (None, 2)}
KEEP_LAYER = ("u1", "u2")
LEVELS = {"p4": (4, 4, 32), "p8": (6, 8, 64)}  # layers of the network passed, edge of a cell in 1 mm voxels, channels
SMALLEST = 500  # mm3
CODE_TOL, MAP_TOL, BATCH = 1e-3, 1e-5, 64
Q.RUNS = RUNS  # weights_of and saved_code look a run up here


def pieces_of(big, small):
    """[(region, box, mm3, largest of its box?)] of the pieces of 0.5 ml or more, and the share of the brain's voxels lost."""
    if big.shape != small.shape or not np.array_equal(big >= 0, small >= 0):
        raise SystemExit("STOP: the two region maps do not cover the same voxels")
    size = np.zeros((small.max() + 1, big.max() + 1), int)
    inside = big >= 0
    np.add.at(size, (small[inside], big[inside]), 8)
    main = size.argmax(1)
    kept = [(int(g), int(b), int(size[b, g]), bool(main[b] == g)) for g in range(size.shape[1]) for b in range(size.shape[0]) if size[b, g] >= SMALLEST]
    if sum(p[3] for p in kept) != len(size):
        raise SystemExit("STOP: a box's largest piece is under 0.5 ml")
    return kept, 1 - sum(p[2] for p in kept) / size.sum()


def shares(labels, count, edge):
    """labels: the window's 1 mm voxels, piece number or -1. (pieces, cells): the share of each cell's cube inside each piece."""
    n = WINDOW // edge
    cell = np.arange(WINDOW) // edge
    at = (cell[:, None, None] * n + cell[None, :, None]) * n + cell[None, None, :]
    out = np.zeros((count, n**3))
    on = labels >= 0
    np.add.at(out, (labels[on], at[on]), 1 / edge**3)
    return out


def average(maps, weight):
    """(people, channels, n, n, n) and (pieces, cells) -> (people, pieces, channels)."""
    return ((maps.flatten(2) @ weight.T) / weight.sum(1)).transpose(1, 2)


def check_maps(labels, count, edge, weight, device):
    """E1: a constant, a ramp along each axis and each piece lit in turn, against the mean over the piece's 1 mm voxels of the map spread out over them. Largest distance."""
    import torch

    n = WINDOW // edge
    ramp = np.arange(n, dtype=float)
    lit = [(labels == p).reshape(n, edge, n, edge, n, edge).mean((1, 3, 5)) for p in range(count)]
    maps = np.stack([np.ones((n,) * 3), *(np.broadcast_to(ramp.reshape([-1 if i == k else 1 for i in range(3)]), (n,) * 3) for k in range(3)), *lit])
    got = average(torch.as_tensor(maps[None], dtype=torch.float32, device=device), weight)[0].cpu().numpy()
    want = np.stack([[np.repeat(np.repeat(np.repeat(m, edge, 0), edge, 1), edge, 2)[labels == p].mean() for m in maps] for p in range(count)])
    where = np.stack([[(np.argwhere(labels == p)[:, k] // edge).mean() for k in range(3)] for p in range(count)])  # the ramps once more, from the voxels' places
    return float(max(np.abs(got - want).max(), np.abs(got[:, 0] - 1).max(), np.abs(got[:, 1:4] - where).max()))


def window_labels(region, kept, small):
    """The region's window of 1 mm voxels: number of the kept piece, -1 elsewhere; and where the cut scan sits in it."""
    import window330 as W

    _, mask = W.region_mask(16, region)
    box = W.box_of(mask)
    sides = mask[box].shape
    place = tuple(slice((WINDOW - n) // 2, (WINDOW - n) // 2 + n) for n in sides)
    fine = np.full(mask.shape, -1)
    mine = [p for p in kept if p[0] == int(region[1:])]
    for i, (_, b, mm3, _) in enumerate(mine):
        here = W.to_1mm(small == b) & mask
        if here.sum() != mm3:
            raise SystemExit("STOP: E1: a piece has another size at 1 mm")
        fine[here] = i
    out = np.full((WINDOW,) * 3, -1)
    out[place] = fine[box]
    return out, place, sides, mine


def main():
    import one367
    import torch
    import window330 as W

    p = argparse.ArgumentParser()
    p.add_argument("--adni", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=float, default=1500)
    a = p.parse_args()
    job, device = Q.Job(a), "cuda" if torch.cuda.is_available() else "cpu"
    job.report = {"stage": 400, "gates": {}}
    job.note(f"on {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}, torch {torch.__version__}; {job.before:.0f} s in earlier starts")
    for d in ("avg", "layers"):
        (job.out / d).mkdir(exist_ok=True)
    ids = np.concatenate([np.load(job.adni / f"bank_n4_192/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS])
    if not np.array_equal(np.load(job.adni / "stage384/ids.npy").astype(str), ids):
        job.stop("E2: other people than stage 384's, or another order")
    np.save(job.out / "ids.npy", ids)
    small = np.load(job.adni / "stage212/parcels212.npz")["GEO256"]
    kept, lost = pieces_of(np.load(Path(W.__file__).parent / "maps330.npz")["GEO16"], small)
    job.report["pieces"] = {"kept": len(kept), "share of voxels lost": lost, "largest of their box": sum(p[3] for p in kept), "share of voxels in those": sum(p[2] for p in kept if p[3]) / (sum(p[2] for p in kept) / (1 - lost))}
    job.note(f"pieces: {job.report['pieces']}")
    np.savez(job.out / "pieces.npz", pieces=np.array([p[:3] for p in kept]), largest=np.array([p[3] for p in kept]))
    worst_map, worst_code, steps = 0.0, {}, {}
    for region in REGIONS:
        job.on_time()
        labels, place, sides, mine = window_labels(region, kept, small)
        weight = {}
        for level, (_, edge, _) in LEVELS.items():
            weight[level] = torch.as_tensor(shares(labels, len(mine), edge), dtype=torch.float32, device=device)
            far = check_maps(labels, len(mine), edge, weight[level], device)
            worst_map = max(worst_map, far)
            if not far <= MAP_TOL:
                job.stop(f"E1: the averages of {region} are {far:.1e} off on made-up maps")
        todo = [r for r in RUNS if not (job.out / f"avg/{r}_{region}.npz").exists() or r in KEEP_LAYER and not (job.out / f"layers/{r}_{region}.npz").exists()]
        if todo:
            scans = [np.concatenate([np.load(W.cut_file(job.adni / "stage330/boxes", 16, region, s, v)) for s in SPLITS]) for v in VIEWS]
            if any(x.shape != (len(ids), *sides) for x in scans):
                job.stop(f"the cut scans of {region} have another shape")
        for run in todo:
            weights, step = Q.weights_of(job.adni, run, region)
            saved, who = Q.saved_code(job.adni, run, region)
            if not np.array_equal(who, ids):
                job.stop(f"E2: the saved code of {run} {region} holds other people, or another order")
            got, last, gap = {k: [] for k in LEVELS}, [], 0.0
            for v in range(2):
                net = one367.network()
                net.load_state_dict(weights[v])
                net = net.to(device).eval()
                parts, rows, code = {k: [] for k in LEVELS}, [], []
                with torch.no_grad():
                    for i in range(0, len(ids), BATCH):
                        x = torch.from_numpy(scans[v][i : i + BATCH]).to(device).float()
                        z = torch.zeros(len(x), 1, WINDOW, WINDOW, WINDOW, device=device)
                        z[(slice(None), 0, *place)] = x
                        four = net[:4](z)
                        eight = net[4:6](four)
                        flat = net[6:9](eight)
                        for k, m in (("p4", four), ("p8", eight)):
                            parts[k].append(average(m, weight[k]).cpu().numpy())
                        code.append(net[9:](flat).cpu().numpy())
                        if run in KEEP_LAYER:
                            rows.append(flat.cpu().numpy())
                for k in LEVELS:
                    got[k].append(np.concatenate(parts[k]))
                if rows:
                    last.append(np.concatenate(rows))
                here = np.concatenate(code)
                gap = max(gap, float((np.abs(here - saved[v]) / np.maximum(saved[v].std(0), 1e-12)).max()))
            got = {k: np.stack(x).astype(np.float32) for k, x in got.items()}
            if any(x.shape != (2, len(ids), len(mine), LEVELS[k][2]) for k, x in got.items()):
                job.stop(f"{run} {region}: another shape")
            if not all(np.isfinite(x).all() for x in (*got.values(), *last)):
                job.stop(f"E4: {run} {region} is not finite")
            if not gap <= CODE_TOL:
                job.stop(f"E3: {run} {region} gives its saved code only within {gap:.1e} of a unit's spread")
            if last:
                Q.put(job.out / f"layers/{run}_{region}.npz", x=np.stack(last).astype(np.float32))
            Q.put(job.out / f"avg/{run}_{region}.npz", **got, gap=gap, step=step)
        job.note(f"{region}: {len(mine)} pieces, {len(todo)} networks")
    for run in RUNS:
        d = [np.load(job.out / f"avg/{run}_{g}.npz") for g in REGIONS]
        worst_code[run], steps[run] = max(float(x["gap"]) for x in d), [int(x["step"]) for x in d]
    job.report["gates"] = {"E1 made-up maps, largest distance": worst_map, "E2 people": "the same", "E3 largest gap to the saved code, of a unit's spread": worst_code, "E4 finite": True}
    job.report["steps"], job.report["seconds"] = steps, round(job.spent())
    (job.out / "report.json").write_text(json.dumps(job.report, indent=1))
    job.note(f"gates pass: {job.report['gates']}")
    print("EXPORT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
