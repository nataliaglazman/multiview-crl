"""Stage 406, the GPU job (rules in causal/stage406/rules_frozen.md): what six contrastive and six autoencoder whole-brain networks at 1 mm hold in their inner layers. Nothing is trained.

  python export406.py --adni A --out O [--limit SECONDS]

Networks: per seed (42, 1, 2, 3, 4, 5) the contrastive one and the autoencoder at the contrastive partner's step (c, a) and at step 20,000 (ce, ae), and their common start (u), rebuilt as the
trainer drew it: a two-channel first layer at the run's seed, one channel then cut (stage 313's warm.py: ae_arm, cut_residual_channel).
Kept for each, (2 scans, 1,552 people, numbers): code (512), last (the 13,824 numbers before it, uncut), p4 and p8 (the 4 mm and 8 mm layer averaged in stage 212's 256 whole boxes).
Gates, each stops the job: E1 the averages are right on made-up maps, against a sum over 1 mm voxels; E2 people as in stage 384; E3 every code saved earlier comes back within .001 of a unit's
spread; E5 the rebuilt starts give the matching numbers that both trainers logged at step 0; E4 every number is finite.
Files with one row a person stay in O on the cluster; report.json and the log hold group results only. Nothing is kept from an unfinished start: a pod that is started again begins anew.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import export384 as Q
from export400 import average

SPLITS, VIEWS, WINDOW = Q.SPLITS, Q.VIEWS, 192
SEEDS, END = (42, 1, 2, 3, 4, 5), 20000
STEP = {42: 16000, 1: 10000, 2: 12000, 3: 16000, 4: 12000, 5: 16000}  # the contrastive runs' own stops (stages 290 and 338)
RUN = "adni_n4_192_codebatch_predict0_c512_20k_j3_{}5_scanonly_s{}"
KINDS = {"c": ("aeenc", False), "a": ("aerecon", False), "ce": ("aeenc", True), "ae": ("aerecon", True), "u": (None, None)}
RUNS = [f"{k}{s}" for k in KINDS for s in SEEDS]
LEVELS = {"p4": 4, "p8": 8}
CODE_TOL, MAP_TOL, START_TOL, BATCH = 1e-3, 1e-5, 1e-3, 16


def split_name(run):
    kind = run.rstrip("0123456789")
    return kind, int(run[len(kind):])


def saved_file(adni, kind, seed):
    """The code saved earlier, or None."""
    loss, end = KINDS[kind]
    old, step = seed in (42, 1, 2), END if end else STEP[seed]
    if loss is None or end and not old:
        return None
    if loss == "aeenc":
        folder, name = ("stage276" if end else "stage290", f"{step // 1000}k") if old else ("stage338", str(step))
    else:
        folder, name = ("stage344" if end else "stage313") if old else "stage338", str(step)
    return adni / folder / "exports" / f"{RUN.format(loss, seed)}_step{name}.npz"


def network():
    """The trainer's FlatEncoder with a fifth convolution, one input channel."""
    from torch import nn

    layers, last = [], 1
    for wide in (16, 32, 64, 64, 64):
        layers += [nn.Conv3d(last, wide, 4, stride=2, padding=1), nn.GELU()]
        last = wide
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * (WINDOW // 32) ** 3, 512))


def start(seed):
    """The runs' common start, by the trainer's own two functions."""
    from types import SimpleNamespace

    import warm

    model = SimpleNamespace(encoder=None, encoder_v1=None)
    warm.ae_arm(model, seed, 2, WINDOW, 512, True)
    warm.cut_residual_channel(model)
    return [m.net.state_dict() for m in (model.encoder, model.encoder_v1)]


def weights_of(adni, run):
    import torch

    kind, seed = split_name(run)
    loss, end = KINDS[kind]
    if loss is None:
        return start(seed)
    step = END if end else STEP[seed]
    state = torch.load(adni / "runs" / RUN.format(loss, seed) / f"model_{step:05d}.pt", map_location="cpu", mmap=True)
    if state["step"] != step:
        raise SystemExit(f"STOP: E3: the checkpoint of {run} is of step {state['step']}, not {step}")
    state = state["model"]
    return [{k.removeprefix(p): v.clone() for k, v in state.items() if k.startswith(p)} for p in ("encoder.net.", "encoder_v1.net.")]


def boxes_1mm(small):
    """Stage 212's box of every 1 mm voxel (stage 330's to_1mm), -1 outside the brain."""
    import window330 as W

    out = np.full((WINDOW,) * 3, -1)
    for b in range(small.max() + 1):
        out[W.to_1mm(small == b)] = b
    if (out >= 0).sum() != 8 * (small >= 0).sum():
        raise SystemExit("STOP: E1: the boxes have another size at 1 mm")
    return out


def shares(labels, edge):
    """(boxes, cells): the share of each cell's cube inside each box."""
    n = labels.shape[0] // edge
    cell = np.arange(labels.shape[0]) // edge
    at = (cell[:, None, None] * n + cell[None, :, None]) * n + cell[None, None, :]
    count, on = labels.max() + 1, labels >= 0
    return (np.bincount(labels[on] * n**3 + at[on], minlength=count * n**3) / edge**3).reshape(count, -1)


def check_maps(labels, edge, weight, device):
    """E1: a constant, a ramp along each axis, eight lit boxes and a map of random numbers, against the mean over each box's 1 mm voxels of the map spread out over them."""
    import torch

    n, count = labels.shape[0] // edge, labels.max() + 1
    ramp, on = np.arange(n, dtype=float), labels >= 0
    lit = [(labels == b).reshape(n, edge, n, edge, n, edge).mean((1, 3, 5)) for b in range(0, count, max(count // 8, 1))]
    maps = np.stack([np.ones((n,) * 3), *(np.broadcast_to(ramp.reshape([-1 if i == k else 1 for i in range(3)]), (n,) * 3) for k in range(3)), *lit, np.random.default_rng(406).random((n,) * 3)])
    got = average(torch.as_tensor(maps[None], dtype=torch.float32, device=device), weight)[0].cpu().numpy()
    size = np.bincount(labels[on], minlength=count)
    want = np.stack([np.bincount(labels[on], weights=np.repeat(np.repeat(np.repeat(m, edge, 0), edge, 1), edge, 2)[on], minlength=count) / size for m in maps], axis=1)
    return float(max((np.abs(got - want) / np.maximum(np.abs(want), 1)).max(), np.abs(got[:, 0] - 1).max()))


def match(code, val):
    """The trainer's logged cross_view_code_r: the mean over the units of |r| between the two scans, on the 275 validation people."""
    one, two = (x[val].astype(np.float64) for x in code)
    r = ((one - one.mean(0)) * (two - two.mean(0))).mean(0) / (one.std(0) * two.std(0))
    return float(np.nanmean(np.abs(r)))


def main():
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--adni", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=float, default=2700)
    a = p.parse_args()
    job, device = Q.Job(a), "cuda" if torch.cuda.is_available() else "cpu"
    job.report = {"stage": 406, "gates": {}}
    job.note(f"on {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}, torch {torch.__version__}; {job.before:.0f} s in earlier starts")
    ids = [np.load(job.adni / f"bank_n4_192/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS]
    everyone, sizes = np.concatenate(ids), [len(x) for x in ids]
    if not np.array_equal(np.load(job.adni / "stage384/ids.npy").astype(str), everyone):
        job.stop("E2: other people than stage 384's, or another order")
    np.save(job.out / "ids.npy", everyone)
    val = slice(sizes[0], sizes[0] + sizes[1])
    labels = boxes_1mm(np.load(job.adni / "stage212/parcels212.npz")["GEO256"])
    weight, far_map = {}, 0.0
    for k, edge in LEVELS.items():
        weight[k] = torch.as_tensor(shares(labels, edge), dtype=torch.float32, device=device)
        far_map = max(far_map, check_maps(labels, edge, weight[k], device))
    if not far_map <= MAP_TOL:
        job.stop(f"E1: the averages are {far_map:.1e} off on made-up maps")
    job.note(f"E1 passes: {far_map:.1e}")
    nets = {}
    for run in RUNS:
        nets[run] = []
        for w in weights_of(job.adni, run):
            net = network()
            net.load_state_dict(w)
            nets[run].append(net.to(device).eval())
    job.note(f"{len(nets)} networks loaded")
    n, count = len(everyone), labels.max() + 1
    wide = {"code": 512, "last": 64 * (WINDOW // 32) ** 3, "p4": count * 32, "p8": count * 64}
    got = {run: {k: np.empty((2, n, w), np.float32) for k, w in wide.items()} for run in RUNS}
    for v, view in enumerate(VIEWS):
        todo = [(s, i, min(i + BATCH, m), sum(sizes[:j]) + i) for j, (s, m) in enumerate(zip(SPLITS, sizes)) for i in range(0, m, BATCH)]
        banks = {s: np.load(job.adni / f"bank_n4_192/{s}_{view}.npy", mmap_mode="r") for s in SPLITS}
        if any(banks[s].shape != (m, WINDOW, WINDOW, WINDOW) for s, m in zip(SPLITS, sizes)):
            job.stop("the scans have another shape")
        with ThreadPoolExecutor(8) as pool, torch.no_grad():
            ahead = [pool.submit(lambda t: np.array(banks[t[0]][t[1] : t[2]]), t) for t in todo[:8]]
            for j, (s, i, end, row) in enumerate(todo):
                if j + 8 < len(todo):
                    ahead.append(pool.submit(lambda t: np.array(banks[t[0]][t[1] : t[2]]), todo[j + 8]))
                x = torch.from_numpy(ahead[j].result()).to(device).float()[:, None]
                ahead[j] = None
                here = slice(row, row + len(x))
                for run in RUNS:
                    net = nets[run][v]
                    four = net[:4](x)
                    eight = net[4:6](four)
                    last = net[6:11](eight)
                    for k, m in (("p4", average(four, weight["p4"]).flatten(1)), ("p8", average(eight, weight["p8"]).flatten(1)), ("last", last), ("code", net[11:](last))):
                        got[run][k][v, here] = m.cpu().numpy()
                if j % 25 == 0:
                    job.on_time()
                    job.note(f"{view} {j + 1} of {len(todo)}")
    gaps, starts = {}, {}
    for run in RUNS:
        kind, seed = split_name(run)
        if not all(np.isfinite(x).all() for x in got[run].values()):
            job.stop(f"E4: {run} is not finite")
        path = saved_file(job.adni, kind, seed)
        if path is not None:
            with np.load(path) as d:
                saved, who = np.concatenate([d[f"code_{s}"] for s in SPLITS], axis=1), np.concatenate([d[f"ids_{s}"].astype(str) for s in SPLITS])
            if not np.array_equal(who, everyone):
                job.stop(f"E2: the saved code of {run} holds other people, or another order")
            gaps[run] = float((np.abs(got[run]["code"] - saved) / np.maximum(saved.std(1, keepdims=True), 1e-12)).max())
            if not gaps[run] <= CODE_TOL:
                job.stop(f"E3: {run} gives its saved code only within {gaps[run]:.1e} of a unit's spread")
        if kind == "u":
            logged = [json.loads((job.adni / "runs" / RUN.format(loss, seed) / "report.json").read_text())["history"][0] for loss in ("aeenc", "aerecon")]
            there, here = [x["heldout"]["cross_view_code_r"] for x in logged], match(got[run]["code"], val)
            starts[run] = max(abs(here - x) for x in there)
            if any(x["step"] != 0 for x in logged) or not starts[run] <= START_TOL:
                job.stop(f"E5: the rebuilt start of seed {seed} matches its scans at {here:.4f}, the trainers logged {there}")
    for run in RUNS:
        Q.put(job.out / f"{run}.npz", **got[run])
    job.report["gates"] = {"E1 made-up maps, largest distance": far_map, "E2 people": "the same", "E3 largest gap to the saved codes, of a unit's spread": gaps, "E4 finite": True,
                           "E5 rebuilt starts, distance to the logged match between scans": starts}
    job.report["steps"], job.report["seconds"] = {r: 0 if r[0] == "u" else END if KINDS[split_name(r)[0]][1] else STEP[split_name(r)[1]] for r in RUNS}, round(job.spent())
    (job.out / "report.json").write_text(json.dumps(job.report, indent=1))
    job.note(f"gates pass: {job.report['gates']}")
    print("EXPORT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
