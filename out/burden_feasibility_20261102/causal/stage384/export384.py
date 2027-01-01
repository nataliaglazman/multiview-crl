"""Stage 384, the GPU job (rules in causal/stage384/NOTES.md): two kinds of features of the 1,552 people's 1 mm scans, from networks that exist. Nothing is trained.

  python export384.py --adni A --nets384 DIR --nets252 DIR --out O [--limit SECONDS]

1. LAYERS: the layer before the code (64 x 6 x 6 x 6 numbers a region) of the 16 region networks: contrastive seeds 42, 1, 2, autoencoder seed 42, untrained seed 42. Gate G3: the layer
   times the last weights is the saved code within .001 of a unit's spread, every region and scan.
2. NETWORKS: five public or random ResEnc-L networks (nets384.py's four and stage 252's random twin), 4 mm level, mean over each of 256 boxes, exactly as stage 256. Gate G2: each gives
   this PC's numbers for a made-up volume; the first team's SimCLR, run again on 32 people, gives stage 256's saved features.
3. LOOKS (described only, added before any result): the codes of contrastive seed 42 and autoencoder seed 42 averaged over 8 looks, each moved as in training (stage 301's jitter: up to 3 mm
   and 3 degrees, every scan apart, fixed seed). Last, and left out if time is short.
4. AVERAGED WEIGHTS (described only, added before any result): for the contrastive seeds and the autoencoder, one network a region whose weights are the mean of the checkpoints at steps
   12,000 to 20,000; its codes. These networks have no normalisation layers, so no stored statistics.
Files with one row a person stay in O on the cluster; report.json and the log hold group results only. Finished pieces are kept, so a job that is started again goes on; the seconds of
all starts are added up, and past the limit the job stops.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

SPLITS, VIEWS, REGIONS = ("train", "val", "test"), ("t1", "flair"), tuple(f"g{i:02d}" for i in range(16))
RUNS = {"Wc_s42": ("aeenc", 42), "Wc_s1": ("aeenc", 1), "Wc_s2": ("aeenc", 2), "Wa_s42": ("aerecon", 42), "Wu_s42": (None, 42)}
RUN = "adni_n4_192_F16_{r}_codebatch_predict0_c32_20k_j3_{k}_scanonly_s{s}"
NETS = {"S": "om_simclr", "V": "om_voco", "M": "om_mae", "D": "om_s3d", "U": "resenc_twin"}  # U is dropped first if time is short
STEPS, MEANT = (12000, 14000, 16000, 18000, 20000), ("Wc_s42", "Wc_s1", "Wc_s2", "Wa_s42")
LOOKS, LOOKED, SHIFT, TURN = 8, ("Wc_s42", "Wa_s42"), 3, 3
LEVEL, SET, UNITS, WINDOW, CHUNK, AGAIN = "4mm", "GEO256", 32, 96, 128, 32
G3_TOL, G2_TOL = 1e-3, 1e-3


class Job:
    def __init__(self, a):
        self.a, self.adni, self.out, self.t0 = a, Path(a.adni), Path(a.out), time.time()
        (self.out / "pieces").mkdir(parents=True, exist_ok=True)
        (self.out / "seconds").mkdir(exist_ok=True)
        self.clock = self.out / "seconds" / f"{int(self.t0)}_{os.getpid()}"
        self.before = sum(float(f.read_text() or 0) for f in (self.out / "seconds").iterdir())
        self.report = {"stage": 384, "layers": {}, "networks": {}}

    def spent(self):
        now = time.time() - self.t0
        self.clock.write_text(f"{now:.0f}")
        return self.before + now

    def stop(self, why):
        self.report["stopped"] = why
        (self.out / "report.json").write_text(json.dumps(self.report, indent=1))
        raise SystemExit(f"STOP: {why}")

    def on_time(self):
        if self.spent() > self.a.limit:
            self.stop(f"the time limit of {self.a.limit} s is reached")

    def note(self, text):
        print(f"{text} ({self.spent():.0f} s)", flush=True)


def put(path, **arrays):
    new = path.with_name(f".{path.name}.{os.getpid()}.npz")
    np.savez(new, **arrays)
    os.replace(new, path)


# --- the layer before the code ---------------------------------------------------------------------------------------


def weights_of(adni, run, region):
    """The two views' networks' weights (T1, FLAIR); None for the untrained one."""
    import one367
    import torch

    kind, seed = RUNS[run]
    if kind is None:
        torch.manual_seed(seed)
        w = one367.network().state_dict()
        return [w, w], 0  # both views start from the same network (stage 301's ae_arm)
    if kind == "aeenc":
        step = one367.stop_of(adni, region, seed)
    else:
        step = json.loads((adni / f"stage352/curves/{region}_s{seed}.json").read_text())["partner"]
    state = torch.load(adni / "runs" / RUN.format(r=region, k=kind, s=seed) / f"model_{step:05d}.pt", map_location="cpu")["model"]
    return [{k.removeprefix(p): v for k, v in state.items() if k.startswith(p)} for p in ("encoder.net.", "encoder_v1.net.")], step


def mean_weights(adni, run, region):
    """The two views' networks with each weight averaged over STEPS."""
    import torch

    kind, seed = RUNS[run]
    out = [{}, {}]
    for step in STEPS:
        state = torch.load(adni / "runs" / RUN.format(r=region, k=kind, s=seed) / f"model_{step:05d}.pt", map_location="cpu")["model"]
        for p, w in zip(("encoder.net.", "encoder_v1.net."), out):
            for k, v in state.items():
                if k.startswith(p):
                    w[k.removeprefix(p)] = w.get(k.removeprefix(p), 0) + v.double() / len(STEPS)
    return [{k: v.float() for k, v in w.items()} for w in out]


def saved_code(adni, run, region):
    """(2, people, 32) as it was read before."""
    kind, seed = RUNS[run]
    i = REGIONS.index(region)
    if kind is None:
        path, cut = adni / "stage330/exports" / f"{RUN.format(r=region, k='aeenc', s=seed)}_step00000.npz", slice(None)
    else:
        path, cut = adni / (f"stage330/joined/F16_s{seed}.npz" if kind == "aeenc" else f"stage352/joined/Ap_s{seed}.npz"), slice(UNITS * i, UNITS * (i + 1))
    with np.load(path) as d:
        return np.concatenate([d[f"code_{s}"][:, :, cut] for s in SPLITS], axis=1), np.concatenate([d[f"ids_{s}"].astype(str) for s in SPLITS])


def layers(job, device):
    import one367
    import torch
    import window330 as W

    ids = np.concatenate([np.load(job.adni / f"bank_n4_192/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS])
    folder = job.out / "layers"
    folder.mkdir(exist_ok=True)
    (job.out / "averaged").mkdir(exist_ok=True)
    if not (job.out / "ids.npy").exists():
        np.save(job.out / "ids.npy", ids)
    for region in REGIONS:
        todo = [r for r in RUNS if not (folder / f"{r}_{region}.npz").exists()]
        means = [r for r in MEANT if not (job.out / f"averaged/{r}_{region}.npz").exists()]
        if todo or means:
            _, mask = W.region_mask(16, region)
            sides = mask[W.box_of(mask)].shape
            place = tuple(slice((WINDOW - n) // 2, (WINDOW - n) // 2 + n) for n in sides)
            scans = [np.concatenate([np.load(W.cut_file(job.adni / "stage330/boxes", 16, region, s, v)) for s in SPLITS]) for v in VIEWS]
            if any(x.shape != (len(ids), *sides) for x in scans):
                job.stop(f"the cut scans of {region} have another shape")
        for run in todo:
            job.on_time()
            weights, step = weights_of(job.adni, run, region)
            saved, who = saved_code(job.adni, run, region)
            if not np.array_equal(who, ids):
                job.stop(f"G1: the saved code of {run} {region} holds other people, or another order")
            maps, gaps = [], []
            for v in range(2):
                net = one367.network()
                net.load_state_dict(weights[v])
                net = net.to(device).eval()
                rows, code = [], []
                with torch.no_grad():
                    for i in range(0, len(ids), 64):
                        x = torch.from_numpy(scans[v][i : i + 64]).to(device).float()
                        z = torch.zeros(len(x), 1, WINDOW, WINDOW, WINDOW, device=device)
                        z[(slice(None), 0, *place)] = x
                        m = net[:9](z)  # flattened
                        rows.append(m.cpu().numpy())
                        code.append(net[9:](m).cpu().numpy())
                maps.append(np.concatenate(rows))
                gaps.append(float((np.abs(np.concatenate(code) - saved[v]) / np.maximum(saved[v].std(0), 1e-12)).max()))
            if not np.isfinite(maps).all():
                job.stop(f"{run} {region} is not finite")
            if max(gaps) > G3_TOL:
                job.stop(f"G3: the layer of {run} {region} gives its saved code only within {max(gaps):.1e} of a unit's spread")
            put(folder / f"{run}_{region}.npz", x=np.stack(maps).astype(np.float32), gap=max(gaps), step=step)
        for run in means:
            job.on_time()
            code = []
            for v, w in enumerate(mean_weights(job.adni, run, region)):
                net = one367.network()
                net.load_state_dict(w)
                net = net.to(device).eval()
                with torch.no_grad():
                    for i in range(0, len(ids), 64):
                        x = torch.from_numpy(scans[v][i : i + 64]).to(device).float()
                        z = torch.zeros(len(x), 1, WINDOW, WINDOW, WINDOW, device=device)
                        z[(slice(None), 0, *place)] = x
                        code.append(net(z).cpu().numpy())
            code = np.concatenate(code).reshape(2, len(ids), UNITS)
            if not np.isfinite(code).all():
                job.stop(f"the averaged network of {run} {region} is not finite")
            put(job.out / f"averaged/{run}_{region}.npz", x=code)
        job.note(f"layers {region}: {len(todo)} networks")
    gap = {r: max(float(np.load(folder / f"{r}_{g}.npz")["gap"]) for g in REGIONS) for r in RUNS}
    job.report["layers"] = {"largest gap to the saved code, of a unit's spread": gap, "steps": {r: [int(np.load(folder / f"{r}_{g}.npz")["step"]) for g in REGIONS] for r in RUNS}}
    job.note(f"G3 passes: {gap}")
    return ids


# --- averaged looks --------------------------------------------------------------------------------------------------


def jitter(x, shift, degrees, rng):
    """Stage 301's warm.jitter (shared=False), copied: each volume moved by its own random rigid transform."""
    import torch
    import torch.nn.functional as F

    n, size = len(x), x.shape[-1]
    theta = np.zeros((n, 3, 4))
    for i, (a, b, c) in enumerate(np.deg2rad(rng.uniform(-degrees, degrees, (n, 3)))):
        rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
        ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
        rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
        theta[i, :, :3] = rz @ ry @ rx
    theta[:, :, 3] = rng.uniform(-shift, shift, (n, 3)) * 2 / size
    grid = F.affine_grid(torch.as_tensor(theta, dtype=x.dtype, device=x.device), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def looks(job, ids, device):
    import one367
    import torch
    import window330 as W

    folder = job.out / "looks"
    folder.mkdir(exist_ok=True)
    slowest = 0.0
    for i, region in enumerate(REGIONS):
        if all((folder / f"{r}_{region}.npz").exists() for r in LOOKED):
            continue
        if job.spent() + 1.5 * max(slowest, 60) > job.a.limit:
            job.note("time is short: the averaged looks are left out")
            return
        t = time.time()
        _, mask = W.region_mask(16, region)
        sides = mask[W.box_of(mask)].shape
        place = tuple(slice((WINDOW - n) // 2, (WINDOW - n) // 2 + n) for n in sides)
        nets = {}
        for run in LOOKED:
            nets[run] = []
            for w in weights_of(job.adni, run, region)[0]:
                net = one367.network()
                net.load_state_dict(w)
                nets[run].append(net.to(device).eval())
        code = {run: np.zeros((2, len(ids), UNITS)) for run in LOOKED}
        for v, view in enumerate(VIEWS):
            scans, rng = np.concatenate([np.load(W.cut_file(job.adni / "stage330/boxes", 16, region, s, view)) for s in SPLITS]), np.random.default_rng([384, i, v])
            with torch.no_grad():
                for a in range(0, len(ids), 64):
                    x = torch.from_numpy(scans[a : a + 64]).to(device).float()
                    z = torch.zeros(len(x), 1, WINDOW, WINDOW, WINDOW, device=device)
                    z[(slice(None), 0, *place)] = x
                    for _ in range(LOOKS):
                        y = jitter(z, SHIFT, TURN, rng)
                        for run in LOOKED:
                            code[run][v, a : a + 64] += nets[run][v](y).cpu().numpy() / LOOKS
        for run in LOOKED:
            put(folder / f"{run}_{region}.npz", x=code[run].astype(np.float32))
        slowest = max(slowest, time.time() - t)
        job.note(f"looks {region}: {time.time() - t:.0f} s")
    job.report["looks"] = "complete"


# --- the public networks ---------------------------------------------------------------------------------------------


def to_4mm(net, window):
    """nets252.maps' 4 mm level without the stage after it."""
    import torch

    with torch.no_grad():
        x = net.stem["convs"](window.permute(2, 1, 0)[None, None])
        for stage in net.stages[:3]:
            for block in stage["blocks"]:
                x = block(x)
    return x[0].permute(0, 3, 2, 1)


def networks(job, ids, device):
    from concurrent.futures import ThreadPoolExecutor

    import nets252 as N
    import nets384
    import score190 as S90
    import score212 as SC2
    import score252 as Z
    import torch

    a, A = job.a, job.adni
    where = {k: Path(a.nets252 if n == "resenc_twin" else a.nets384) for k, n in NETS.items()}
    parity = {k: json.loads((where[k] / ("parity252.json" if n == "resenc_twin" else "parity384.json")).read_text()) for k, n in NETS.items()}
    old = json.loads((Path(a.nets252) / "parity252.json").read_text())
    nets, info = {}, job.report["networks"]
    for k, n in [*NETS.items(), ("O", "simclr")]:
        folder, par = where.get(k, Path(a.nets252)), parity.get(k, old)
        wrong, gap = N.check(folder, n, par, device)
        if wrong:
            job.stop(f"G2: {wrong}")
        nets[k], info[k] = N.load(folder, n, device), {"name": n, "gap on the made-up volume": gap}
        x = torch.from_numpy(N.prepared(N.phantom(), "resenc")).to(device)
        if not torch.equal(to_4mm(nets[k], x), N.maps(nets[k], "resenc", x)[LEVEL]):
            job.stop(f"the short pass of {n} is not the whole one's 4 mm level")
    job.note(f"G2, made-up volume passes: {max(v['gap on the made-up volume'] for v in info.values()):.1e}")

    bank, bank1 = A / "bank_n4_96", A / "bank_n4_192"
    if not S90.same_subjects(bank1, bank):
        job.stop("the 1 mm and 2 mm banks do not hold the same people in the same order")
    parcels = np.load(A / "stage212/parcels212.npz")
    labels, domain = parcels[SET], parcels["domain"].astype(bool)
    boxes = len(SC2.parcel_names(SET, labels))
    win = Z.Window(labels, domain, S90.grid_offsets(bank1, bank), json.loads((bank1 / "bank_meta.json").read_text())["res"], N.STEP, N.SIDES)
    at, box = (torch.from_numpy(x[LEVEL]).to(device) for x in (win.kept, win.box))
    count = torch.bincount(box, minlength=boxes).float()
    cut = tuple(slice(int(p), int(p + s)) for p, s in zip(win.start1, win.size1))

    def features(split, view, rows, keys):
        """{key: (people, boxes, 128)}, score256.averaged's arithmetic."""
        arr, got = np.load(bank1 / f"{split}_{view}.npy", mmap_mode="r"), {k: [] for k in keys}
        with ThreadPoolExecutor(8) as pool:
            for x in pool.map(lambda i: N.prepared(arr[i], "resenc")[cut].copy(), rows):
                x = torch.from_numpy(x).to(device)
                for k in keys:
                    m = to_4mm(nets[k], x).flatten(1)[:, at].half().float()
                    got[k].append((torch.zeros((len(m), boxes), device=device).index_add_(1, box, m) / count).T.cpu().numpy())
        return {k: np.stack(v) for k, v in got.items()}

    with np.load(A / "stage256/simclr_box_features.npz") as d:
        if not np.array_equal(d["ids"].astype(str), ids):
            job.stop("G1: stage 256's features hold other people, or another order")
        first = len(np.load(bank1 / "train_ids.npy", allow_pickle=True))
        there = d["features"][:, :, first : first + AGAIN].transpose(0, 2, 1, 3)  # the first 32 validation people
    gap = 0.0
    for v, view in enumerate(VIEWS):
        here = features("val", view, range(AGAIN), ["O"])["O"]
        saved = there[v].astype(np.float64)
        rounded = np.spacing(np.abs(there[v])).astype(np.float64) / 2 if there[v].dtype == np.float16 else 0.0  # stage 256 kept half precision: half a step is rounding, not a difference
        gap = max(gap, float((np.maximum(np.abs(here - saved) - rounded, 0) / saved.std((0, 1))).max()))
    info["O"]["gap to stage 256's features, 32 people, of a channel's spread"] = gap
    if not gap <= G2_TOL:
        job.stop(f"G2: the first team's SimCLR differs from its saved features by {gap:.1e} of a channel's spread")
    del nets["O"]
    job.note(f"G2, 32 people again passes: {gap:.1e}")

    pieces = [(s, v, i) for s in SPLITS for v in VIEWS for i in range(0, len(np.load(bank1 / f"{s}_ids.npy", allow_pickle=True)), CHUNK)]
    path = lambda k, s, v, i: job.out / "pieces" / f"{k}_{s}_{v}_{i:04d}.npz"
    left, drop = [p for p in pieces if any(not path(k, *p).exists() for k in NETS)], False
    for j, (s, v, i) in enumerate(left):
        job.on_time()
        n = len(np.load(bank1 / f"{s}_ids.npy", allow_pickle=True))
        keys = [k for k in NETS if not path(k, s, v, i).exists() and not (drop and k == "U")]
        t = time.time()
        got = features(s, v, range(i, min(i + CHUNK, n)), keys)
        for k, x in got.items():
            if not np.isfinite(x).all():
                job.stop(f"{k} is not finite")
            put(path(k, s, v, i), x=x)
        if job.spent() + (time.time() - t) * (len(left) - j - 1) > a.limit * 0.95 and not drop:
            drop = True
            job.note("time is short: the random network is left out from here")
        job.note(f"networks {s} {v} {i}: {len(keys)} networks, {time.time() - t:.0f} s; {len(left) - j - 1} pieces left")
    for k in NETS:
        if any(not path(k, *p).exists() for p in pieces):
            info[k]["complete"] = False
            continue
        x = np.stack([np.concatenate([np.load(path(k, *p))["x"] for p in pieces if p[1] == v]) for v in VIEWS]).transpose(0, 2, 1, 3)
        if x.shape != (2, boxes, len(ids), 128):
            job.stop(f"{k}: features of shape {x.shape}")
        put(job.out / f"features_{k}.npz", features=x, ids=ids)  # stage 375's `public` reads this form
        info[k] |= {"complete": True, "sha256": nets384.N.sha256(job.out / f"features_{k}.npz")[:12]}
    if any(not info[k]["complete"] for k in "SVMD"):
        job.stop("a public network is not complete")
    job.note("networks done")


def main():
    import torch

    p = argparse.ArgumentParser()
    for f in ("--adni", "--nets384", "--nets252", "--out"):
        p.add_argument(f, required=True)
    p.add_argument("--limit", type=float, default=10200)
    a = p.parse_args()
    job, device = Job(a), "cuda" if torch.cuda.is_available() else "cpu"
    job.note(f"on {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}, torch {torch.__version__}; {job.before:.0f} s in earlier starts")
    ids = layers(job, device)
    networks(job, ids, device)
    looks(job, ids, device)
    job.report["seconds"] = round(job.spent())
    (job.out / "report.json").write_text(json.dumps(job.report, indent=1))
    print("EXPORT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
