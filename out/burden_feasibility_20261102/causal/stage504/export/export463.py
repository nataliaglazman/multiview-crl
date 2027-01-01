"""The GPU job of stages 463 and 464 (rules: their NOTES.md): the codes of the networks of netlist.py for stage 425's people. Nothing is trained; no volume is opened. Stage 460's program with another list.

  python export463.py --adni A --out O [--limit SECONDS]

netlist.py, in the folder of the stage, lists the networks; 512 numbers a scan.
Checks, each stops the job; E1 to E3 come before any AMIGO scan is opened:
  E1 every run is there, was trained on its own ADNI set without an extra set of scans, with the right seed, loss and small matches, and the checkpoint is of the right step and fits the scans' size
  E2 none of the people is in the ADNI set; the 1 mm and the 2 mm scans have the same list of people, the one stage 425 read
  E3 each network gives ADNI's test people their saved codes, both scans, within .001 of a unit's spread
  E4 the scans are scaled as ADNI's (mean 0, spread 1 inside the brain); T1 and FLAIR differ; row by row the 2 mm scan is the 1 mm scan of the same person
  E5 every code is finite, and the codes of the two scans differ
Each network's codes are saved as soon as they are made. A job that is started again checks E2 and E4's rows again, keeps the finished networks and makes the others; the time of earlier starts counts.
Files with one row a person stay in O on the cluster.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import export384 as Q
import netlist as N

TOL, SCALE, BATCH, LOOK, SAME = 1e-3, .02, 16, 40, .9


def network(edge):
    """The trainer's FlatEncoder with one input channel: four convolutions at 2 mm, five at 1 mm."""
    from torch import nn

    layers, last = [], 1
    for wide in (16, 32, 64, 64, 64)[: {96: 4, 192: 5}[edge]]:
        layers += [nn.Conv3d(last, wide, 4, stride=2, padding=1), nn.GELU()]
        last = wide
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * 6**3, 512))


def load_nets(job, code, device):
    """[T1 network, FLAIR network], check E1."""
    import torch

    w = N.NET[code]
    edge, run, step, recon, small, folder = w["edge"], w["run"], w["step"], w["recon"], w["small"], job.adni / w["runs"] / w["run"]
    if not (folder / "report.json").exists() or not (folder / f"model_{step:05d}.pt").exists():
        job.stop(f"E1: {run} is not there at step {step}")
    a = json.loads((folder / "report.json").read_text())["args"]
    said = a.get("small_matches")
    if not ("/" + str(a["bank"]).rstrip("/")).endswith("/adni/" + w["bank"]) or str(a.get("extra_bank", "None")) != "None" or str(a["seed"]) != w["seed"] or int(a["steps"]) != step:
        job.stop(f"E1: {run} was trained on something else, or with another seed or length")
    if (str(a["recon_only"]) == "True") != recon or (said not in (None, "None") if small is None else not str(said).startswith(small)):
        job.stop(f"E1: {run} is another kind of network")
    state = torch.load(folder / f"model_{step:05d}.pt", map_location="cpu")
    if state["step"] != step:
        job.stop(f"E1: the checkpoint of {run} is of step {state['step']}, not {step}")
    nets = []
    for p in ("encoder.net.", "encoder_v1.net."):
        net, got = network(edge), {k.removeprefix(p): v for k, v in state["model"].items() if k.startswith(p)}
        if {k: v.shape for k, v in got.items()} != {k: v.shape for k, v in net.state_dict().items()}:
            job.stop(f"E1: {run} is no network for scans of {edge} voxels a side")
        net.load_state_dict(got)
        nets.append(net.to(device).eval())
    return nets


def scans(job, path, edge):
    x = np.load(path, mmap_mode="r")
    if x.shape[1:] != (edge,) * 3:
        job.stop(f"E4: the scans are {x.shape[1:]}, the network is for {edge} voxels a side")
    return x


def encode(job, net, path, edge, rows, device, scale=None):
    """(people, 512) for these rows of a file on the disk."""
    import torch

    x, got, starts = scans(job, path, edge), np.full((len(rows), 512), np.nan, np.float32), list(range(0, len(rows), BATCH))
    fetch = lambda i: np.stack([np.asarray(x[r]) for r in rows[i : i + BATCH]])
    with ThreadPoolExecutor(8) as pool, torch.no_grad():
        ahead = [pool.submit(fetch, i) for i in starts[:8]]
        for j, i in enumerate(starts):
            if j + 8 < len(starts):
                ahead.append(pool.submit(fetch, starts[j + 8]))
            b = torch.from_numpy(ahead[j].result()).to(device).float()
            ahead[j] = None
            if scale is not None:
                on = b != 0
                count = on.sum((1, 2, 3))
                mean = b.sum((1, 2, 3)) / count
                sd = ((b**2).sum((1, 2, 3)) / count - mean**2).sqrt()
                scale.append(torch.stack([mean.abs(), (sd - 1).abs()]).amax(0).cpu().numpy())
            got[i : i + len(b)] = net(b[:, None]).cpu().numpy()
            if j % 10 == 0:
                job.on_time()
    return got


def same_people(job, rows):
    """E4: over a spread of people, each 1 mm scan, averaged over cubes of 2 mm, is most like the 2 mm scan of its own row, T1 and FLAIR; the share for which this holds."""
    look = rows[np.unique(np.linspace(0, len(rows) - 1, min(LOOK, len(rows))).astype(int))]
    lowest = 1.0
    for w in N.VIEWS:
        fine, coarse = (scans(job, job.adni / N.FRESH[e] / f"train_{w}.npy", e) for e in (192, 96))
        a = np.stack([np.asarray(fine[r], np.float32).reshape(96, 2, 96, 2, 96, 2).mean((1, 3, 5)).ravel() for r in look])
        b = np.stack([np.asarray(coarse[r], np.float32).ravel() for r in look])
        a, b = (z - z.mean(0) for z in (a, b))  # what everybody shares says nothing
        r = (a @ b.T) / np.linalg.norm(a, axis=1)[:, None] / np.linalg.norm(b, axis=1)
        own = min(float((r.argmax(k) == np.arange(len(look))).mean()) for k in (0, 1))
        if not own >= SAME:  # another order would give about 1 in 40; one badly placed scan must not stop the job
            job.stop(f"E4: the 1 mm and the 2 mm {w} scans are not of the same people")
        lowest = min(lowest, own)
        job.on_time()
    return lowest


def main():
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--adni", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=float, default=3600)
    a = p.parse_args()
    job, device = Q.Job(a), "cuda" if torch.cuda.is_available() else "cpu"
    (job.out / "codes").mkdir(exist_ok=True)
    job.report = {"stage": N.STAGE, "checks": {}}
    done = [c for c in N.NET if (job.out / f"codes/{c}.npz").exists()]
    todo = [c for c in N.NET if c not in done]
    job.note(f"on {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}, torch {torch.__version__}; {job.before:.0f} s in earlier starts, {len(done)} networks finished in them")
    nets = {c: load_nets(job, c, device) for c in todo}
    job.note(f"E1 passes: {2 * len(nets)} networks (one for each scan type), trained on ADNI's own scans alone")

    lists = [(job.adni / N.FRESH[e] / "train_ids.npy").read_bytes() for e in (192, 96)]
    who_file = hashlib.sha256(lists[0]).hexdigest()
    ids, keep = np.load(job.adni / N.FRESH[192] / "train_ids.npy", allow_pickle=True).astype(str), np.load(job.adni / "stage276/extra_keep.npy")
    rows = np.array([r for r in keep if ids[r].split("/")[0] in N.STUDIES])
    adni = {b: {s: np.load(job.adni / b / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")} for b in {*N.ALSO, *(w["bank"] for w in N.NET.values())}}
    names = {x.split("/")[1].removeprefix("sub-") for x in ids[rows]}
    if len(np.unique(rows)) != len(rows) or names & {x for b in adni.values() for v in b.values() for x in v} or len({"/".join(x.split("/")[:2]) for x in ids[rows]}) != len(rows):
        job.stop("E2: a person is there twice, or is in the ADNI set")
    with np.load(job.adni / "stage425/people.npz") as d:
        if lists[0] != lists[1] or str(d["who_file"]) != who_file or not np.isin(d["rows"], rows).all():
            job.stop("E2: the 1 mm and the 2 mm scans, or stage 425's people, have another list")
        read = len(d["rows"])
    study = np.array([N.STUDIES.index(x.split("/")[0]) for x in ids[rows]])
    for c in done:
        with np.load(job.out / f"codes/{c}.npz") as d:
            if not np.array_equal(d["rows"], rows) or str(d["who_file"]) != who_file or str(d["run"]) != N.NET[c]["run"]:
                job.stop(f"E2: the finished file of {c} is of other people or another network")
    count = {s: int((study == k).sum()) for k, s in enumerate(N.STUDIES)}
    job.note(f"E2 passes: {len(rows)} people, " + ", ".join(f"{s} {n}" for s, n in count.items()) + f"; {read} of them have volumes")

    gaps = {}
    for c in todo:
        edge, run, step, saved, bank = (N.NET[c][x] for x in ("edge", "run", "step", "saved", "bank"))
        test = adni[bank]["test"]
        with np.load(job.adni / saved / f"{run}_step{step:05d}.npz") as d:
            if not np.array_equal(d["ids_test"].astype(str), test):
                job.stop(f"E3: the saved code {c} holds other people, or another order")
            code, spread = d["code_test"], np.concatenate([d[f"code_{x}"] for x in ("train", "val", "test")], axis=1).std(1)
        again = [encode(job, nets[c][v], job.adni / bank / f"test_{w}.npy", edge, np.arange(len(test)), device) for v, w in enumerate(N.VIEWS)]
        gaps[c] = [float((np.abs(again[v] - code[v]) / np.maximum(spread[v], 1e-12)).max()) for v in range(2)]
        if not max(gaps[c]) <= TOL:
            job.stop(f"E3: {c} gives ADNI's saved code only within {max(gaps[c]):.1e} of a unit's spread")
    if todo:
        job.note(f"E3 passes: at most {max(map(max, gaps.values())):.1e} of a unit's spread from the saved codes of ADNI's test people")

    like = same_people(job, rows)
    for e in N.FRESH:
        x = [scans(job, job.adni / N.FRESH[e] / f"train_{w}.npy", e) for w in N.VIEWS]
        if sum(bool(np.array_equal(x[0][r, e // 2], x[1][r, e // 2])) for r in rows[:: max(len(rows) // 50, 1)]):
            job.stop("E4: people have the same scan twice")
    job.note(f"E4, first half, passes: the 1 mm and 2 mm scans of a row belong together (for {like:.0%} of the people looked at)")
    for c in todo:
        edge, run, step = (N.NET[c][x] for x in ("edge", "run", "step"))
        scale = []
        code = np.stack([encode(job, nets[c][v], job.adni / N.FRESH[edge] / f"train_{w}.npy", edge, rows, device, scale) for v, w in enumerate(N.VIEWS)])
        off = float(np.concatenate(scale).max())
        if not off <= SCALE:
            job.stop(f"E4: the scans are scaled otherwise ({off:.3f})")
        if not np.isfinite(code).all() or np.abs(code[0] - code[1]).max(1).min() < 1e-6 or code.std(1).min() == 0:
            job.stop(f"E5: {c} is not finite, or its two scans have the same code")
        Q.put(job.out / f"codes/{c}.npz", code=code, rows=rows, study=study, who_file=who_file, run=run, step=step, gap=gaps[c], off=off)
        job.note(f"saved {c}")
    known = {}
    for c in N.NET:
        with np.load(job.out / f"codes/{c}.npz") as d:
            known[c] = d["gap"].tolist(), float(d["off"]), int(d["step"])
    job.report["checks"] = {"E1 networks": 2 * len(N.NET), "E2 people": count, "E3 largest gap, T1 and FLAIR, of a unit's spread": {c: k[0] for c, k in known.items()},
                            "E4 largest distance from mean 0 and spread 1": max(k[1] for k in known.values()), "E4 share of people whose 1 mm scan is most like their own 2 mm scan": like, "E5 finite": True}
    job.report["steps"], job.report["seconds"] = {c: k[2] for c, k in known.items()}, round(job.spent())
    (job.out / "report.json").write_text(json.dumps(job.report, indent=1))
    job.note(f"checks pass; largest gap to a saved code {max(max(k[0]) for k in known.values()):.1e} of a unit's spread, scans at most {job.report['checks']['E4 largest distance from mean 0 and spread 1']:.4f} from mean 0 and spread 1")
    print("EXPORT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
