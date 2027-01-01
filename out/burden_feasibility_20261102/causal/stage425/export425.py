"""Stage 425, the GPU job (rules: causal/stage425/NOTES.md): the codes of 57 saved 1 mm networks for the people of SABRE, EPAD, PREVENT-AD and POPPY. Nothing is trained; no volume is opened.

  python export425.py --adni A --out O [--limit SECONDS]

Codes: n (stage 421), c (stage 276), a (stage 344) at step 20,000; r: 16 region networks (stage 330), each at its own stopping step, side by side. Seeds 42, 1, 2.
Checks, each stops the job; E1 to E3 come before any AMIGO scan is opened:
  E1 every run was trained on bank_n4_192 without an extra set of scans, with the right seed, and the checkpoint is of the right step
  E2 none of the people is in the ADNI set
  E3 the same program gives ADNI's test people their saved codes, both scans, within .001 of a unit's spread
  E4 the scans are scaled as ADNI's (mean 0, spread 1 inside the brain); every person has both scans, and they differ
  E5 every code is finite, and the codes of the two scans differ
Files with one row a person stay in O on the cluster. A pod that is started again begins anew; the time of earlier starts counts.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import export384 as Q
import export406 as W6

SEEDS, REGIONS, STUDIES, VIEWS = (42, 1, 2), [f"g{i:02d}" for i in range(16)], ("SABRE", "EPAD", "PREVENTAD", "POPPY"), ("t1", "flair")
WHOLE = {"n": ("small256w4_", "aeenc", "stage421/exports/{}_step20000.npz"), "c": ("", "aeenc", "stage276/exports/{}_step20k.npz"), "a": ("", "aerecon", "stage344/exports/{}_step20000.npz")}
CODES = [f"{k}{s}" for k in "ncar" for s in SEEDS]
END, TOL, SCALE, BATCH = 20000, 1e-3, .02, 16


def runs_of(job, code):
    """[(run, step, region)] of one code."""
    kind, s = code[0], int(code[1:])
    if kind != "r":
        small, loss, _ = WHOLE[kind]
        return [(f"adni_n4_192_codebatch_predict0_{small}c512_20k_j3_{loss}5_scanonly_s{s}", END, None)]
    stops = json.loads((job.adni / "stage330/joined.json").read_text())[f"F16_s{s}"]["stops"]
    return [(f"adni_n4_192_F16_{g}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{s}", int(stops[g]), g) for g in REGIONS]


def load_nets(job, code, device):
    """[(region, [T1 network, FLAIR network])], check E1."""
    import one367
    import torch

    out = []
    for run, step, region in runs_of(job, code):
        a = json.loads((job.adni / "runs" / run / "report.json").read_text())["args"]
        if Path(a["bank"]).name != "bank_n4_192" or a.get("extra_bank", "None") != "None" or a["seed"] != code[1:]:
            job.stop(f"E1: {run} was trained on something else")
        state = torch.load(job.adni / "runs" / run / f"model_{step:05d}.pt", map_location="cpu")
        if state["step"] != step:
            job.stop(f"E1: the checkpoint of {run} is of step {state['step']}, not {step}")
        nets = []
        for p in ("encoder.net.", "encoder_v1.net."):
            net = W6.network() if region is None else one367.network()
            net.load_state_dict({k.removeprefix(p): v for k, v in state["model"].items() if k.startswith(p)})
            nets.append(net.to(device).eval())
        out.append((region, nets))
    return out


def windows(device):
    """Per region: its voxels, its box, and the box's place in the window (stage 330's)."""
    import torch
    import window330 as W

    out = {}
    for g in REGIONS:
        _, mask = W.region_mask(16, g)
        box, edge = W.box_of(mask), W.WINDOW[16]
        sides = mask[box].shape
        out[g] = torch.as_tensor(mask[box], device=device), box, tuple(slice((edge - n) // 2, (edge - n) // 2 + n) for n in sides), edge
    return out


def encode(job, nets, places, scans, rows, device, scale=None):
    """{code: (people, 512)} of one scan type for these rows of `scans` (a file on the disk)."""
    import torch

    v = scans[1]
    x = np.load(scans[0], mmap_mode="r")
    if x.shape[1:] != (192, 192, 192):
        job.stop(f"the scans are {x.shape}")
    got, starts = {c: np.full((len(rows), 512), np.nan, np.float32) for c in nets}, list(range(0, len(rows), BATCH))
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
                scale.append(torch.stack([mean.abs(), (sd - 1).abs()]).amax(1).cpu().numpy())
            here = slice(i, i + len(b))
            cut = {}
            for g, (inside, box, place, edge) in places.items():
                z = torch.zeros(len(b), 1, edge, edge, edge, device=device)
                z[(slice(None), 0, *place)] = b[(slice(None), *box)] * inside
                cut[g] = z
            for c, parts in nets.items():
                got[c][here] = torch.cat([net[v](b[:, None] if g is None else cut[g]) for g, net in parts], 1).cpu().numpy()
            if j % 20 == 0:
                job.on_time()
                job.note(f"{VIEWS[v]} {j + 1} of {len(starts)}")
    return got


def saved(job, code):
    """The saved code of ADNI's test people (2, people, 512) and their names."""
    s = code[1:]
    f = f"stage330/joined/F16_s{s}.npz" if code[0] == "r" else WHOLE[code[0]][2].format(runs_of(job, code)[0][0])
    with np.load(job.adni / f) as d:
        return d["code_test"], d["ids_test"].astype(str), np.concatenate([d[f"code_{x}"] for x in ("train", "val", "test")], axis=1).std(1, keepdims=True)


def main():
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--adni", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=float, default=6000)
    a = p.parse_args()
    job, device = Q.Job(a), "cuda" if torch.cuda.is_available() else "cpu"
    job.report = {"stage": 425, "checks": {}}
    job.note(f"on {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}, torch {torch.__version__}; {job.before:.0f} s in earlier starts")
    nets, places = {c: load_nets(job, c, device) for c in CODES}, windows(device)
    job.note(f"E1 passes: {sum(map(len, nets.values()))} networks, all trained on bank_n4_192 alone")

    bank, extra = job.adni / "bank_n4_192", job.adni / "stage276/extra192"
    ids, keep = np.load(extra / "train_ids.npy", allow_pickle=True).astype(str), np.load(job.adni / "stage276/extra_keep.npy")
    rows = np.array([r for r in keep if ids[r].split("/")[0] in STUDIES])
    adni = {s: np.load(bank / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")}
    names = {x.split("/")[1].removeprefix("sub-") for x in ids[rows]}
    if len(np.unique(rows)) != len(rows) or names & {x for v in adni.values() for x in v} or len({"/".join(x.split("/")[:2]) for x in ids[rows]}) != len(rows):
        job.stop("E2: a person is there twice, or is in the ADNI set")
    study = np.array([STUDIES.index(x.split("/")[0]) for x in ids[rows]])
    job.note(f"E2 passes: {len(rows)} people, " + ", ".join(f"{s} {int((study == k).sum())}" for k, s in enumerate(STUDIES)))

    (job.out / "codes").mkdir(exist_ok=True)
    who_file = hashlib.sha256((extra / "train_ids.npy").read_bytes()).hexdigest()
    gaps = {}
    again = [encode(job, nets, places, (bank / f"test_{w}.npy", v), np.arange(len(adni["test"])), device) for v, w in enumerate(VIEWS)]
    for c in CODES:
        code, who, spread = saved(job, c)
        if not np.array_equal(who, adni["test"]):
            job.stop(f"E3: the saved code {c} holds other people, or another order")
        gaps[c] = [float((np.abs(again[v][c] - code[v]) / np.maximum(spread[v], 1e-12)).max()) for v in range(2)]
        if not max(gaps[c]) <= TOL:
            job.stop(f"E3: {c} gives ADNI's saved code only within {max(gaps[c]):.1e} of a unit's spread")
    job.note(f"E3 passes: at most {max(map(max, gaps.values())):.1e} of a unit's spread from the saved codes of ADNI's {len(adni['test'])} test people")

    scale, got = [], []
    for v, w in enumerate(VIEWS):
        got.append(encode(job, nets, places, (extra / f"train_{w}.npy", v), rows, device, scale))
    off, x = float(np.max(scale)), [np.load(extra / f"train_{w}.npy", mmap_mode="r") for w in VIEWS]
    same = sum(bool(np.array_equal(x[0][r, 96], x[1][r, 96])) for r in rows[:: max(len(rows) // 50, 1)])
    if not off <= SCALE or same:
        job.stop(f"E4: the scans are scaled otherwise ({off:.3f}), or {same} people have the same scan twice")
    for c in CODES:
        code = np.stack([g[c] for g in got])
        if not np.isfinite(code).all() or min(np.abs(code[0] - code[1]).max(1)) < 1e-6 or code.std(1).min() == 0:
            job.stop(f"E5: {c} is not finite, or its two scans have the same code")
        Q.put(job.out / f"codes/{c}.npz", code=code, rows=rows, study=study, who_file=who_file)
    job.report["checks"] = {"E1 networks": sum(map(len, nets.values())), "E2 people": {s: int((study == k).sum()) for k, s in enumerate(STUDIES)}, "E3 largest gap, T1 and FLAIR, of a unit's spread": gaps,
                            "E4 largest distance from mean 0 and spread 1": off, "E5 finite": True}
    job.report["steps"], job.report["seconds"] = {c: [r[1] for r in runs_of(job, c)] for c in CODES}, round(job.spent())
    (job.out / "report.json").write_text(json.dumps(job.report, indent=1))
    job.note(f"checks pass: {job.report['checks']}")
    print("EXPORT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
