"""Stage 420, the GPU job without training (rules: causal/stage420/NOTES.md): codes of changed scans.   python style420.py --adni A --out O [--limit SECONDS]

Networks at step 20,000: stage 333 (s), 344 (q), 415 (m), stage 420's two arms (a, b), and the common untrained start (u), seeds 42, 1, 2; the same changes for every network.
  moved   each scan by its own random shift (up to 1.5 voxels = 3 mm along each axis) and turn (up to 3 degrees about each axis): the trainer's own function, other random numbers
  curve   each scan's brightness by its own random curve: brain values between the scan's .5th and 99.5th percentile put on 0 to 1 and raised to a power of exp(-.3) to exp(.3); then scaled to mean 0,
          spread 1 over the brain, as the bank's scans are. No network has been trained on such a change.
Gates: E2 people as stage 384's; E3 every unchanged code is the saved one within .001 of a number's spread; E5 the rebuilt starts give the matching numbers that the trainers logged at step 0; E4 finite.
Files with one row a person stay in O/style on the cluster; the report and the log hold group results only.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import export384 as Q

SPLITS, VIEWS, SEEDS, STEP, UNITS = ("train", "val", "test"), ("t1", "flair"), (42, 1, 2), 20000, 512
EDGE = int(os.environ.get("S420_EDGE", 96))  # smaller in a test only
SHIFT, TURN, POWER, BATCH = 1.5, 3.0, .3, 32
HEAD, TAIL = "adni_n4_96_codebatch_predict0_", "_scanonly_s"
KINDS = {"s": ("stage333", "c512_20k_j1p5_aeenc"), "q": ("stage344", "c512_20k_j1p5_aerecon"), "m": ("stage415", "small256w4_c512_20k_j1p5_aeenc"), "a": ("stage420", "own256w4_c512_20k_j1p5_aeenc"),
         "b": ("stage420", "own256share_c512_20k_j1p5_aerecon")}
CODE_TOL, START_TOL = 1e-3, 1e-3


def curve(x, power):
    """x (n, 1, ...) with 0 outside the brain; power: one number a scan."""
    import torch

    out = torch.zeros_like(x)
    for i in range(len(x)):
        on = x[i] != 0
        v = x[i][on]
        lo, hi = (torch.quantile(v[:: max(1, len(v) // 1000000)], q) for q in (.005, .995))
        v = ((v - lo) / (hi - lo)).clamp(min=0) ** float(power[i])
        out[i][on] = (v - v.mean()) / v.std(unbiased=False)
    return out


def match(code, val):
    """The trainer's logged cross_view_code_r (stage 406's copy)."""
    one, two = (x[val].astype(np.float64) for x in code)
    r = ((one - one.mean(0)) * (two - two.mean(0))).mean(0) / (one.std(0) * two.std(0))
    return float(np.nanmean(np.abs(r)))


def main():
    import torch
    from types import SimpleNamespace

    import warm

    p = argparse.ArgumentParser()
    p.add_argument("--adni", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=float, default=900)
    a = p.parse_args()
    job, device = Q.Job(a), "cuda" if torch.cuda.is_available() else "cpu"
    job.report = {"stage": 420}
    job.note(f"on {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}, torch {torch.__version__}; {job.before:.0f} s in earlier starts")
    ids = [np.load(job.adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS]
    everyone, sizes = np.concatenate(ids), [len(x) for x in ids]
    if not np.array_equal(np.load(job.adni / "stage384/ids.npy").astype(str), everyone):
        job.stop("E2: other people than stage 384's, or another order")
    nets = {}
    for s in SEEDS:
        start = SimpleNamespace(encoder=None, encoder_v1=None)
        warm.ae_arm(start, s, 2, EDGE, UNITS)
        warm.cut_residual_channel(start)
        nets[f"u{s}"] = [start.encoder, start.encoder_v1]
        for k, (_, name) in KINDS.items():
            state = torch.load(job.adni / "runs" / f"{HEAD}{name}{TAIL}{s}" / f"model_{STEP:05d}.pt", map_location="cpu", mmap=True)
            if state["step"] != STEP:
                job.stop(f"E3: the checkpoint of {k}{s} is of step {state['step']}")
            nets[f"{k}{s}"] = []
            for part in ("encoder.", "encoder_v1."):
                net = warm.FlatEncoder(1, EDGE, UNITS)
                net.load_state_dict({x.removeprefix(part): v for x, v in state["model"].items() if x.startswith(part)})
                nets[f"{k}{s}"].append(net)
    nets = {k: [n.to(device).eval() for n in v] for k, v in nets.items()}
    job.note(f"{len(nets)} networks loaded")
    n = len(everyone)
    code = {k: {c: np.empty((2, n, UNITS), np.float32) for c in ("clean", "moved", "curve")} for k in nets}
    truth = {"moved": np.empty((2, n, 6)), "curve": np.random.default_rng([420, 9]).uniform(-POWER, POWER, (2, n))}
    for v, view in enumerate(VIEWS):
        rng, twin = (np.random.default_rng([420, v]) for _ in range(2))  # the twin draws the same numbers, to write them down
        for j, (split, size) in enumerate(zip(SPLITS, sizes)):
            bank = np.load(job.adni / f"bank_n4_96/{split}_{view}.npy", mmap_mode="r")
            if bank.shape != (size,) + (EDGE,) * 3:
                job.stop("the scans have another shape")
            for i in range(0, size, BATCH):
                x = torch.from_numpy(np.array(bank[i : i + BATCH])).to(device).float()[:, None]
                here = slice(sum(sizes[:j]) + i, sum(sizes[:j]) + i + len(x))
                truth["moved"][v, here] = np.hstack([twin.uniform(-TURN, TURN, (len(x), 3)), twin.uniform(-SHIFT, SHIFT, (len(x), 3))])  # the order in which the trainer's jitter draws
                scans = {"clean": x, "moved": warm.jitter(x, SHIFT, TURN, rng), "curve": curve(x, np.exp(truth["curve"][v, here]))}
                with torch.no_grad():
                    for k, pair in nets.items():
                        for c, y in scans.items():
                            code[k][c][v, here] = pair[v].net(y).cpu().numpy()
                job.on_time()
        if rng.random() != twin.random():
            job.stop("the moves written down are not the moves made")
        job.note(f"{view} done")
    far, starts = {}, {}
    val = slice(sizes[0], sizes[0] + sizes[1])
    for k, x in code.items():
        if not all(np.isfinite(y).all() for y in x.values()):
            job.stop(f"E4: {k} is not finite")
        kind, s = k[0], int(k[1:])
        if kind == "u":
            logged = [json.loads((job.adni / "runs" / f"{HEAD}{KINDS[q][1]}{TAIL}{s}" / "report.json").read_text())["history"][0] for q in "sq"]
            starts[k] = max(abs(match(x["clean"], val) - y["heldout"]["cross_view_code_r"]) for y in logged)
            if any(y["step"] != 0 for y in logged) or not starts[k] <= START_TOL:
                job.stop(f"E5: the rebuilt start of seed {s} is {starts[k]:.1e} off the trainers' matching")
        else:
            stage, name = KINDS[kind]
            with np.load(job.adni / stage / "exports" / f"{HEAD}{name}{TAIL}{s}_step{STEP:05d}.npz") as d:
                saved = np.concatenate([d[f"code_{q}"] for q in SPLITS], axis=1)
            far[k] = float((np.abs(x["clean"] - saved) / np.maximum(saved.std(1, keepdims=True), 1e-12)).max())
            if not far[k] <= CODE_TOL:
                job.stop(f"E3: {k} gives its saved code only within {far[k]:.1e} of a number's spread")
    (job.out / "style").mkdir(exist_ok=True)
    Q.put(job.out / "style/truth.npz", **truth)
    for k, x in code.items():
        Q.put(job.out / f"style/{k}.npz", **x)
    job.report |= {"E3 largest gap to the saved codes": far, "E5 starts": starts, "people": n, "seconds": round(job.spent())}
    (job.out / "style_report.json").write_text(json.dumps(job.report, indent=1))
    job.note(f"gates pass: codes within {max(far.values()):.1e}, starts within {max(starts.values()):.1e}")
    print("STYLE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
