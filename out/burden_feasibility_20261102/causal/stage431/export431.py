"""Stage 431, the GPU job (rules: causal/stage431/NOTES.md): inner layers of nine saved 1 mm networks for stage 425's AMIGO people. Nothing is trained.

  python export431.py --adni A --out O [--limit SECONDS]

O/layers/{c,a,u}{seed}.npz: code (512), last (13,824), p4 and p8 (256 boxes x 32 or 64), each (2 scans, people, numbers), with the people's rows in the scans' file.
Networks, layers and box averages are stage 406's (export406.py, imported). Checks E1 to E5 of the rules each stop the job; no AMIGO scan is opened before E1 to E3 have passed.
Files with one row a person stay in O on the cluster. A pod that is started again begins anew; the time of earlier starts counts.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import export384 as Q
import export406 as W

SEEDS, VIEWS, BATCH, TOL = (42, 1, 2), ("t1", "flair"), 16, 1e-3
OLD = {"c": "ce", "a": "ae", "u": "u"}  # stage 406's names; ce and ae: step 20,000
NETS = [f"{k}{s}" for k in OLD for s in SEEDS]


def through(job, nets, weight, path, rows, v, device, what):
    """{net: {layer: (people, numbers)}} of one scan type for these rows of a file on the disk."""
    import torch

    x = np.load(path, mmap_mode="r")
    if x.shape[1:] != (W.WINDOW,) * 3:
        job.stop(f"the scans are {x.shape}")
    count = weight["p8"].shape[0]
    wide = {"code": 512, "last": 64 * (W.WINDOW // 32) ** 3, "p4": count * 32, "p8": count * 64}
    got = {n: {k: np.full((len(rows), w), np.nan, np.float32) for k, w in wide.items()} for n in nets}
    starts = list(range(0, len(rows), BATCH))
    fetch = lambda i: np.stack([np.asarray(x[r]) for r in rows[i : i + BATCH]])
    with ThreadPoolExecutor(8) as pool, torch.no_grad():
        ahead = [pool.submit(fetch, i) for i in starts[:8]]
        for j, i in enumerate(starts):
            if j + 8 < len(starts):
                ahead.append(pool.submit(fetch, starts[j + 8]))
            b = torch.from_numpy(ahead[j].result()).to(device).float()[:, None]
            ahead[j] = None
            for n, pair in nets.items():
                net = pair[v]
                four = net[:4](b)
                eight = net[4:6](four)
                last = net[6:11](eight)
                for k, m in (("p4", W.average(four, weight["p4"]).flatten(1)), ("p8", W.average(eight, weight["p8"]).flatten(1)), ("last", last), ("code", net[11:](last))):
                    got[n][k][i : i + len(b)] = m.cpu().numpy()
            if j % 25 == 0:
                job.on_time()
                job.note(f"{what} {VIEWS[v]} {j + 1} of {len(starts)}")
    return got


def far(new, old, spread):
    return float((np.abs(new - old) / np.maximum(spread, 1e-12)).max())


def main():
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--adni", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=float, default=2400)
    a = p.parse_args()
    job, device = Q.Job(a), "cuda" if torch.cuda.is_available() else "cpu"
    (job.out / "layers").mkdir(parents=True, exist_ok=True)
    job.report = {"stage": 431, "checks": {}}
    job.note(f"on {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}, torch {torch.__version__}; {job.before:.0f} s in earlier starts")
    labels = W.boxes_1mm(np.load(job.adni / "stage212/parcels212.npz")["GEO256"])
    weight = {k: torch.as_tensor(W.shares(labels, edge), dtype=torch.float32, device=device) for k, edge in W.LEVELS.items()}
    maps = max(W.check_maps(labels, edge, weight[k], device) for k, edge in W.LEVELS.items())
    if not maps <= W.MAP_TOL:
        job.stop(f"E1: the averages are {maps:.1e} off on made-up maps")
    job.note(f"E1 passes: {maps:.1e}")

    extra = job.adni / "stage276/extra192"
    with np.load(job.adni / "stage425/people.npz") as d:
        rows, study, who_file = d["rows"], d["study"], str(d["who_file"])
    if who_file != hashlib.sha256((extra / "train_ids.npy").read_bytes()).hexdigest() or len(np.unique(rows)) != len(rows):
        job.stop("E2: the list of people changed since stage 425")
    job.note(f"E2 passes: {len(rows)} people")

    nets = {}
    for n in NETS:
        nets[n] = []
        for w in W.weights_of(job.adni, OLD[n[0]] + n[1:]):
            net = W.network()
            net.load_state_dict(w)
            nets[n].append(net.to(device).eval())
    bank = job.adni / "bank_n4_192"
    ids = [np.load(bank / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")]
    if not np.array_equal(np.load(job.adni / "stage406/ids.npy").astype(str), np.concatenate(ids)):
        job.stop("E3: stage 406's file is of other people")
    test, gaps = len(ids[2]), {}
    again = [through(job, nets, weight, bank / f"test_{w}.npy", np.arange(test), v, device, "ADNI") for v, w in enumerate(VIEWS)]
    for n in NETS:
        with np.load(job.adni / f"stage406/{OLD[n[0]]}{n[1:]}.npz") as d:
            for k in d.files:
                old = d[k]
                gaps[f"{n} {k}"] = max(far(again[v][n][k], old[v, -test:], np.maximum(old[v].std(0), 1e-6 * old[v].std())) for v in (0, 1))
        if set(again[0][n]) != {x.split()[1] for x in gaps if x.startswith(n + " ")}:
            job.stop("E3: stage 406's files hold other layers")
    if not max(gaps.values()) <= TOL:
        worst = max(gaps, key=gaps.get)
        job.stop(f"E3: {worst} gives stage 406's numbers only within {gaps[worst]:.1e} of a spread")
    job.note(f"E3 passes: at most {max(gaps.values()):.1e} of a number's spread from stage 406's for ADNI's {test} test people")
    del again

    got = [through(job, nets, weight, extra / f"train_{w}.npy", rows, v, device, "AMIGO") for v, w in enumerate(VIEWS)]
    same = {}
    for n in NETS:
        full = {k: np.stack([g[n][k] for g in got]) for k in got[0][n]}
        if not all(np.isfinite(x).all() for x in full.values()) or any(np.abs(x[0] - x[1]).max(1).min() < 1e-6 for x in full.values()):
            job.stop(f"E5: {n} is not finite, or its two scans gave the same numbers")
        if n[0] != "u":
            with np.load(job.adni / f"stage425/codes/{n}.npz") as d:
                at = {r: i for i, r in enumerate(d["rows"])}
                old = d["code"][:, [at[r] for r in rows]]
            same[n] = max(far(full["code"][v], old[v], old[v].std(0)) for v in (0, 1))
            if not same[n] <= TOL:
                job.stop(f"E4: {n} gives stage 425's code only within {same[n]:.1e} of a unit's spread")
        Q.put(job.out / f"layers/{n}.npz", rows=rows, study=study, who_file=who_file, **full)
    job.report["checks"] = {"E1 made-up maps": maps, "E2 people": len(rows), "E3 largest gap to stage 406, of a spread": gaps, "E4 largest gap to stage 425's codes": same, "E5 finite": True}
    job.report["seconds"] = round(job.spent())
    (job.out / "report.json").write_text(json.dumps(job.report, indent=1))
    job.note(f"checks pass; {job.report['seconds']} s")
    print("EXPORT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
