"""Stage 465, the GPU job (rules: NOTES.md): the 8 mm layer (averages in 256 boxes) and the codes of fifteen 2 mm networks for stage 425's AMIGO people. Nothing is trained; no volume is opened.

  python export465.py --adni A --out O [--limit SECONDS]
O/layers/{t,u,p,q,z}{seed}.npz: p8 (2 scans, people, 8,192), code (512), with the people's rows in the scans' file. Loading and the look at the scans are stage 463's (export463.py), the made-up maps stage 406's.
Checks E1 to E5 of the rules each stop the job; no AMIGO scan is opened before E1 to E3 have passed. Finished networks are kept when a job is started again; the time of earlier starts counts.
Files with one row a person stay in O on the cluster.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import export384 as Q
import export406 as W
import export463 as E
import netlist as N

BATCH, WIDE = 16, {"p8": 256 * 32, "code": 512}


def untrained(seed, device):
    """The runs' common start, by the trainer's own two functions."""
    from types import SimpleNamespace

    import warm

    model = SimpleNamespace(encoder=None, encoder_v1=None)
    warm.ae_arm(model, int(seed), 2, 96, 512)
    warm.cut_residual_channel(model)
    nets = []
    for x in (model.encoder, model.encoder_v1):
        net = E.network(96)
        net.load_state_dict(x.net.state_dict())
        nets.append(net.to(device).eval())
    return nets


def through(job, nets, weight, path, rows, v, device, scale=None):
    """{net: {p8, code}} of one scan type for these rows of a file on the disk."""
    import torch

    x, starts = E.scans(job, path, 96), list(range(0, len(rows), BATCH))
    got = {n: {k: np.full((len(rows), w), np.nan, np.float32) for k, w in WIDE.items()} for n in nets}
    fetch = lambda i: np.stack([np.asarray(x[r]) for r in rows[i : i + BATCH]])
    with ThreadPoolExecutor(8) as pool, torch.no_grad():
        ahead = [pool.submit(fetch, i) for i in starts[:8]]
        for j, i in enumerate(starts):
            if j + 8 < len(starts):
                ahead.append(pool.submit(fetch, starts[j + 8]))
            b = torch.from_numpy(ahead[j].result()).to(device).float()
            ahead[j] = None
            if scale is not None:
                count = (b != 0).sum((1, 2, 3))
                mean = b.sum((1, 2, 3)) / count
                sd = ((b**2).sum((1, 2, 3)) / count - mean**2).sqrt()
                scale.append(float(torch.stack([mean.abs(), (sd - 1).abs()]).max()))
            for n, pair in nets.items():
                eight = pair[v][:4](b[:, None])
                for k, m in (("p8", W.average(eight, weight).flatten(1)), ("code", pair[v][4:](eight))):
                    got[n][k][i : i + len(b)] = m.cpu().numpy()
            if j % 10 == 0:
                job.on_time()
    return got


def far(new, old, spread):
    x = np.abs(new - old) / np.maximum(spread, 1e-12)
    return float(x.max()) if np.isfinite(x).all() else float("inf")


def main():
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--adni", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=float, default=3600)
    a = p.parse_args()
    job, device = Q.Job(a), "cuda" if torch.cuda.is_available() else "cpu"
    (job.out / "layers").mkdir(exist_ok=True)
    job.report = {"stage": N.STAGE, "checks": {}}
    done = [n for n in N.ALL if (job.out / f"layers/{n}.npz").exists()]
    todo = [n for n in N.ALL if n not in done]
    job.note(f"on {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}, torch {torch.__version__}; {job.before:.0f} s in earlier starts, {len(done)} networks finished in them")

    labels = np.load(job.adni / "stage212/parcels212.npz")["GEO256"]
    if labels.shape != (96,) * 3 or labels.max() != 255:
        job.stop("E1: these are not stage 212's 256 boxes")
    share = W.shares(labels, 4)
    weight = torch.as_tensor(share, dtype=torch.float32, device=device)
    maps = W.check_maps(labels, 4, weight, device)
    if not maps <= W.MAP_TOL:
        job.stop(f"E1: the averages are {maps:.1e} off on made-up maps")
    nets = {n: untrained(n[1:], device) if n[0] == "z" else E.load_nets(job, n, device) for n in todo}
    job.note(f"E1 passes: {len(nets)} pairs of networks; averages within {maps:.1e} on made-up maps")

    lists = [(job.adni / N.FRESH[e] / "train_ids.npy").read_bytes() for e in (192, 96)]
    who_file, ids = hashlib.sha256(lists[0]).hexdigest(), np.load(job.adni / N.FRESH[192] / "train_ids.npy", allow_pickle=True).astype(str)
    with np.load(job.adni / "stage425/people.npz") as d:
        rows, study = d["rows"], d["study"]
        if lists[0] != lists[1] or str(d["who_file"]) != who_file:
            job.stop("E2: the 1 mm and the 2 mm scans, or stage 425's people, have another list")
    adni = [np.load(job.adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")]
    names = {x.split("/")[1].removeprefix("sub-") for x in ids[rows]}
    if len(np.unique(rows)) != len(rows) or names & {x for s in adni for x in s} or len({"/".join(x.split("/")[:2]) for x in ids[rows]}) != len(rows) or [N.STUDIES.index(x.split("/")[0]) for x in ids[rows]] != study.tolist():
        job.stop("E2: a person is there twice, is in the ADNI set, or is of another study")
    for n in done:
        with np.load(job.out / f"layers/{n}.npz") as d:
            if not np.array_equal(d["rows"], rows) or str(d["who_file"]) != who_file or str(d["name"]) != n:
                job.stop(f"E2: the finished file of {n} is of other people or another network")
    count = {s: int((study == k).sum()) for k, s in enumerate(N.STUDIES)}
    job.note(f"E2 passes: {len(rows)} people, " + ", ".join(f"{s} {n}" for s, n in count.items()))

    if not np.array_equal(np.load(job.adni / "stage437/ids.npy").astype(str), np.concatenate(adni)):
        job.stop("E3: stage 437's file is of other people")
    test, gaps = len(adni[2]), {}
    if todo:
        again = [through(job, nets, weight, job.adni / f"bank_n4_96/test_{w}.npy", np.arange(test), v, device) for v, w in enumerate(N.VIEWS)]
        for n in todo:
            with np.load(job.adni / f"stage437/{N.THEIRS[n[0]]}{n[1:]}.npz") as d:
                old = {k: d[k] for k in WIDE}
            gaps[n] = {k: max(far(again[v][n][k], x[v, -test:], np.maximum(x[v].std(0), 1e-6 * x[v].std())) for v in (0, 1)) for k, x in old.items()}
            for k, g in gaps[n].items():
                if not g <= E.TOL:
                    job.stop(f"E3: {n} gives ADNI's saved {k} only within {g:.1e} of a spread")
        job.note(f"E3 passes: at most {max(g for x in gaps.values() for g in x.values()):.1e} of a spread from the saved box averages and codes of ADNI's {test} test people")
        del again

    like = E.same_people(job, rows)
    banks = [E.scans(job, job.adni / N.FRESH[96] / f"train_{w}.npy", 96) for w in N.VIEWS]
    if any(np.array_equal(banks[0][r, 48], banks[1][r, 48]) for r in rows[:: max(len(rows) // 50, 1)]):
        job.stop("E4: people have the same scan twice")
    job.note(f"E4, first half, passes: the 1 mm and 2 mm scans of a row belong together (for {like:.0%} of the people looked at)")
    if todo:
        scale = []
        got = [through(job, nets, weight, job.adni / N.FRESH[96] / f"train_{w}.npy", rows, v, device, scale) for v, w in enumerate(N.VIEWS)]
        off = max(scale) if np.isfinite(scale).all() else float("inf")
        if not off <= E.SCALE:
            job.stop(f"E4: the scans are scaled otherwise ({off:.3f})")
        for n in todo:
            full, same = {k: np.stack([g[n][k] for g in got]) for k in WIDE}, -1.0
            if not all(np.isfinite(x).all() for x in full.values()) or any(np.abs(x[0] - x[1]).max(1).min() < 1e-6 for x in full.values()) or full["code"].std(1).min() == 0:
                job.stop(f"E5: {n} is not finite, or its two scans gave the same numbers")
            if n[0] != "z":
                with np.load(job.adni / f"stage460/codes/{n}.npz") as d:
                    at = {r: i for i, r in enumerate(d["rows"])}
                    old = d["code"][:, [at[r] for r in rows]]
                same = max(far(full["code"][v], old[v], old[v].std(0)) for v in (0, 1))
                if not same <= E.TOL:
                    job.stop(f"E4: {n} gives stage 460's code only within {same:.1e} of a unit's spread")
            Q.put(job.out / f"layers/{n}.npz", rows=rows, study=study, who_file=who_file, name=n, gap=max(gaps[n].values()), same=same, off=off, **full)
            job.note(f"saved {n}")
    known = {}
    for n in N.ALL:
        with np.load(job.out / f"layers/{n}.npz") as d:
            known[n] = float(d["gap"]), float(d["same"]), float(d["off"])
    job.report["checks"] = {"E1 made-up maps": maps, "E2 people": count, "E3 largest gap to stage 437, of a spread": {n: k[0] for n, k in known.items()}, "E4 largest gap to stage 460's codes": {n: k[1] for n, k in known.items() if n[0] != "z"},
                            "E4 largest distance from mean 0 and spread 1": max(k[2] for k in known.values()), "E4 share of people whose 1 mm scan is most like their own 2 mm scan": like, "E5 finite": True}
    job.report["seconds"] = round(job.spent())
    (job.out / "report.json").write_text(json.dumps(job.report, indent=1))
    job.note(f"checks pass; ADNI's saved numbers within {max(k[0] for k in known.values()):.1e}, stage 460's codes within {max(k[1] for k in known.values()):.1e} of a spread")
    print("EXPORT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
