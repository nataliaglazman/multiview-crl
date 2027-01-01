"""Stage 479 (RULES.md), the GPU job: codes of 15 saved 2 mm networks for stage 425's people of four studies: scans as they are, each with a brightness curve of its own, each moved a little; as they are and after NP. Nothing is trained.
  python export479.py --adni A --out O [--limit SECONDS]
Checks, each stops the job; E1 to E4 come before any scan of the new people is opened: stage 463's E1 (right run, set, seed, step, kind) and E2 (nobody from ADNI, stage 425's people);
  E3 all 1,552 people of ADNI get their saved codes within .001 of a unit's spread;  E4 NP gives the cleaned codes that stage 418 saved (LD and the usual network, three copies each; autoencoder + LD, seed 42), within .001 of a unit's spread;
  E5 the new scans are scaled as ADNI's (mean 0, spread 1), T1 and FLAIR differ, the usual and the small-match networks give the codes that stage 460 saved for these people, so scans and rows are the right ones;  E6 all finite.
Files with one row a person stay in O on the cluster."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import export384 as Q
import export463 as E
import netlist as N
import style420 as S
import styleout418 as P

TOL, BATCH, SPLITS = 1e-3, 32, ("train", "val", "test")   # BATCH: stage 418's blocks, on which its random numbers depend
CHANGES = ("clean", "curve", "moved")


def blocks(path, rows, size=BATCH, ahead=6):
    """The scans of these rows in blocks, read ahead of the card."""
    x = np.load(path, mmap_mode="r")
    if x.shape[1:] != (96,) * 3:
        raise SystemExit(f"STOP: the scans are {x.shape[1:]}")
    starts = range(0, len(rows), size)
    with ThreadPoolExecutor(8) as pool:
        wait = []
        for i in starts:
            wait.append((i, pool.submit(lambda r: np.stack([np.asarray(x[q]) for q in r]), rows[i:i + size])))
            if len(wait) > ahead:
                j, f = wait.pop(0)
                yield j, f.result()
        for j, f in wait:
            yield j, f.result()


def main():
    import torch

    import warm

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False   # on newer cards the default is coarser: codes 3e-3 of a unit's spread away; a V100 has no such mode
    q = argparse.ArgumentParser()
    q.add_argument("--adni", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--limit", type=float, default=3600)
    a = q.parse_args()
    job, device = Q.Job(a), "cuda" if torch.cuda.is_available() else "cpu"
    A, O = job.adni, job.out
    job.report = {"stage": N.STAGE, "checks": {}}
    for d in ("codes", "changed"):
        (O / d).mkdir(exist_ok=True)
    job.note(f"on {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}, torch {torch.__version__}; {job.before:.0f} s in earlier starts")
    whole, N.NET = N.NET, N.CODED   # stage 463's check of a network looks it up here
    nets = {c: E.load_nets(job, c, device) for c in N.CODED}
    N.NET = whole
    job.note(f"E1 passes: {2 * len(nets)} networks, one for each scan type")

    ids = np.load(A / N.FRESH[96] / "train_ids.npy", allow_pickle=True).astype(str)
    who_file = hashlib.sha256((A / N.FRESH[96] / "train_ids.npy").read_bytes()).hexdigest()
    with np.load(A / "stage425/people.npz") as d:
        rows, study, same = d["rows"], d["study"], str(d["who_file"]) == who_file
    adni = {b: {s: np.load(A / b / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS} for b in N.ALSO}
    names = {x.split("/")[1].removeprefix("sub-") for x in ids[rows]}
    if not same or len({"/".join(x.split("/")[:2]) for x in ids[rows]}) != len(rows) or len(np.unique(rows)) != len(rows) or names & {x for b in adni.values() for v in b.values() for x in v} or [N.STUDIES.index(x.split("/")[0]) for x in ids[rows]] != study.tolist():
        job.stop("E2: a person is there twice, is in the ADNI set, or is not stage 425's")
    count = {s: int((study == k).sum()) for k, s in enumerate(N.STUDIES)}
    job.note(f"E2 passes: {len(rows)} people, " + ", ".join(f"{s} {n}" for s, n in count.items()))

    who = [adni["bank_n4_96"][s] for s in SPLITS]
    n_train, everyone = len(who[0]), np.concatenate(who)
    if not np.array_equal(np.load(A / "stage384/ids.npy").astype(str), everyone):
        job.stop("E3: ADNI's people are not stage 384's, or in another order")
    chosen = np.sort(np.random.default_rng(0).choice(n_train, min(P.PEOPLE, n_train), replace=False))
    old, copies = {c: np.empty((2, len(everyone), 512), np.float32) for c in nets}, {c: np.empty((2, len(chosen), P.COPIES, 512), np.float32) for c in nets}
    code = lambda c, v, x: nets[c][v](x).cpu().numpy()
    with torch.no_grad():
        for v, view in enumerate(N.VIEWS):
            start = 0
            for s, w in zip(SPLITS, who):
                for i, x in blocks(A / f"bank_n4_96/{s}_{view}.npy", np.arange(len(w))):
                    x = torch.from_numpy(x).to(device).float()[:, None]
                    for c in nets:
                        old[c][v, start + i:start + i + len(x)] = code(c, v, x)
                    job.on_time()
                start += len(w)
            new = np.random.default_rng([418, 31, v])   # stage 418's own numbers
            for m in range(P.COPIES):
                for i, x in blocks(A / f"bank_n4_96/train_{view}.npy", chosen):
                    x = torch.from_numpy(x).to(device).float()[:, None]
                    x = warm.jitter(S.curve(x, np.exp(new.uniform(-P.POWER, P.POWER, len(x)))), P.SHIFT, P.TURN, new)
                    for c in nets:
                        copies[c][v, i:i + len(x), m] = code(c, v, x)
                job.on_time()
            job.note(f"ADNI's {view} scans are done")
    gaps, taken, take = {}, {}, {}
    for c, w in N.CODED.items():
        with np.load(A / w["saved"] / f"{w['run']}_step{w['step']:05d}.npz") as d:
            if not np.array_equal(np.concatenate([d[f"ids_{s}"].astype(str) for s in SPLITS]), everyone):
                job.stop(f"E3: the saved code of {c} holds other people, or another order")
            saved = np.concatenate([d[f"code_{s}"] for s in SPLITS], axis=1)
        gaps[c] = float((np.abs(old[c] - saved) / np.maximum(saved.std(1, keepdims=True), 1e-12)).max())
        if not gaps[c] <= TOL:
            job.stop(f"E3: {c} gives ADNI's saved codes only within {gaps[c]:.1e} of a unit's spread")
        mean, sd = old[c][:, :n_train].mean(1, keepdims=True, dtype=np.float64), old[c][:, :n_train].std(1, keepdims=True, dtype=np.float64) + 1e-12   # as in styleout418.codes
        z, take[c] = (old[c] - mean) / sd, []
        for v in range(2):
            d_, e_, lam = P.style_directions(z[v, :n_train], (copies[c][v] - mean[v]) / sd[v])
            take[c].append((mean[v], sd[v], d_, e_))
            z[v] -= (z[v] @ d_) @ e_
            taken.setdefault(c, []).append(d_.shape[1])
        old[c] = z.astype(np.float32)
    job.note(f"E3 passes: at most {max(gaps.values()):.1e} of a unit's spread from the saved codes of ADNI's {len(everyone)} people")
    before = {}
    for ours, theirs in {f"{x}{s}": f"{y}{s}" for x, y in (("l", "q"), ("p", "c")) for s in N.THREE}.items() | {("a42", "r42")}:
        with np.load(A / f"stage418style/style_run/style/{theirs}x.npz") as d:
            before[ours] = float(np.abs(d["clean"] - old[ours]).max())   # these numbers have a spread of about 1 before NP
        if not before[ours] <= TOL:
            job.stop(f"E4: NP of {ours} is not the paper's: {before[ours]:.1e} away")
    job.note(f"E4 passes: NP gives stage 418's cleaned codes within {max(before.values()):.1e} ({len(before)} networks)")

    n, power, truth = len(rows), np.random.default_rng([479, 9]).uniform(-P.POWER, P.POWER, (2, len(rows))), {"moved": np.empty((2, len(rows), 6))}
    truth["curve"] = power
    got = {c: {h: np.empty((2, n, 512), np.float32) for h in CHANGES} for c in nets}
    off = 0.0
    with torch.no_grad():
        for v, view in enumerate(N.VIEWS):
            rng, twin = (np.random.default_rng([479, v]) for _ in range(2))   # the twin writes the moves down
            for i, x in blocks(A / N.FRESH[96] / f"train_{view}.npy", rows):
                x = torch.from_numpy(x).to(device).float()[:, None]
                here, on = slice(i, i + len(x)), x != 0
                size = on.sum((1, 2, 3, 4))
                mean = x.sum((1, 2, 3, 4)) / size
                spread = ((x**2).sum((1, 2, 3, 4)) / size - mean**2).sqrt()
                off = max(off, float(torch.stack([mean.abs(), (spread - 1).abs()]).max()))
                truth["moved"][v, here] = np.hstack([twin.uniform(-P.TURN, P.TURN, (len(x), 3)), twin.uniform(-P.SHIFT, P.SHIFT, (len(x), 3))])
                scans = {"clean": x, "curve": S.curve(x, np.exp(power[v, here])), "moved": warm.jitter(x, P.SHIFT, P.TURN, rng)}
                for c in nets:
                    for h, y in scans.items():
                        got[c][h][v, here] = code(c, v, y)
                job.on_time()
            if rng.random() != twin.random():
                job.stop("the moves written down are not the moves made")
            job.note(f"the new people's {view} scans are done")
    if not off <= E.SCALE:
        job.stop(f"E5: the scans are scaled otherwise ({off:.3f})")
    known = {}
    for k in N.SAVED:
        for s in N.THREE:
            with np.load(A / f"{N.SAVED[k]}/{k}{s}.npz") as d:
                at = {r: i for i, r in enumerate(d["rows"].tolist())}
                was = d["code"][:, [at[r] for r in rows.tolist()]]
            known[f"{k}{s}"] = float((np.abs(got[f"{k}{s}"]["clean"] - was) / np.maximum(was.std(1, keepdims=True), 1e-12)).max())
            if not known[f"{k}{s}"] <= TOL:
                job.stop(f"E5: {k}{s} gives stage 460's codes of these people only within {known[f'{k}{s}']:.1e} of a unit's spread")
    Q.put(O / "changed/truth.npz", **truth)
    after, more = {b: x for x, b in N.AFTER.items()}, dict(rows=rows, study=study, who_file=who_file)
    for c, x in got.items():
        clean = {h: np.stack([(lambda z: z - (z @ d_) @ e_)((x[h][v] - mean) / sd) for v, (mean, sd, d_, e_) in enumerate(take[c])]).astype(np.float32) for h in CHANGES}
        for name, y in ((c, x), (after[c[0]] + c[1:], clean)):
            if not all(np.isfinite(z).all() for z in y.values()) or y["clean"].std(1).min() == 0 or np.abs(y["clean"][0] - y["clean"][1]).max(1).min() < 1e-6:
                job.stop(f"E6: {name} is not finite, or its two scans have the same code")
            if name[0] not in N.SAVED:
                Q.put(O / f"codes/{name}.npz", code=y["clean"], run=N.CODED[c]["run"], **more)
            Q.put(O / f"changed/{name}.npz", **y, **more)
    job.report["checks"] = {"E1 networks": 2 * len(nets), "E2 people": count, "E3 largest gap to ADNI's saved codes": max(gaps.values()), "E4 largest gap to the paper's cleaned codes": before, "E5 largest gap to stage 460's codes": max(known.values()),
                            "E5 largest distance from mean 0 and spread 1": off, "E6 finite": True, "directions taken out, T1 and FLAIR": taken}
    job.report["seconds"] = round(job.spent())
    (O / "report.json").write_text(json.dumps(job.report, indent=1))
    job.note(f"E5 passes: stage 460's codes of these people within {max(known.values()):.1e}; scans at most {off:.4f} from mean 0 and spread 1")
    print("EXPORT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
