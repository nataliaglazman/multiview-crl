"""Attempt 26, corrected numbers for the second task (rules: AMENDMENT_26b.md). No labels, no factor.
  python build26b.py make BANK OUT.npz       8 random moves of every training scan -> targets26b.npz, in targets26.npz's form
  python build26b.py look BANK TARGETS OUT.json      median share of the 256; how well they read the spot from ONE moved scan of the 1,000 new people"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import fly418
import warm

S, VIEWS, MOVES, POOL, MOST, SHIFT, TURN, SIZE = Path(__file__).resolve().parent, ("t1_04", "flair"), 8, 1024, 256, 2.0, 3.0, 50
LOW, CUT = 5, fly418.CUT
from look418 import LOW  # noqa: E402  the percentile that floors a map voxel's spread, as in the first version

CARD = warm.pick_device()


def moved(x, move, v):
    """Every scan under random move number `move`, in batches on the card: the training's own mover, a stream of its own."""
    rng = np.random.default_rng([2626, v, move])
    for i in range(0, len(x), SIZE):
        yield i, warm.jitter(torch.from_numpy(np.asarray(x[i:i + SIZE], np.float32)).to(CARD)[:, None], SHIFT, TURN, rng)


def shares(z):
    """z: people x moves x numbers -> (variance between people, corrected for the moves) / variance over single moved scans."""
    m = z.shape[1]
    within = z.var(1, ddof=1).mean(0)
    between = z.mean(1).var(0, ddof=1) - within / m
    return between / z.reshape(-1, z.shape[2]).var(0)


def make(bank, out):
    import look418 as K
    import run26

    fixed, note = {}, {}
    for v, view in enumerate(VIEWS):
        x = np.load(f"{bank}/train_{view}.npy", mmap_mode="r")
        n = K.N_FIT = len(x)
        flat = np.asarray(x, np.float32).reshape(n, -1)
        at = np.flatnonzero((flat != 0).any(0))
        assert np.array_equal(at, K.flat([np.asarray(x, np.float32)])[0][0])
        brain = at[K.spreads(flat[:, at])[0]]
        del flat
        with np.load(S / "targets26.npz") as d:
            assert np.array_equal(brain, d[f"brain_{v}"])   # the same voxels as the first version
        empty = dict(kind="local", shape=np.array(x.shape[1:]), brain=brain, matrix=np.zeros((1, 1)), middle=np.zeros(1), mean=np.zeros(1), sd=np.ones(1), average=np.zeros(1), spread=np.ones(1))
        fly = fly418.Fly(empty).to(CARD)
        first = second = 0
        for m in range(MOVES):
            for _, y in moved(x, m, v):
                y = fly.maps(y[:, 0]).double()
                first, second = first + y.sum(0), second + (y**2).sum(0)
        count = n * MOVES
        mean = first / count
        sd = (second / count - mean**2).clamp(min=0).sqrt().cpu().numpy()
        kinds = len(fly418.SIZES) * 2 + 1
        sd = np.concatenate([np.maximum(q, np.percentile(q, LOW)) for q in np.split(sd, kinds)])   # each map floored by itself, as in the first version
        average, spread = mean.float(), torch.as_tensor(sd, device=CARD).float()
        person = torch.zeros(n, len(sd))
        for m in range(MOVES):
            for i, y in moved(x, m, v):
                person[i:i + len(y)] += (((fly.maps(y[:, 0]) - average) / spread).clamp(-CUT, CUT) / MOVES).cpu()
        middle = person.mean(0)
        person -= middle
        lam, u = torch.linalg.eigh((person @ person.T).double())
        lam, u = lam.flip(0)[:POOL], u.flip(1)[:, :POOL]
        patterns = (person.T @ (u / lam.sqrt()).float())
        z = torch.zeros(n, MOVES, POOL)
        for m in range(MOVES):
            for i, y in moved(x, m, v):
                z[i:i + len(y), m] = ((((fly.maps(y[:, 0]) - average) / spread).clamp(-CUT, CUT) - middle.to(CARD)) @ patterns.to(CARD)).cpu()
        z = z.double().numpy()
        share = shares(z)
        keep = np.sort(np.argsort(-share)[:MOST])   # loudest first among the chosen
        single = z.reshape(-1, POOL)[:, keep]
        here = dict(kind="local", shape=empty["shape"], matrix=patterns[:, keep].numpy(), middle=middle.numpy(), mean=single.mean(0), sd=single.std(0), brain=brain, average=average.cpu().numpy(), spread=sd)
        note[view] = {"median share of the 256": float(np.median(share[keep])), "lowest, highest": [float(share[keep].min()), float(share[keep].max())], "median share of the 1,024": float(np.median(share)), "of the 256 loudest of them": float(np.median(share[:MOST])), "the last chosen one's rank by loudness": int(keep[-1]) + 1}
        fly = fly418.Fly(here).to(CARD)
        i, y = next(moved(x, 0, v))
        gap = float(np.abs(fly(y).double().cpu().numpy() - ((z[:len(y), 0][:, keep] - here["mean"]) / here["sd"])).max())
        note[view]["the trainer's version, largest gap"] = gap
        if not gap < 1e-2:
            raise SystemExit(f"A CHECK FAILS: the trainer's version gives other numbers ({gap})")
        with np.load(S / "targets26.npz") as d:   # the first version's numbers under the same moves
            old = fly418.Fly({k[:-2]: d[k] for k in d.files if k.endswith(f"_{v}")}).to(CARD)
        w = np.zeros((n, MOVES, len(old.mean)))
        for m in range(MOVES):
            for i, y in moved(x, m, v):
                w[i:i + len(y), m] = old(y).double().cpu().numpy()
        note[view]["the first version's numbers: median share, mean square"] = [float(np.median(shares(w))), float((w**2).mean())]
        fixed |= {f"{k}_{v}": q for k, q in here.items()}
        print(view, json.dumps(note[view]), flush=True)
    np.savez(out, who=run26.who(bank), note=json.dumps(note), **fixed)
    print("TARGETS DONE", flush=True)


def look(bank, file, out):
    sys.path[:0] = [str(S.parents[1] / f"stage{k}") for k in (413, 326)]
    import wide413 as W

    names, own = W.truth()
    got = {}
    with np.load(file) as d:
        got["shares"] = json.loads(str(d["note"]))
        for v, view in enumerate(VIEWS):
            fly = fly418.Fly({k[:-2]: d[k] for k in d.files if k.endswith(f"_{v}")}).to(CARD)
            z = np.concatenate([fly(y).cpu().numpy() for _, y in moved(np.load(f"{bank}/test_{view}.npy", mmap_mode="r"), 99, v)])
            got[view] = dict(zip(names, W.read((z, own)))) | {"mean square": float((z**2).mean())}
    Path(out).write_text(json.dumps(got, indent=1) + "\n")
    for view in VIEWS:
        print(view, " ".join(f"{k} {x:.2f}" for k, x in got[view].items()))
    low = all(got[view]["spot"] < .20 for view in VIEWS)
    print("STOP: both below .20, do not train" if low else "GO: the spot is read at .20 or more from at least one scan")


if __name__ == "__main__":
    {"make": make, "look": look}[sys.argv[1]](*sys.argv[2:])
