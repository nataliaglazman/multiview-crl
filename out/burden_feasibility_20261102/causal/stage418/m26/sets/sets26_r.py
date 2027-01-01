"""Rules: RULES.md.   python sets26.py numbers BANK LOCAL_TARGETS OUT.npz [FEW]     then, where stage 413 is: python sets26.py read NUMBERS.npz OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

VIEWS, MOVES, POOL, SHIFT, TURN, SIZE, LOW, CUT, SIGMAS = ("t1_04", "flair"), 8, 1024, 2.0, 3.0, 50, 5, 5.0, (1.0, 2.5)


def moved(x, move, v):
    """build26b.py's stream."""
    import warm

    rng = np.random.default_rng([2626, v, move])
    for i in range(0, len(x), SIZE):
        yield i, warm.jitter(torch.from_numpy(np.asarray(x[i:i + SIZE], np.float32))[:, None], SHIFT, TURN, rng)[:, 0]


def shares(z):
    m = z.shape[1]
    within = z.var(1, ddof=1).mean(0)
    between = z.mean(1).var(0, ddof=1) - within / m
    return between / z.reshape(-1, z.shape[2]).var(0)


def spread_of(first, second, count, kinds):
    mean = first / count
    sd = (second / count - mean**2).clamp(min=0).sqrt().numpy()
    return mean.float(), torch.as_tensor(np.concatenate([np.maximum(q, np.percentile(q, LOW)) for q in np.split(sd, kinds)])).float()


class Levels:
    """levels418.levels for moved scans: voxels at equal spread over the moved training scans, then three levels of detail."""

    def __init__(self, brain, shape, average, spread):
        import fly418 as F

        mask = np.zeros(shape, bool)
        mask.ravel()[brain] = True
        self.at, self.shape, self.average, self.spread, self.along = torch.as_tensor(brain), shape, average, spread, F.along
        self.tables = [[F.table(F.tap(s, 0), n) for n in shape] for s in SIGMAS]
        full = torch.as_tensor(mask).float()[None]
        self.norm = [self.smooth(full, t).flatten(1)[:, self.at] for t in self.tables]

    def smooth(self, x, tables):
        for axis, m in enumerate(tables):
            x = self.along(x, m, axis)
        return x

    def __call__(self, y):
        z = ((y.flatten(1)[:, self.at] - self.average) / self.spread).clamp(-CUT, CUT)
        full = torch.zeros(len(z), int(np.prod(self.shape)))
        full[:, self.at] = z
        full = full.view(len(z), *self.shape)
        g1, g2 = (self.smooth(full, t).flatten(1)[:, self.at] / n for t, n in zip(self.tables, self.norm))
        return torch.cat([z - g1, g1 - g2, g2], 1)


def learn(maps, x, v, kinds, few=False):
    """The recipe for one family of numbers: everything that turns a moved scan into its 1,024 numbers, and the numbers' shares."""
    n, first, second, kept = len(x), 0, 0, None
    for m in range(MOVES):
        for i, y in moved(x, m, v):
            y = maps(y)
            if kept is None:
                kept = torch.empty(n, MOVES, y.shape[1])
            kept[i:i + len(y), m] = y
            first, second = first + y.double().sum(0), second + (y.double()**2).sum(0)
    average, spread = spread_of(first, second, n * MOVES, kinds)
    for i in range(0, n, SIZE):
        kept[i:i + SIZE] = ((kept[i:i + SIZE] - average) / spread).clamp(-CUT, CUT)
    person = kept.mean(1)
    middle = person.mean(0)
    person -= middle
    lam, u = torch.linalg.eigh((person @ person.T).double())
    lam, u = lam.flip(0)[:POOL], u.flip(1)[:, :POOL]
    patterns = person.T @ (u / lam.sqrt()).float()
    z = torch.cat([(kept[i:i + SIZE] - middle) @ patterns for i in range(0, n, SIZE)]).double().numpy()
    numbers = lambda y: (((maps(y) - average) / spread).clamp(-CUT, CUT) - middle) @ patterns
    return numbers, z, shares(z)


def numbers(bank, file, out, few=None):
    import fly418

    out, few, keep, note = Path(out), int(few) if few else None, {}, {}
    for v, view in enumerate(VIEWS):
        x, new = (np.load(f"{bank}/{s}_{view}.npy", mmap_mode="r")[:few] for s in ("train", "test"))
        with np.load(file) as d:
            brain = d[f"brain_{v}"]
        empty = dict(kind="local", shape=np.array(x.shape[1:]), brain=brain, matrix=np.zeros((1, 1)), middle=np.zeros(1), mean=np.zeros(1), sd=np.ones(1), average=np.zeros(1), spread=np.ones(1))
        first = second = 0
        for m in range(MOVES):
            for _, y in moved(x, m, v):
                y = y.flatten(1)[:, brain].double()
                first, second = first + y.sum(0), second + (y**2).sum(0)
        level = Levels(brain, x.shape[1:], *spread_of(first, second, len(x) * MOVES, 1))
        for name, maps, kinds in (("local", fly418.Fly(empty).maps, 2 * len(fly418.SIZES) + 1), ("level", level, 3)):
            f, z, share = learn(maps, x, v, kinds)
            single = z.reshape(-1, z.shape[2])
            mean, sd, order = single.mean(0), single.std(0), np.argsort(-share)
            told = np.empty((len(new), MOVES, z.shape[2]), np.float32)
            for m in range(MOVES):
                for i, y in moved(new, 99 + m, v):
                    told[i:i + len(y), m] = (f(y).double().numpy() - mean) / sd
            for k in (256, 512):
                on = np.sort(order[:k])
                keep[f"{name}{k}_{v}"] = told[:, :, on]
                note[f"{name}{k}_{v}"] = {"median share": float(np.median(share[on])), "last one's rank by loudness": int(on[-1]) + 1}
                print(view, name, k, json.dumps(note[f"{name}{k}_{v}"]), flush=True)
            del z, told
    np.savez(out, note=json.dumps(note), **keep)
    print("NUMBERS DONE", flush=True)


def read(file, out):
    H = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(H.parent / f"stage{k}") for k in (413, 326)]
    from concurrent.futures import ProcessPoolExecutor

    import wide413 as W

    names, own = W.truth()
    jobs = {}
    with np.load(file) as d:
        note = json.loads(str(d["note"]))
        for v, view in enumerate(("T1", "FLAIR")):
            one = {k: d[f"{k}_{v}"].astype(float) for k in ("local256", "level256", "local512", "level512")}
            sets = {"a": one["local256"], "b": one["level256"], "c": np.concatenate([one["local256"], one["level256"]], 2), "d": one["local512"], "e": one["level512"]}
            for k, z in sets.items():
                jobs[k, view, "one moved scan"] = z[:, 0], own
                if k in "abc":
                    jobs[k, view, "average of 8 moves"] = z.mean(1), own
    with ProcessPoolExecutor(3) as pool:
        got = dict(zip(jobs, pool.map(W.read, jobs.values())))
    share = {(k, w): np.round([note[f"{q}_{v}"]["median share"] for q in f], 3).tolist() for k, f in {"a": ["local256"], "b": ["level256"], "c": ["local256", "level256"], "d": ["local512"], "e": ["level512"]}.items() for v, w in enumerate(("T1", "FLAIR"))}
    i, rows = names.index("spot"), {}
    for (k, view, how), r in got.items():
        rest = {n: x for n, x in zip(names, r) if n != "spot"}
        worst = min(rest, key=rest.get)
        rows[f"{k} {view} {how}"] = dict(zip(names, r)) | {"median share": share[k, view]}
        print(f"{k} {view:5} {how:18} spot {r[i]:.2f}, worst of the others {worst} {rest[worst]:.2f}; share {share[k, view]} | " + " ".join(f"{n} {x:.2f}" for n, x in zip(names, r)), flush=True)
    Path(out).write_text(json.dumps(rows, indent=1) + "\n")
    far = max(abs(rows["a T1 one moved scan"]["spot"] - .02), abs(rows["a FLAIR one moved scan"]["spot"] - .37))
    print("REPEATED" if far <= .03 else f"A CHECK FAILS: set a is {far:.2f} from the known reading", flush=True)


if __name__ == "__main__":
    {"numbers": numbers, "read": read}[sys.argv[1]](*sys.argv[2:])
