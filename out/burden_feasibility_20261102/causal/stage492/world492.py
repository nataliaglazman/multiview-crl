"""Stage 492: made-up people, measures and codes with known contents, laid out as on the cluster. No real data.   python world492.py ADNI WORLD [words]     words: only the nine joins of questions 2 and 3 and what follows from them (the short rehearsal)
Every network sees the anatomy S1 (the usual one only a part of it). The measures need more, and only the region networks hold it:
  shared   detail that T1 and FLAIR both show, at 1 mm and at 2 mm.   Right: PARCELS ADD SHARED DETAIL, and THE REGIONS ADD AT 2 MM TOO
  fine     the same, but only the 1 mm regions hold it.               Right: PARCELS ADD SHARED DETAIL, and NOT SEEN AT 2 MM
  one      detail that only one of the two scan types shows.          Right: PARCELS ADD, BUT NOT WHERE THE SCANS AGREE
  mixed    detail of both sorts, 1 mm and 2 mm.                       Right: PARCELS ADD SHARED DETAIL, and THE REGIONS ADD AT 2 MM TOO
  nothing  the regions hold S1 only.                                  Right: NOTHING TO ADD
Part B, people of four other studies: the new network HOLDS in every world; the joins ADD in all but `nothing`.
S492_FULL=1: as many people as in the study, else fewer (then S409_TRAIN=560 S476_TRIAL=1 for the programs)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

SEEDS, SPLITS = (42, 1, 2), ("train", "val", "test")
SHARED, TOO = "PARCELS ADD SHARED DETAIL, TRAIN ONE NETWORK WITH IT", "THE REGIONS ADD AT 2 MM TOO"
RIGHT = {"shared": (SHARED, TOO), "mixed": (SHARED, TOO), "fine": (SHARED, "NOT SEEN AT 2 MM: IT CAN BE THE FINER SCANS"), "one": ("PARCELS ADD, BUT NOT WHERE THE SCANS AGREE", "-"), "nothing": ("NOTHING TO ADD", "-")}


def main(adni, world):
    import core281 as C
    import score425 as S
    import torch

    import score486 as E
    import score492 as X

    A, full = Path(adni), bool(os.environ.get("S492_FULL"))
    n_train, val, test, used, held = (1121, 275, 156, 710, 272) if full else (560, 138, 78, 355, 136)
    others = (708, 351, 230, 65) if full else (225, 115, 75, 35)
    n, m, r = n_train + val + test, sum(others), np.random.default_rng(492)
    ids, split = np.array([f"made{i:05d}" for i in range(n)]), {"train": slice(0, n_train), "val": slice(n_train, n_train + val), "test": slice(n_train + val, n)}
    put = lambda f, **x: (f.parent.mkdir(parents=True, exist_ok=True), np.savez(f, **x))
    q = 12
    s1, s2, alone = r.standard_normal((n + m, q)), r.standard_normal((n + m, q)), r.standard_normal((2, n + m, q))   # alone: T1's and FLAIR's own detail

    def measured(k):
        mix = lambda x: x @ r.standard_normal((x.shape[1], k)) / x.shape[1] ** .5
        own = lambda: (mix(alone[0]) + mix(alone[1])) / 2 ** .5
        more = mix(s2) if world in ("shared", "fine") else own() if world == "one" else (mix(s2) + own()) / 2 ** .5 if world == "mixed" else 0
        return mix(s1) + .8 * more + r.standard_normal((n + m, k))

    y = measured(253)[:n]
    rows = np.sort(np.r_[r.choice(n_train, used, replace=False), n_train + r.choice(n - n_train, held, replace=False)])
    put(A / "stage418u/local/people.npz", y=y[rows], rows=rows, held=rows >= n_train, seed=C.BOOT_SEED_FS, cov=r.standard_normal((len(rows), 3)), at=np.arange(len(rows)), n_train=n_train)
    put(A / "stage418u/local/own.npz", own=(.6 * y + r.standard_normal(y.shape))[rows], size=r.standard_normal((len(rows), 10)))
    np.save(A / "stage418u/local/wmh.npy", np.zeros(len(rows)))
    (A / "stage384").mkdir(parents=True, exist_ok=True)
    np.save(A / "stage384/ids.npy", ids)
    study, there = np.repeat(np.arange(4), others), r.permutation(m + 100)[:m]
    names, head = [x for g in S.GROUPS for x in S.LIST[g]], .1 * r.standard_normal(m)
    put(A / "stage425/people.npz", rows=there, study=study, y=measured(len(names))[n:] + r.standard_normal((4, len(names)))[study] + head[:, None], head=head, use=np.ones(len(names), bool), more=1 + .01 * r.standard_normal((m, 2)), who_file="made up")

    def code(signal, seed, noise=.6, wide=512):
        """signal: [T1's, FLAIR's] people by signals. Number j means the same in both scan types; every scan has noise of its own, every number a level, every study a shift."""
        g = np.random.default_rng([492, seed])
        load, at = g.standard_normal((signal[0].shape[1], wide)) / signal[0].shape[1] ** .5, 3 * g.standard_normal((2, wide))
        return np.stack([x @ load + at[v] + noise * g.standard_normal((n + m, wide)) + np.vstack([np.zeros((n, wide)), .5 * g.standard_normal((4, wide))[study]]) for v, x in enumerate(signal)]).astype(np.float32)

    def save(f, x, new=None):
        put(A / f, **{f"code_{a}": x[:, b] for a, b in split.items()}, **{f"ids_{a}": ids[b] for a, b in split.items()}, meta=json.dumps({"made": "up", "step": 20000}))
        if new:   # the people of the other studies, in another order, found by their rows
            turn = np.random.default_rng(9).permutation(m)
            put(A / new, code=x[:, n:][:, turn], rows=there[turn], study=study[turn], who_file="made up")

    both = lambda *x: [np.hstack(x)] * 2
    regions = {"shared": both(.6 * s1, s2), "fine": both(.6 * s1, s2), "one": [np.hstack([.6 * s1, alone[v]]) for v in range(2)], "mixed": [np.hstack([.6 * s1, .7 * s2, .7 * alone[v]]) for v in range(2)], "nothing": both(s1)}[world]
    holds = {"P": regions, "Q": both(s1) if world == "fine" else regions, "W": both(s1), "U": both(s1[:, :8]), "S": regions}
    for i, (k, f) in enumerate(X.FILES.items()):
        for s in X.of(k):
            save(f.format(s), code(holds[k], 100 * i + s), {"P": f"stage425/codes/r{s}.npz", "U": f"stage460/codes/p{s}.npz"}.get(k))
    for s in SEEDS:
        run, x, g = X.V.RUN.format("aimalign481_", s), code(both(s1), 1000 + s), np.random.default_rng([493, s])
        save(f"stage{481 if s == 42 else 487}/exports/{run}_step20000.npz", x, f"stage492b/codes/k{s}.npz")
        weight, bias = (g.standard_normal((292, 512)) * np.geomspace(1, .1, 292)[:, None] / 512 ** .5).astype(np.float32), g.standard_normal(292).astype(np.float32)
        (A / "runs" / run).mkdir(parents=True, exist_ok=True)
        torch.save({"step": 20000, "small": {f"say.{v}.{k}": torch.from_numpy(z) for v in range(2) for k, z in (("weight", weight), ("bias", bias))}}, A / f"runs/{run}/model_20000.pt")
        said = X.L.turned(E.answers([E.trainers(c[:n].astype(np.float64), slice(0, n_train)) for c in x], weight.astype(np.float64), bias.astype(np.float64)))
        here = A / ("stage486" if s == 42 else f"stage487/s{s}") / "local"
        put(here / "set_said.npz", t1=said[0], flair=said[1])
        with np.load(A / X.FILES["U"].format(s)) as d:
            plain = np.concatenate([d[f"code_{a}"] for a in split], 1)
        put(here / "set_plain.npz", t1=plain[0], flair=plain[1])
    scans(A, X, s1, n, n_train, there)
    (A / "stage425/way.json").write_text('{"way": "left out"}')
    print("WORLD", world, "MADE", flush=True)


def scans(A, X, s1, n, n_train, there):
    """Small scans that show S1, the formula of what the network is asked for, and the numbers that stage 481 would have saved: those of the 20 people who are looked at, made with scipy as stage 476 did (random418.py)."""
    import local418
    import random418
    from scipy.ndimage import convolve, gaussian_filter

    r, shape = np.random.default_rng(481), (32,) * 3
    g = np.stack(np.meshgrid(*[np.arange(32) - 15.5] * 3, indexing="ij"))
    brain = (g**2).sum(0) < 13**2
    shape_of = np.stack([gaussian_filter(r.standard_normal(shape), 2.5) for _ in range(s1.shape[1])])
    shape_of /= shape_of.std((1, 2, 3), keepdims=True)
    few, both, d, w12 = np.linspace(0, n_train - 1, 20).astype(int), [], {"ids": "made up"}, random418.filters(7)
    keep, norm = np.zeros(shape, bool), gaussian_filter(brain.astype(np.float32), local418.NEAR, mode="constant")
    keep[::2, ::2, ::2] = brain[::2, ::2, ::2]
    near = lambda y: gaussian_filter(np.where(brain, y, 0), local418.NEAR, mode="constant")[keep] / norm[keep]

    def numbers(x):
        v = x.astype(np.float32)
        smooth = [v if s is None else gaussian_filter(v, s, mode="constant") for _, s in random418.SPACING]
        return np.concatenate([*(near(np.abs(convolve(smooth[m // 4], random418.spaced(w12[m], random418.SPACING[m // 4][0]), mode="constant"))) for m in range(12)), near(v)])

    for v, w in enumerate(("t1", "flair")):
        make = lambda who: ((np.tensordot(s1[who], shape_of, 1) / s1.shape[1] ** .5 + 2 + .5 * r.standard_normal((len(who), *shape))) * brain).astype(np.float16)
        old, new = np.zeros((n_train, *shape), np.float16), np.zeros((there.max() + 1, *shape), np.float16)
        old[few], new[there] = make(few), make(np.arange(n, len(s1)))
        for f, x in (("bank_n4_96", old), ("stage246/extra/bank", new)):
            (A / f).mkdir(parents=True, exist_ok=True)
            np.save(A / f / f"train_{w}.npy", x)
        y = np.stack([numbers(old[i]) for i in few])
        average, spread = y.mean(0), y.std(0) + 1e-6
        z, matrix = np.clip((y - average) / spread, -5, 5), (r.standard_normal((y.shape[1], 292)) * np.geomspace(1, .1, 292) / y.shape[1] ** .5).astype(np.float32)
        d |= {f"kind_{v}": "random", f"shape_{v}": np.array(shape), f"brain_{v}": np.flatnonzero(brain), f"filters_{v}": w12, f"average_{v}": average, f"spread_{v}": spread, f"middle_{v}": z.mean(0).astype(np.float32), f"matrix_{v}": matrix}
        both.append(np.zeros((n, 292)))
        both[v][few] = (z - z.mean(0)) @ matrix
    (A / "stage481/local").mkdir(parents=True, exist_ok=True)
    np.savez(A / "stage481/asked_B.npz", **d)
    both = X.L.turned(both)
    np.savez(A / "stage481/local/set_asked.npz", t1=both[0], flair=both[1])


def words(adni, world, jobs):
    """The short rehearsal: this stage's own functions on the nine joins that the main words need."""
    from types import SimpleNamespace

    from joblib import Parallel, delayed

    import score492 as X

    A, few = Path(adni), ("2a", "2b", "2c")
    O, names = A / "stage492", [f"{k}{s}" for k in ("NP", "NN", "NQ") for s in SEEDS]
    O.mkdir(parents=True, exist_ok=True)
    X.codes(SimpleNamespace(o=O, adni=A))
    Parallel(n_jobs=jobs, batch_size=1)(delayed(X.piece)(O, n) for n in names)
    *_, at, flat, halves, said = X.compared({n: [X.load(O, n, t) for t in X.times(n)] for n in names}, {q: X.PAIRS[q] for q in few})
    g = lambda d: f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]"
    for q in few:
        print(q, said[q], "| same agreement", halves[q][0], g(at[q]["read"]), "trips", [round(t, 2) for t in at[q]["trips needed"]], "| other reader", halves[q][1], g(at[q][X.OTHER]), "| as they are", g(flat[q]["read"]), "agreement", g(flat[q]["agree"]), "other reader", g(flat[q][X.OTHER]))
    got = said["what follows"], said["where it comes from"]
    print("RIGHT" if got == RIGHT[world] else "WRONG", world, got, flush=True)


def before(adni, jobs):
    """What stages 486, 487, 421 and 460 would have saved in this world: their own programs, on this world's codes."""
    from joblib import Parallel, delayed

    import world492 as me

    A = Path(adni)
    for s in SEEDS:
        here = A / ("stage486" if s == 42 else f"stage487/s{s}") / "local"
        (here / "trips").mkdir(exist_ok=True)
        for f in ("people.npz", "own.npz", "wmh.npy"):
            if not (here / f).exists():
                (here / f).symlink_to((A / "stage418u/local" / f).resolve())
    if not (A / "stage460/people.npz").exists():
        (A / "stage460/people.npz").symlink_to((A / "stage425/people.npz").resolve())
    todo = [("trip", name, s) for name in ("said", "plain") for s in SEEDS] + [("read", name, s) for name in "rn" for s in SEEDS] + [("other", "p", s) for s in SEEDS]
    Parallel(n_jobs=jobs)(delayed(me.one)(A, *t) for t in todo)
    print("BEFORE", len(todo), flush=True)


def one(A, what, name, s):
    import bias304 as F
    import read420 as B
    import score481 as S
    import score492 as X

    if what == "trip":
        return S.trip_one(A / ("stage486" if s == 42 else f"stage487/s{s}"), name, 0)
    if what == "other":
        import score460

        return score460.read(A / "stage460", A, f"{name}{s}")
    O = A / "stage486"
    p, (x, _) = X.W.Q.people_of(O, "all"), X.W.Q.code_file(A / X.FILES[{"r": "P", "n": "W"}[name]].format(s))
    m, k, x = B.scaled(p), [], x[:, p.rows].astype(np.float64)
    for v in range(2):
        z = [(x[v] - x[v][fit].mean(0)) / x[v][fit].std(0) for fit, _ in p.folds]
        k.append(np.stack([c @ c.T for c in z]))
    out = {h: F.unread(F.weights(int(p.held.sum()), p.seed), m[p.held], B.predicted(p, g, np.full(5, float(wide)), m)[p.held]) for h, g, wide in (("side", k[0] + k[1], 1024), ("T1", k[0], 512), ("FLAIR", k[1], 512))}
    (A / "stage421/parts").mkdir(parents=True, exist_ok=True)
    np.savez(A / f"stage421/parts/{name}{s}.npz", **out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
    jobs = int(os.environ.get("JOBS", 3))
    words(*sys.argv[1:3], jobs) if sys.argv[3:] == ["words"] else before(sys.argv[1], jobs)
