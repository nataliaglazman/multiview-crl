"""Stage 466's made-up people, volumes and codes with known contents. No real data.   python world466.py ADNI WORLD
Three groups of hidden signals: A in the whole-brain codes, B in the 16 parcels, C in the 64 small ones; each code has its own noise.
adds: every measure needs all three. Right words: A THIRD SIZE ADDS; new people: JOINING TWO SIZES HOLDS (the parcels hold what the whole brain lacks).
nothing: the small parcels hold only what W and P hold, weakly. Right: no A THIRD SIZE ADDS, no THE MIX HELPS; new people: W and parcels hold the same, NOT SHOWN.
kinds: each kind of measure needs another size. Right: THE MIX HELPS, and Q gets all the share of cortical volume. (Written before the run: also A THIRD SIZE ADDS. It said NOTHING EXTRA: the noise is so loud that three copies gain more on the other three kinds than Q gains on its one. The expectation was wrong, not the program.) new people: the parcels hold less than W, IN PART.
S466_FULL=1: as many people as in the job, else about half."""
import json
import os
import sys
from pathlib import Path

import numpy as np


def main(adni, world):
    import all371 as X
    import core281 as C
    import read384 as Q
    import read466 as R
    import score425 as S
    from joblib import Parallel, delayed

    adni, full = Path(adni), bool(os.environ.get("S466_FULL"))
    n_train, val, test, used, held = (1121, 275, 156, 710, 272) if full else (560, 138, 78, 355, 136)
    n, r = n_train + val + test, np.random.default_rng(466)
    ids, split = np.array([f"made{i:05d}" for i in range(n)]), {"train": slice(0, n_train), "val": slice(n_train, n_train + val), "test": slice(n_train + val, n)}
    A, B, C_ = (r.standard_normal((n, 8)) for _ in range(3))
    mix = lambda x: x @ r.standard_normal((x.shape[1], 253)) / x.shape[1] ** .5
    fam = np.array([X.FAMILIES.index(x["family"]) for x in X.LIST])
    if world == "kinds":
        ya, yb, yc = mix(A), mix(B), mix(C_)
        y = np.where(fam == 0, ya, np.where(fam == 1, yb, np.where(fam == 2, yc, ya)))
    else:
        y = mix(np.hstack([A, B, C_])) if world == "adds" else mix(np.hstack([A, B]))
    y = y + .5 * r.standard_normal(y.shape)
    rows = np.sort(np.r_[r.choice(n_train, used, replace=False), n_train + r.choice(n - n_train, held, replace=False)])
    (adni / "stage384/local").mkdir(parents=True, exist_ok=True)
    np.savez(adni / "stage384/local/people.npz", y=y[rows], rows=rows, held=rows >= n_train, seed=C.BOOT_SEED_FS, cov=r.standard_normal((len(rows), 3)), at=np.arange(len(rows)), n_train=n_train)

    def save(f, x, step=20000):
        f = adni / f
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez(f, **{f"code_{a}": x[:, b].astype(np.float32) for a, b in split.items()}, **{f"ids_{a}": ids[b] for a, b in split.items()}, meta=json.dumps({"made": "up", "step": step}))

    def code(signal, width, noise, seed):
        q = np.random.default_rng([466, seed])
        load = q.standard_normal((signal.shape[1], width)) / signal.shape[1] ** .5
        return np.stack([signal @ load + noise * q.standard_normal((n, width)) for _ in (0, 1)])

    holds = {"W": A, "P": B, "r": B, "E": B, "b": A[:, :6], "Q": np.hstack([A, B]) if world == "nothing" else C_}
    loud = {"adds": 3., "nothing": 3., "kinds": 6.}[world]
    for i, (k, (files, width, _)) in enumerate(R.FILES.items()):
        x = code(holds[k[0]], width * len(files), 2.5 * loud if k == "Q" else loud, i)
        for j, f in enumerate(files):
            save(f, x[:, :, width * j : width * j + width])
        if k == "Q":
            stops = {f"g{j:02d}": 20000 if j % 3 == 0 else 14000 for j in range(64)}
            was = x + 2 * np.random.default_rng(9).standard_normal(x.shape)
            for j in range(0, 64, 3):
                was[:, :, 32 * j : 32 * j + 32] = x[:, :, 32 * j : 32 * j + 32]
            save(R.OLD64, was)
            (adni / "stage330/joined.json").write_text(json.dumps({"F64_s42": {"stops": stops}}))

    o = adni / "reference"  # stages 454 and 457 as they would have read this world
    for d in (o / "local", o / "parts", o / "bias", adni / "stage454/parts", adni / "stage454/bias", adni / "stage457/parts", adni / "stage460/parts"):
        d.mkdir(parents=True, exist_ok=True)
    (o / "local/people.npz").write_bytes((adni / "stage384/local/people.npz").read_bytes())
    for k in R.FILES:
        Q.gram(o, adni, k)
    old = {**{f"Best{s}": ("stage454", f"R{s}+n{s}") for s in R.SEEDS}, **{f"P{s}": ("stage454", f"R{s}") for s in R.SEEDS}, **{f"W{s}": ("stage454", f"n{s}") for s in R.SEEDS}, **{f"AE{s}": ("stage457", f"E+b{s}") for s in R.SEEDS}}
    Parallel(n_jobs=5)([delayed(R.one)(o, adni, "arm", k, h) for k in old for h in Q.HOWS] + [delayed(R.one)(o, adni, "bias", f"Best{s}") for s in R.SEEDS])
    for k, (d, w) in old.items():
        for h in Q.HOWS:
            np.save(Q.file_of(adni / d, "all", w, 0, h), np.load(Q.file_of(o, "all", k, 0, h)))
    for s in R.SEEDS:
        (adni / f"stage454/bias/R{s}+n{s}_0_side.npz").write_bytes((o / f"bias/Best{s}_0_side.npz").read_bytes())
    main_ = X.weights(X.COUNTS)
    best = [float((1 - np.load(Q.file_of(o, "all", f"Best{s}", 0, "side"))[0]) @ main_) for s in R.SEEDS]
    (adni / "stage466_world.json").write_text(json.dumps([best[0], float(np.mean(best))]))

    m = 1354 if full else 480
    study = np.repeat(np.arange(4), (708, 351, 230, 65) if full else (240, 125, 80, 35))
    a, b, names = r.standard_normal((m, 8)), r.standard_normal((m, 8)), [x for g in S.GROUPS for x in S.LIST[g]]
    head = .1 * r.standard_normal(m)
    y = (np.hstack([a, b]) @ r.standard_normal((16, len(names))) / 4 if world == "adds" else a @ r.standard_normal((8, len(names))) / 8 ** .5) + .5 * r.standard_normal((m, len(names))) + r.standard_normal((4, len(names)))[study] + head[:, None]
    where, old = r.permutation(3000)[:m], adni / "stage425"
    S.put(old / "people.npz", rows=where, study=study, y=y, head=head, use=np.ones(len(names), bool), more=np.ones((m, 2)) + .01 * r.standard_normal((m, 2)), who_file="made up")
    seen = {"n": a, "r": {"adds": b, "nothing": a, "kinds": a[:, :3]}[world]}
    for k, x in seen.items():
        for s in R.SEEDS:
            q = np.random.default_rng([467, ord(k), s])
            load = q.standard_normal((x.shape[1], 512)) / x.shape[1] ** .5
            c = np.stack([x @ load + loud * q.standard_normal((m, 512)) + 3 * q.standard_normal((4, 512))[study] for _ in (0, 1)]).astype(np.float32)
            order = q.permutation(m)
            S.put(old / f"codes/{k}{s}.npz", code=c[:, order], rows=where[order], study=study[order], who_file="made up")
    for s in R.SEEDS:
        R.amigo_read(o, adni, f"n{s}")
        (adni / f"stage460/parts/n{s}.npz").write_bytes((o / f"amigo/parts/n{s}.npz").read_bytes())
    print("WORLD", world, "DONE", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
