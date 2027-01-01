"""Stage 418 (rules: RULES_SCATTER.md): spots at a random place in every person. Nothing is trained; processor only.
  python scatter418.py draw|read|rule --adni A --out O [--procs 16]      one row a person: draw and arms stay in O on the cluster"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

import layers409 as L
import levels418 as T
import local418 as D
import look418 as K
import one418 as E
import predict418 as P
import spot340 as S1
import spots355 as S

SEED, FEW, MANY, APART, SHARES, ORDERS = 4184, 2, 40, 8.0, (.95, .90, .85, .80, .75), 100
WIDTH, REACH = 8.0, 4
VIEWS = L.VIEWS
LOCAL, SIDE, PLAIN, D1, LABELS = "local 512", "three levels 384 + local 128", "plain patterns 512", "three levels 512", "seven maps, labels"


def counts(n):
    """Everybody's number of spots, even in its logarithm."""
    u = np.random.default_rng(SEED).uniform(np.log(FEW - .5), np.log(MANY + .5), n)
    return np.clip(np.rint(np.exp(u)), FEW, MANY).astype(int)


def places(x, count, draw):
    """`count` places in one person's white matter, and the share that was needed."""
    white = (x > S1.white_floor(x)) & (x != 0)
    ball = S1.ball(WIDTH, REACH)
    room = fftconvolve(white.astype(np.float32), ball / ball.sum(), mode="same")
    edge = 2 * S.HALF + 4   # the cube of a spot must lie in the scan
    room[:edge] = room[-edge:] = room[:, :edge] = room[:, -edge:] = room[:, :, :edge] = room[:, :, -edge:] = 0
    for want in SHARES:
        at = np.argwhere(room >= want - 1e-4)
        for _ in range(ORDERS):
            left, chosen = at, []
            while len(left) and len(chosen) < count:
                chosen.append(left[draw.integers(len(left))])
                left = left[((left - chosen[-1]) ** 2).sum(1) >= APART**2]
            if len(chosen) == count:
                return np.array(chosen), want
    raise SystemExit("STOP: a person's spots do not fit")


def person(job):
    """Places, and for both scans: the scaling, its worst voxel at the spots, the balls' shares."""
    i, count, fine, coarse, r = job
    at, want = places(np.asarray(np.load(fine[0], mmap_mode="r")[r], dtype=np.float32), count, np.random.default_rng([SEED, i]))
    out = [S.scaling((f, c, [r], at))[0] for f, c in zip(fine, coarse)]
    return at, want, [q[0] for q in out], max(q[2] for q in out), sum(q[4] for q in out), [q[5] for q in out]


def draw(a):
    folders = [a.adni / b for b in ("bank_n4_192", "bank_n4_96")]
    sizes = []
    for s in L.SPLITS:
        ids = [np.load(f / f"{s}_ids.npy", allow_pickle=True).astype(str) for f in folders]
        if not np.array_equal(*ids):
            L.stop("the two banks hold other people")
        sizes.append(len(ids[0]))
    rows, many = [(s, r) for s, n in zip(L.SPLITS, sizes) for r in range(n)], counts(sum(sizes))
    jobs = [(i, many[i], *([str(f / f"{s}_{v}.npy") for v in VIEWS] for f in folders), r) for i, (s, r) in enumerate(rows)]
    with Pool(a.procs) as pool:
        got = pool.map(person, jobs, chunksize=4)
    at, want, scale, worst, mask, share = zip(*got)
    if not max(worst) <= S.OFF or sum(mask) > S.FEW:
        L.stop(f"the 2 mm scans are not the block means of the 1 mm scans: {max(worst):.4f}, {sum(mask)}")
    np.savez(a.out / "draw.npz", count=many, start=np.r_[0, np.cumsum(many)], voxels=np.concatenate(at), a=np.array(scale), **{f"share_{v}": np.concatenate([q[k] for q in share]) for k, v in enumerate(VIEWS)})
    every = np.concatenate(at)
    note = {"people": len(many), "spots, smallest to largest": [int(q) for q in np.percentile(many, [0, 25, 50, 75, 100])], "people by share of white matter needed": {str(w): int(sum(q == w for q in want)) for w in SHARES}, "worst voxel": float(max(worst)),
            "different places of 1 mm": int(len(np.unique(every, axis=0))), "all spots": int(len(every))}
    (a.out / "draw.json").write_text(json.dumps(note))
    print(json.dumps(note) + "\nDRAW DONE", flush=True)


def changed(a):
    """Both scan types with the spots, in the bank's own type; the factor."""
    spot, out = json.loads((a.adni / "stage355/place.json").read_text()), []
    with np.load(a.out / "draw.npz") as d:
        count, start, voxels, scale, share = d["count"], d["start"], d["voxels"], d["a"], [d[f"share_{v}"] for v in VIEWS]
    first = S.corners(voxels)
    for k, v in enumerate(VIEWS):
        clean = np.concatenate([np.load(a.adni / f"bank_n4_96/{s}_{v}.npy") for s in L.SPLITS])
        full = S.full_amount(spot, v)
        for i in range(len(clean)):
            change = np.zeros(clean.shape[1:], np.float32)
            for j in range(start[i], start[i + 1]):
                change[tuple(slice(c, c + S.SIDE) for c in first[j])] += full * scale[i, k] * share[k][j]
            new = (clean[i] + change).astype(clean.dtype)
            if not np.array_equal(new[change == 0], clean[i][change == 0]) or not np.abs(new.astype(np.float64) - clean[i] - change).max() <= S.OFF:
                L.stop("GATE: the drawn scan is not the scan with its spots")
            clean[i] = new
        out.append(clean)
    return out, np.log(count)


def arms(r, scans, n, few=False):
    vox, shape, k0, steps = K.flat(scans), scans[0].shape[1:], 8 if few else 512, 20 if few else 3000
    part = k0 // 4
    r.add(PLAIN, [D.numbers(x, k0) for _, x in vox])
    r.add("scan, labels", [x for _, x in vox])
    seven = [D.seven(at, x, shape, own=False) for at, x in vox]
    r.add(LABELS, seven)
    local = [D.numbers(x, k0) for x in seven]
    del seven
    L.say("seven maps made")
    r.add(LOCAL, local)
    r.add("local 128", [y[:, :part] for y in local])
    r.add("simple 128", [D.numbers(D.simple(at, x, shape), part) for at, x in vox])
    s = [T.scores(np.concatenate(T.levels(at, x, shape), axis=1)) for at, x in vox]
    del vox
    r.add(D1, [y[:, :k0].numpy() for y in s])
    r.add(SIDE, [np.hstack([y[:, :k0 - part].numpy(), q[:, :part]]) for y, q in zip(s, local)])
    r.add("three levels, predict other 512", [(s[v] @ P.learn(s[v][:n], s[1 - v][:n], n)[0][:, :k0]).numpy() for v in (0, 1)])
    s = [E.scaled(y, n) for y in s]
    for start in E.STARTS:
        _, w, note = E.train(s, n, start, True, steps, 8 if few else 32)
        L.say("one layer", start, json.dumps(note))
        r.add(f"one layer s{start}", [(y @ m).numpy().astype(np.float64) for y, m in zip(s, w)])


def factor(a):
    n, volume, _, _ = S.people_of(a.adni)
    if n != L.N:
        L.stop("another number of training people")
    return n, volume


def read(a):
    n, volume = factor(a)
    scans, y = changed(a)
    y = (y - y[:n].mean()) / y[:n].std()
    note = {"correlation with brain volume": float(np.corrcoef(y, volume)[0, 1])}
    for few in (True, False):
        rows, m = (np.r_[:12, n:n + 6], 12) if few else (slice(None), n)
        K.N_FIT = m
        r = K.Reader(a.out / "quick" if few else a.out, volume[rows], y[rows], m, keep=not few)
        arms(r, [x[rows] for x in scans], m, few)
        r.wait("quick" if few else "scattered draw")
        L.say("quick pass done" if few else "all read")
    (a.out / "read.json").write_text(json.dumps(note))
    print("PART DONE", flush=True)


def rule(a):
    n, _ = factor(a)
    with np.load(a.out / "draw.npz") as d:
        own = np.log(d["count"])
    own = (own - own[:n].mean()) / own[:n].std()
    y, pred, r2, fake = T.table(a.out, own)
    bad = [f"{k}: the shuffled factor is read, {v:.3f}" for k, v in fake.items() if not v < .05]
    res = {"checks failed": bad, "draw": json.loads((a.out / "draw.json").read_text()), **json.loads((a.out / "read.json").read_text()), "reads": r2, "candidates": {}}
    lines = [f"CHECK FAILS {b}" for b in bad] + [json.dumps(res["draw"]), f"people {n}+{len(y)}; correlation with brain volume {res['correlation with brain volume']:+.3f}; shuffled, highest {max(fake.values()):.3f}"]
    if not bad:
        for c in (LOCAL, SIDE):
            said = "THE DRAW CANNOT TELL" if min(r2[LABELS]) < .50 else T.word(r2[c])
            d = {q: {v: T.between(y, pred[c][v][:, 0], pred[q][v][:, 0]) for v in VIEWS} for q in (PLAIN, D1)}
            iv = {v: T.between(y, pred[c][v][:, 0], None) for v in VIEWS}
            res["candidates"][c] = {"word": said, "intervals": iv, "against": d}
            lines += [f"{c}: {said}; T1 {T.f3(iv['t1'])}, FLAIR {T.f3(iv['flair'])}"] + [f"     minus {q}: T1 {T.f3(x['t1'])}, FLAIR {T.f3(x['flair'])}" for q, x in d.items()]
        lines += [f"{k}: T1 {x[0]:.3f}, FLAIR {x[1]:.3f}" for k, x in r2.items()]
    T.finish(a.out, "result", res, lines, bad)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("draw", "read", "rule"))
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--procs", type=int, default=16)
    a = q.parse_args()
    K.free()
    for x in ("arms", "quick/arms"):
        (a.out / x).mkdir(parents=True, exist_ok=True)
    {"draw": draw, "read": read, "rule": rule}[a.what](a)
