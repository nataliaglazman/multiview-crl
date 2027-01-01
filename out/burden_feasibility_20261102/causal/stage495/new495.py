"""Stage 495 (RULES.md): graphs with known links from numbers worked out by formula, without a network, beside the network that is asked for them. Lab PC, no training.
  python new495.py codes | look [jobs]
Networks' codes, reader, studies and PC: stage 491's program. The formula: stages 476 and 481's programs, its weights fitted again on the training people whose scans are on this PC.
Rows of people stay in this PC's memory (S495_PRIVATE)."""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
O = Path(os.environ.get("S495_PRIVATE", "/dev/shm/stage495_private"))
os.environ["S491_PRIVATE"] = str(O)  # stage 491's program reads and writes there
sys.path[:0] = [str(HERE), str(HERE.parent / "stage491")]
import new491 as N1  # noqa: E402

F1, C, SEEDS = N1.F1, N1.C, N1.SEEDS
F1.VERSIONS = {"k": ("formula", 0, 0), "m": ("formulam", 0, 0), "s": ("answers", 0, 0), "n": ("aligned", 0, 0), "c": ("one", 0, 0)}
ONE_COPY, VIEWS = ("k", "m"), ("t1", "flair")
TRAIN, T, GRID = 1121, 1.25, np.arange(0, 4.01, .25)  # the networks' training people come first in the list of 1,552; how far stage 481 turned the weakly shared mixtures down; its grid
TASKS = [("true", 0, "side"), ("mixed", 42, "side")] + [(v, s, h) for h in ("side", "T1", "FLAIR") for v in F1.VERSIONS for s in ((42,) if v in ONE_COPY else SEEDS)]


def older():
    import look471 as L  # adds the older stages' folders

    for s in ("409", "418", "476", "481"):
        if str(C / f"stage{s}") not in sys.path:
            sys.path.append(str(C / f"stage{s}"))
    return L


def scans():
    """[T1's, FLAIR's] scans on this PC, the training people first; how many those are; where the 982 people of the graphs are among them."""
    L = older()
    if os.environ.get("S489_TRIAL"):
        with np.load(O / "trial_rows.npz") as d:
            return [np.load(O / f"trial_scan_{v}.npy", mmap_mode="r") for v in VIEWS], int(d["n"]), d["at"]
    rows, (_, at) = np.load(L.L / "scan_rows.npy"), L.rows_of()
    assert (np.diff(rows) > 0).all()
    return [np.load(L.L / f"scan_{v}.npy", mmap_mode="r") for v in VIEWS], int((rows < TRAIN).sum()), at


def brain_of(x, n):
    """Stage 418's: the voxels that are not 0 in at least half of the training people."""
    seen = np.zeros(x[0].size, np.int64)
    for i in range(0, n, 32):
        seen += (np.asarray(x[i:min(i + 32, n)]).reshape(-1, x[0].size) != 0).sum(0)
    return np.flatnonzero(seen >= .5 * n)


def filters():
    """Stage 418's twelve random filters, draw 1: mean 0, length 1; the same for T1 and FLAIR."""
    f = np.random.default_rng(1).normal(size=(12, 3, 3, 3))
    f -= f.mean((1, 2, 3), keepdims=True)
    return (f / np.sqrt((f**2).sum((1, 2, 3), keepdims=True))).astype(np.float32)


def numbers(x, brain):
    """Stage 476's numbers of everybody: twelve random filters, fixed once, sign dropped, and the brightness, averaged nearby; at every second voxel of the brain."""
    import pairs476 as P
    import torch

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    one, out = np.zeros(1, np.float32), None
    net = P.Random(dict(kind="random", shape=np.array(x.shape[1:]), brain=brain, filters=filters(), average=one, spread=one + 1, middle=one, matrix=one[:, None])).cuda()
    with torch.no_grad():
        for i in range(0, len(x), 16):
            y = net.numbers(torch.from_numpy(np.asarray(x[i:i + 16], np.float32)).cuda()[:, None]).cpu().numpy()
            out = np.empty((len(x), y.shape[1]), np.float32) if out is None else out
            out[i:i + len(y)] = y
    assert np.isfinite(out).all()
    return out


def scaled(x, n):
    """Stage 418's, one map after the other: equal spread over the training people (the 5% stillest places count as the 5% mark), cut at 5 spreads."""
    k = x.shape[1] // 13
    assert k * 13 == x.shape[1]
    for i in range(0, x.shape[1], k):
        m = slice(i, i + k)
        s = x[:n, m].std(0, dtype=np.float64)
        x[:, m] = np.clip((x[:, m] - x[:n, m].mean(0, dtype=np.float64)) / np.maximum(s, np.percentile(s, 5)), -5, 5)
    return x


def turn_down(told, s, t):
    """Stage 481's: a mixture's strength r becomes r^(1 + 2t); those with 99% of the strength stay; mean square 1. Then stage 409's fixed turn."""
    new = (s / s[0]) ** (1 + 2 * t)
    share = np.cumsum(new**2) / (new**2).sum()
    k = min(int(np.searchsorted(share, .99) + 1), len(s))
    f = new[:k] / np.sqrt((new[:k] ** 2).mean()) / s[:k]
    q = np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))[0]
    return np.stack([(x[:, :k] * f) @ q for x in told])


def agree(codes, p):
    """The agreement that stage 491's program reports, for everybody at once."""
    import align474 as M

    import bias304 as B

    train, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
    w, z = B.weights(len(new), p.seed)[0], [M.scaled(c, train) for c in codes]
    far, at = np.empty((2, 2, 2, len(new))), np.full(len(p.held), -1)
    at[new] = np.arange(len(new))
    for fit, o in p.folds:
        t = np.intersect1d(new, o)
        far[..., at[t]] = M.agreement(z, np.intersect1d(new, fit), t)
    return float(np.mean([1 - (w @ far[0, v, 0]) / (w @ far[0, v, 1]) for v in range(2)]))


def formula():
    """Its weights from the training people's pairs, no label; k: turned down as far as the network was asked to; m: as far as makes T1 and FLAIR agree as well as in the network's own code."""
    older()
    import pairs476 as P

    p, (both, n, at) = F1.people(), scans()
    places, note = [], {"training people": n, "all people": len(both[0])}
    for x, view in zip(both, VIEWS):
        brain = brain_of(x, n)
        y = numbers(x, brain)
        np.save(O / f"local/raw_{view}.npy", y)
        np.save(O / f"local/brain_{view}.npy", brain)
        note[f"numbers a scan, {view}"] = y.shape[1]
        places.append(P.places(scaled(y, n), n))
    got = P.choose(places, n)
    assert got["edge"] != "high", "the penalty is at its upper end"
    told, _ = P.ask(places, n, got)
    s = told[0][:n].std(0)
    assert np.abs(s - told[1][:n].std(0)).max() < 1e-6 and np.diff(s).max() < 1e-6 and abs((s**2).mean() - 1) < 1e-6
    make = {float(t): turn_down([x[at] for x in told], s, t) for t in GRID}
    level = {t: agree(z, p) for t, z in make.items()}
    aim = float(np.mean([agree(np.load(O / f"local/aligned_{q}.npz")["clean"], p) for q in SEEDS]))
    main = min(level, key=lambda t: abs(level[t] - aim))
    for name, t in (("formula", T), ("formulam", main)):
        np.savez(O / f"local/{name}_42.npz", clean=make[t])
    k = make[T].shape[2]
    loud = (s / s[0]) ** (1 + 2 * T)
    loud = loud[:k] / np.sqrt((loud[:k] ** 2).mean())
    note |= {"held back": got["alpha"], "shared in people left out": max(got["count"]), "before turning down": len(s), "strengths of the 1st, 50th, 100th, 200th": [float(loud[i]) for i in (0, 49, 99, 199) if i < k],
             "agreement of the network's own code": aim, "turned down": {"k": T, "m": main}, "kept": {"k": k, "m": make[main].shape[2]}, "agreement and numbers kept": {str(t): [level[t], make[t].shape[2]] for t in make}}
    (O / "formula.json").write_text(json.dumps(note, indent=1))
    print("FORMULA DONE", n, "training people", note["kept"], flush=True)


def codes():
    N1.codes()
    formula()


def one(version, seed, how, p):
    if version in ONE_COPY:
        with np.load(O / f"local/{F1.VERSIONS[version][0]}_42.npz") as d:
            N1.WIDTH[version] = float(d["clean"].shape[2])
    N1.one(version, seed, how, p)


def look(jobs):
    from joblib import Parallel, delayed

    import new495 as me

    p = F1.people()
    (O / "parts").mkdir(exist_ok=True)
    Parallel(n_jobs=jobs)(delayed(me.one)(*t, p) for t in TASKS)
    print("LOOK DONE", len(TASKS), flush=True)


if __name__ == "__main__":
    import new495 as me

    a = sys.argv[1:]
    {"codes": me.codes, "formula": me.formula, "look": lambda: me.look(int((a[1:] or [6])[0]))}[a[0]]()
