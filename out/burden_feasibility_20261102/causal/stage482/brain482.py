"""Stage 482 (rules: RULES.md), part C: stage 434's program (brain434.py, as it is) with one more network, stage 476's agnostic fine detail, as one node of a causal graph. Processor only, no training.

  python brain482.py codes|known|real|control|result O --adni A [--jobs J]      (O: stage 482's folder for this part)

The older networks' real graphs are stage 434's, linked. The known-answer test is run again for all of them, which costs a minute, and must give stage 434's numbers.
"""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

import brain434 as N

NAME = "contrastive + agnostic fine detail"
FILE = "stage476/exports/" + N.two.format("aimpairs476F_", "aeenc").format(42)
BEFORE = [k for k in N.KINDS if k != "g"]  # this file is loaded twice
N.KINDS = {**N.KINDS, "g": (NAME, FILE)}  # last, so that the older ones keep their places
N.MAIN = "ceqrabwg"
N.PAIRS = [("g", "c"), ("g", "e"), ("g", "q"), ("g", "r"), ("q", "c"), ("r", "e"), ("c", "e")]


def tie(new, old):
    if not old.exists():
        raise SystemExit(f"not there: {old}")
    if not new.exists():
        new.symlink_to(old.resolve())


def codes(a):
    """The new code and its components, fitted as stage 434 fits them; everything of the older networks linked."""
    S, who = a.adni / "stage434", np.load(a.adni / "stage384/ids.npy").astype(str)
    (a.o / "control/local").mkdir(parents=True, exist_ok=True)
    for f in ("people.json", "pilot.json", "repeat325.json"):
        (a.o / f).write_text((S / f).read_text())
    for at in (a.o, a.o / "control"):
        tie(at / "local/people.npz", S / "local/people.npz")
    f = a.adni / FILE
    with np.load(f) as d:
        x, ids = (np.concatenate([d[f"{w}_{t}"] for t in ("train", "val", "test")], axis=ax) for w, ax in (("code", 1), ("ids", 0)))
    if x.shape != (2, len(who), 512) or not np.isfinite(x).all() or not np.array_equal(ids.astype(str), who):
        raise SystemExit("another size, not finite, other people or another order")
    np.save(a.o / "local/code_g42.npy", np.column_stack([x[0], x[1]]).astype(np.float64))
    N.block_one(a, "g42")
    for n in ("g1", "g2"):  # one trained copy, which stands in all three places
        tie(a.o / f"local/code_{n}.npy", a.o / "local/code_g42.npy")
        tie(a.o / f"local/block_{n}.npz", a.o / "local/block_g42.npz")
    old = N.runs(BEFORE)
    for n in [*old, "FreeSurfer"]:
        tie(a.o / f"local/block_{n}.npz", S / f"local/block_{n}.npz")
        if n in old:
            tie(a.o / f"local/code_{n}.npy", S / f"local/code_{n}.npy")
    for f in (S / "local").glob("real_*.npz"):
        tie(a.o / "local" / f.name, f)
    again = argparse.Namespace(**{**vars(a), "o": a.o / "control"})
    tie(a.o / "control/local/code_c42.npy", S / "local/code_c42.npy")
    N.block_one(again, "c42")
    (a.o / "record.json").write_text(json.dumps({"g42": {"what": NAME, "file": FILE, "sha256": sha256((a.adni / FILE).read_bytes()).hexdigest()[:12], "people": len(who)}}, indent=1))
    print("CODES", len(old) + 1, flush=True)


def known(a):
    N.known(a)


def real(a):
    from joblib import Parallel, delayed

    jobs = [(a, g, w, v, "g42") for v in N.VARIANTS for g in N.GRAPHS for w in ("unseen", "everyone")]
    again = argparse.Namespace(**{**vars(a), "o": a.o / "control"})
    jobs += [(again, g, w, "main", "c42") for g in N.GRAPHS for w in ("unseen", "everyone")]
    Parallel(n_jobs=a.jobs)(delayed(N.real_one)(*t) for t in jobs)
    for f in list((a.o / "local").glob("real_*_g42.npz")):
        for n in ("g1", "g2"):
            tie(f.with_name(f.name.replace("_g42.", f"_{n}.")), f)
    print("REAL", len(jobs), flush=True)


def control(a):
    """Gate 2: the known-answer numbers of every older network, and the usual network's real graphs, against stage 434's."""
    S, far = a.adni / "stage434", {}
    before, now = N.runs([*BEFORE, "FreeSurfer"]), N.runs([*N.KINDS, "FreeSurfer"])
    extra = 3  # the shuffled block, nothing adjusted for, the measure itself
    at = [now.index(n) for n in before] + [len(now) + i for i in range(extra)]
    for what in ("main", "all", "double", "measures"):
        x, y = N.take(a.o / f"local/known_{what}.npz"), N.take(S / f"local/known_{what}.npz")
        if int(x["n"]) != int(y["n"]) or int(x["pool"]) != int(y["pool"]):
            raise SystemExit("other people in the known-answer test")
        far[f"known {what}"] = max(float(np.abs(x[w][:, at] - y[w]).max()) for w in ("link", "false", "left"))
    x, y = N.take(a.o / "local/known_graph.npz"), N.take(S / "local/known_graph.npz")
    far["known graph"] = max(float(np.abs(np.asarray(x[n], float) - np.asarray(y[n], float)).max()) for n in before)
    for f in (a.o / "control/local").glob("real_*.npz"):
        x, y = N.take(f), N.take(S / "local" / f.name)
        far[f.stem] = max(float(np.abs(np.asarray(x[w], float) - np.asarray(y[w], float)).max()) for w in ("n", "brain", "pair", "pc", "brain_s", "pair_s", "pc_s"))
    out = {"pieces": len(far), "largest distance": max(far.values()), "where": max(far, key=far.get), "ok": len(far) == 9 and max(far.values()) <= 1e-6}
    (a.o / "control.json").write_text(json.dumps(out, indent=1))
    print("CONTROL", json.dumps(out), flush=True)


def result(a):
    N.result(a)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("do", choices=["codes", "known", "real", "control", "result"])
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    a.any, a.train = bool(os.environ.get("S434_ANY")), int(os.environ.get("S434_ANY", N.N_TRAIN))
    (a.o / "local").mkdir(parents=True, exist_ok=True)
    if a.do != "codes":
        a.K = json.loads((a.o / "pilot.json").read_text())["chosen"]
    import brain482

    getattr(brain482, a.do)(a)
