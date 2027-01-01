"""Stage 488 (rules: RULES.md), part C: stage 434's program (brain434.py, as it is) with three more networks (the new network's answers s and code n, stage 482's agnostic g), each as one node of a causal graph. Processor only, no training.

  python brain488.py codes|known|real|control|result O --adni A [--jobs J]      (O: stage 488's folder for this part)

The older networks' real graphs are stage 434's, linked. The known-answer test is run again for all of them, which costs a minute, and must give stage 434's numbers.
"""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

import brain434 as N

NAMES = {"s": "new network, its answers", "n": "new network, its code", "g": "contrastive + agnostic fine detail"}
FILES = {"s": "stage486/local/set_said.npz", "n": "stage481/exports/" + N.two.format("aimalign481_", "aeenc").format(42), "g": "stage476/exports/" + N.two.format("aimpairs476F_", "aeenc").format(42)}
BEFORE = [k for k in N.KINDS if k not in NAMES]  # this file is loaded twice
N.KINDS = {**{k: N.KINDS[k] for k in BEFORE}, **{k: (NAMES[k], FILES[k]) for k in NAMES}}  # last, so that the older ones keep their places
N.MAIN = "ceqrabw" + "".join(NAMES)
N.PAIRS = [("s", "c"), ("s", "e"), ("n", "c"), ("n", "e"), ("s", "g"), ("s", "n"), ("n", "g"), ("g", "c"), ("g", "e"), ("s", "q"), ("s", "r"), ("q", "c"), ("r", "e"), ("c", "e")]


def tie(new, old):
    if not old.exists():
        raise SystemExit(f"not there: {old}")
    if not new.exists():
        new.symlink_to(old.resolve())


def codes(a):
    """The new codes and their components, fitted as stage 434 fits them; everything of the older networks linked."""
    S, who = a.adni / "stage434", np.load(a.adni / "stage384/ids.npy").astype(str)
    (a.o / "control/local").mkdir(parents=True, exist_ok=True)
    for f in ("people.json", "pilot.json", "repeat325.json"):
        (a.o / f).write_text((S / f).read_text())
    for at in (a.o, a.o / "control"):
        tie(at / "local/people.npz", S / "local/people.npz")
    record = {}
    for k, file in FILES.items():
        with np.load(a.adni / file) as d:
            x = np.stack([d["t1"], d["flair"]]) if k == "s" else np.concatenate([d[f"code_{t}"] for t in ("train", "val", "test")], axis=1)
            ids = who if k == "s" else np.concatenate([d[f"ids_{t}"] for t in ("train", "val", "test")]).astype(str)
        if x.shape[:2] != (2, len(who)) or (k != "s" and x.shape[2] != 512) or not np.isfinite(x).all() or not np.array_equal(ids, who):
            raise SystemExit(f"{k}: another size, not finite, other people or another order")
        np.save(a.o / f"local/code_{k}42.npy", np.column_stack([x[0], x[1]]).astype(np.float64))
        N.block_one(a, f"{k}42")
        for n in (f"{k}1", f"{k}2"):  # one trained copy, which stands in all three places
            tie(a.o / f"local/code_{n}.npy", a.o / f"local/code_{k}42.npy")
            tie(a.o / f"local/block_{n}.npz", a.o / f"local/block_{k}42.npz")
        record[f"{k}42"] = {"what": NAMES[k], "file": file, "sha256": sha256((a.adni / file).read_bytes()).hexdigest()[:12], "people": len(who), "numbers a scan": x.shape[2]}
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
    (a.o / "record.json").write_text(json.dumps(record, indent=1))
    print("CODES", len(old) + len(record), flush=True)


def known(a):
    N.known(a)


def real(a):
    from joblib import Parallel, delayed

    jobs = [(a, g, w, v, f"{k}42") for k in NAMES for v in N.VARIANTS for g in N.GRAPHS for w in ("unseen", "everyone")]
    again = argparse.Namespace(**{**vars(a), "o": a.o / "control"})
    jobs += [(again, g, w, "main", "c42") for g in N.GRAPHS for w in ("unseen", "everyone")]
    Parallel(n_jobs=a.jobs)(delayed(N.real_one)(*t) for t in jobs)
    for k in NAMES:
        for f in list((a.o / "local").glob(f"real_*_{k}42.npz")):
            for n in (f"{k}1", f"{k}2"):
                tie(f.with_name(f.name.replace(f"_{k}42.", f"_{n}.")), f)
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
    import brain488

    getattr(brain488, a.do)(a)
