"""Stage 482 (rules: RULES.md), parts A, B and D: stage 433's program (bio433.py, as it is) with one more network, stage 476's agnostic fine detail. Processor only, saved codes, no training.

  python graph482.py codes|graph|nodes|reads|links|control|result O --adni A [--jobs J]

The older networks' pieces are stage 433's, linked and not made again. `control` holds two of them, made again from their files, against the saved ones. Files with one row a person stay in O on the cluster.
"""
import argparse
import json
import os
from hashlib import sha256
from pathlib import Path

import numpy as np

import bio433 as B
import graph418 as G4

OLD, NEW, STAND = "ceqrabw", "g42", ("g1", "g2")  # one trained copy, which stands in all three places
CONTROL = ("c42", "e42")
NAME = "contrastive + agnostic fine detail"
SAME, LOOSE = 1e-6, {"shuffled": 1e-3, "smallest": 1e-2}  # gate 2; shuffled markers: rounding can tip the reader's choice between two useless settings
FILE = "stage476/exports/" + B.two.format("aimpairs476F_", "aeenc").format(42)
B.KINDS = {"g": (NAME, FILE), **{k: B.KINDS[k] for k in OLD}}
B.MAIN = "g" + OLD  # the family of the link tests: 5 markers x 8 networks
B.ASK = [("g", "c"), ("g", "e")]
B.BESIDE = [("g", "q"), ("g", "r"), ("q", "c"), ("r", "e"), ("c", "e")]


def tie(new, old):
    """`new` is a link to a finished piece."""
    if not old.exists():
        raise SystemExit(f"not there: {old}")
    if not new.exists():
        new.symlink_to(old.resolve())


def load(A, file, name):
    """A saved code, checked as bio433.codes checks it."""
    f, who = A / file, B.ids_of(A)
    with np.load(f) as d:
        x, ids = (np.concatenate([d[f"{w}_{t}"] for t in ("train", "val", "test")], axis=ax) for w, ax in (("code", 1), ("ids", 0)))
        meta = json.loads(str(d["meta"]))
    if x.shape != (2, len(who), 512) or not np.isfinite(x).all() or not np.array_equal(ids.astype(str), who):
        raise SystemExit(f"{name}: another size, not finite, other people or another order")
    if meta["step"] != 20000 or not f.name.startswith(str(meta["run"])):
        raise SystemExit(f"{name}: another run or step")
    return x, {"file": file, "sha256": sha256(f.read_bytes()).hexdigest()[:12], "step": meta["step"], "people": len(who), "same people and order": True}


def codes(a):
    O, A, S = a.o, a.adni, a.adni / "stage433"
    for at in (O, O / "control"):
        for d in ("codes", "local", "parts", "reads", "seven"):
            (at / d).mkdir(parents=True, exist_ok=True)
        tie(at / "local/people.npz", A / "stage384/local/people.npz")
        tie(at / "people.npz", S / "people.npz")
    (O / "people.json").write_text((S / "people.json").read_text())
    p, old = B.Q.people_of(O, "all"), [f"{k}{s}" for k in OLD for s in B.SEEDS]
    record = {n: v for n, v in json.loads((S / "record.json").read_text()).items() if n in old}
    for n, file, at in [(NEW, FILE, O), *((n, B.KINDS[n[0]][1].format(n[1:]), O / "control") for n in CONTROL)]:
        x, note = load(A, file, n)
        if n == NEW:
            record[n] = {"what": NAME, "seed": 42, **note}
        elif note["sha256"] != record[n]["sha256"]:
            raise SystemExit(f"{n}: another file than stage 433's")
        np.save(at / f"codes/{n}.npy", x)
        if not (at / f"local/gram_{n}.npz").exists():
            B.J.save(at, n, list(x), p)
    for n in STAND:
        tie(O / f"codes/{n}.npy", O / f"codes/{NEW}.npy")
    for n in old:
        tie(O / f"codes/{n}.npy", S / f"codes/{n}.npy")
        tie(O / f"seven/{n}.npy", S / f"seven/{n}.npy")
        for f in [*(f"parts/{n}_{h}.npz" for h in B.HOWS), *(f"seven/node_{n}_{m}.npz" for m in B.MARKERS), *(f"reads/{n}_{g}.npz" for g in B.GROUPS)]:
            tie(O / f, S / f)
    for f in ["parts/true_side.npz", *(f"parts/{k}{s}_X_side.npz" for k in "eb" for s in B.SEEDS), *(f"seven/node_true_{m}.npz" for m in B.MARKERS), *(f"reads/{n}_{g}.npz" for n in ("FreeSurfer", "age and sex") for g in B.GROUPS)]:
        tie(O / f, S / f)
    (O / "record.json").write_text(json.dumps(record, indent=1))
    print("CODES", len(record), flush=True)


def todo(a):
    """The new network in O, the two old ones in O/control."""
    return [(a.o, NEW), *((a.o / "control", n) for n in CONTROL)]


def stand(O, *files):
    """The one copy's pieces also under its two other names."""
    for f in files:
        for n in STAND:
            tie(O / f.format(n), O / f.format(NEW))


def graph(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(G4.one)(at, at, n, h) for at, n in todo(a) for h in B.HOWS)
    Parallel(n_jobs=a.jobs)(delayed(B.seven_one)(at, n) for at, n in todo(a))
    stand(a.o, *(f"parts/{{}}_{h}.npz" for h in B.HOWS), "seven/{}.npy")
    print("GRAPHS", len(todo(a)), flush=True)


def nodes(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(B.node_one)(at, n, m) for at, n in todo(a) for m in B.MARKERS)
    stand(a.o, *(f"seven/node_{{}}_{m}.npz" for m in B.MARKERS))
    print("NODES", len(todo(a)), flush=True)


def reads(a):
    from joblib import Parallel, delayed

    Parallel(n_jobs=a.jobs)(delayed(B.read_one)(at, n, g) for g in B.GROUPS for at, n in todo(a))
    stand(a.o, *(f"reads/{{}}_{g}.npz" for g in B.GROUPS))
    print("READS", len(todo(a)), flush=True)


def link_one(O, marker, level, which):
    """bio433.link_one; the workers load this module first, and so the eight networks above."""
    B.link_one(O, marker, level, which)


def links(a):
    from joblib import Parallel, delayed

    import graph482 as me

    jobs = [(m, lv, w) for m in B.MARKERS for lv, w in [*((lv, "new") for lv in B.LEVELS), ("base", "fs")]]
    Parallel(n_jobs=a.jobs)(delayed(me.link_one)(a.o, *t) for t in jobs)
    print("LINKS", len(jobs), flush=True)


def control(a):
    """Gate 2: what was made again against what stage 433 saved."""
    S, far, loose = a.adni / "stage433", {}, {}
    gap = lambda x, y: float(np.nanmax(np.abs(np.asarray(x, float) - np.asarray(y, float)), initial=0))  # noqa: E731
    for n in CONTROL:
        for f in [*(f"parts/{n}_{h}.npz" for h in B.HOWS), *(f"seven/node_{n}_{m}.npz" for m in B.MARKERS), *(f"reads/{n}_{g}.npz" for g in B.GROUPS)]:
            with np.load(a.o / "control" / f) as x, np.load(S / f) as y:
                if set(x.files) != set(y.files):
                    raise SystemExit(f"{f}: other contents")
                if any(np.isnan(np.asarray(x[k], float)).tolist() != np.isnan(np.asarray(y[k], float)).tolist() for k in x.files):
                    raise SystemExit(f"{f}: gaps in other places")
                far[f] = max(gap(x[k], y[k]) for k in x.files if k.split("|")[-1] not in LOOSE)
                for w in LOOSE:
                    loose[w] = max([loose.get(w, 0.0), *(gap(x[k], y[k]) for k in x.files if k.split("|")[-1] == w)])
        far[f"seven/{n}"] = float(np.abs(np.load(a.o / f"control/seven/{n}.npy") - np.load(S / f"seven/{n}.npy")).max())
    for m in B.MARKERS:
        for lv, w in [*((lv, "new") for lv in B.LEVELS), ("base", "fs")]:
            with np.load(a.o / f"reads/link_{m}_{lv}_{w}.npz") as x, np.load(S / f"reads/link_{m}_{lv}_{w}.npz") as y:
                keys = [k for k in x.files if "|" in k and k[0] in OLD]
                if len(keys) != 3 * len(OLD) or int(x["n"]) != int(y["n"]):
                    raise SystemExit(f"link tests of {m}, {lv}: other networks or people")
                far[f"link {m} {lv} {w}"] = max(float(np.abs(x[k][:2] - y[k][:2]).max()) for k in keys)  # T and p; the planted links were drawn in another order
    out = {"pieces": len(far), "largest distance": max(far.values()), "where": max(far, key=far.get), "shuffled markers": loose, "ok": max(far.values()) <= SAME and all(loose[w] <= v for w, v in LOOSE.items())}
    (a.o / "control.json").write_text(json.dumps(out, indent=1))
    print("CONTROL", json.dumps(out), flush=True)


def result(a):
    B.result(a)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("codes", "graph", "nodes", "reads", "links", "control", "result"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    import graph482

    getattr(graph482, a.what)(a)
