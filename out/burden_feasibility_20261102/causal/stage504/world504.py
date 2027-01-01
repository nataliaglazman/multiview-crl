"""Stage 504: adds the codes that this stage needs to the made-up world of stage 499 (world499.py, scanners "same") after that stage's job has run there. No real data.   python world504.py ADNI WORLD
As there, 60 patterns are anatomy that every network holds and 240 are detail that the region networks hold; here the volumes need the shared part of both. Which whole-brain 1 mm network holds the detail depends on WORLD (words if the gain is clear; on this base question 1 lies at the bar):
  regions   none.      1 ADDS, 2a ADDS, 2b ADDS: it is the regions                 close   W.   1 ADDS, 2a ADDS, 2b NOTHING: small matches add as much
  any       C and W.   1 ADDS, 2a NOTHING, 2b NOTHING: any other 1 mm network      none    none, and the regions' detail is as quiet as in the other networks.   All NOTHING
  takes     M.         No right word: its 512 numbers hold as much of the detail as the regions' (.252, .251), but its answers pass on a part only, so the regions still add"""
import json
import os
import sys
from pathlib import Path

import numpy as np

import world499 as Y

HOLDS = {"regions": "", "close": "W", "any": "CW", "takes": "M", "none": ""}
ADDS, NOT = "ADDS", "NOTHING TO ADD"
RIGHT = {"regions": {"1": ADDS, "2a": ADDS, "2b": ADDS}, "close": {"1": ADDS, "2a": ADDS, "2b": NOT}, "any": {"1": ADDS, "2a": NOT, "2b": NOT}, "takes": {}, "none": {"1": NOT, "2a": NOT, "2b": NOT}}   # in the four studies


def main(adni, world):
    import score460
    import torch
    from joblib import Parallel, delayed

    import score481 as S
    import score486 as E
    import score492 as X
    import score504 as F
    import world504 as me

    A, (split, others) = Path(adni), Y.sizes()
    n, m = sum(split), sum(others)
    ends = np.cumsum((0, *split))
    ids, parts, study = np.load(A / "stage384/ids.npy").astype(str), {k: slice(*ends[i:i + 2]) for i, k in enumerate(Y.SPLITS)}, np.repeat(np.arange(4), others)
    shared, own, new = Y.patterns("same", np.random.default_rng([499, 1]))   # those of the world that is there
    r = np.random.default_rng(9)
    there, turn = r.permutation(m + 100)[:m], r.permutation(m)
    with np.load(A / "stage425/people.npz") as d:
        assert np.array_equal(d["rows"], there) and len(ids) == n, "another world"
    put = lambda f, **x: ((A / f).parent.mkdir(parents=True, exist_ok=True), np.savez(A / f, **x))

    def code(k, i, s):
        loud = (1, .1) if k in HOLDS[world] or k == "B" else (.1, .1) if k == "M" else (.15, .25)
        return Y.coded(shared, own, new, "same", study, np.random.default_rng([504, i, s]), 512, *loud)

    def save(f, x, fresh):
        put(f, **{f"code_{a}": x[:, b] for a, b in parts.items()}, **{f"ids_{a}": ids[b] for a, b in parts.items()}, meta=json.dumps({"made": "up", "step": 20000}))
        if fresh:
            put(fresh, code=x[:, n:][:, turn], rows=there[turn], study=study[turn], who_file="made up")

    save(F.BLURRED, code("B", 9, 42), None)
    for s in Y.SEEDS if world == "none" else ():   # stage 499's pieces with the regions are then another P's: question 3 and N+P are not to be looked at
        save(F.OLD["P"].format(s), code("P", 8, s), f"{F.FRESH['P'][0]}/codes/{F.FRESH['P'][1]}{s}.npz")
    for s in Y.SEEDS:
        got = {k: code(k, i, s) for i, k in enumerate("MCW")}
        for k, x in got.items():
            folder, letter = F.FRESH[k]
            save(F.OLD[k].format(s), x, f"{folder}/codes/{letter}{s}.npz")
        g = np.random.default_rng([494, s])
        weight, bias = (g.standard_normal((356, 512)) * np.geomspace(1, .1, 356)[:, None] / 512 ** .5).astype(np.float32), g.standard_normal(356).astype(np.float32)
        (A / "runs" / F.NEW_RUN.format(s)).mkdir(parents=True, exist_ok=True)
        torch.save({"step": 20000, "small": {f"say.{v}.{k}": torch.from_numpy(q) for v in range(2) for k, q in (("weight", weight), ("bias", bias))}}, A / f"runs/{F.NEW_RUN.format(s)}/model_20000.pt")
        old = [c[:n].astype(np.float64) for c in got["M"]]
        said, here = X.L.turned(E.answers([E.trainers(c, slice(0, split[0])) for c in old], weight.astype(np.float64), bias.astype(np.float64))), A / f"stage493/net/score/s{s}"
        X.W.start(here, A)
        (here / "local/trips").mkdir(exist_ok=True)
        for name, x in (("said1", said), ("plain1", [c[:n].astype(np.float64) for c in got["C"]])):
            np.savez(here / f"local/set_{name}.npz", t1=x[0], flair=x[1])
        both = X.answers(A, s, ids)[0]
        np.savez(A / f"stage492/local/set_N{s}.npz", t1=both[0], flair=both[1])
    jobs = int(os.environ.get("S504_JOBS", 4))
    Parallel(n_jobs=jobs, batch_size=1)([delayed(me.before)(A, name, s) for name in ("said1", "plain1", "N", "c", "n") for s in Y.SEEDS])
    print("WORLD", world, "MADE", flush=True)


def judge(world, answer):
    """Each question's word in the four studies beside the planted truth."""
    for q, right in RIGHT[world].items():
        d, said = answer["same agreement"][q], answer["words"][q]
        print(f"{world}, {q}: {said}, {'right' if said == right else f'planted: {right}'}" + ("" if d is None else "; " + ", ".join(f"{d[k][0]:+.4f} [{d[k][1]:+.4f}, {d[k][2]:+.4f}]" for k in ("read|both kinds", "other|both kinds"))))
    print("what follows:", answer["words"]["what follows"], "|", answer["words"]["where it comes from"])
    print("TRIAL DONE", world)


def before(A, name, s):
    """What stages 493, 492 and 460 would have saved: their own programs."""
    import score460
    import score481 as S
    import score492 as X

    if name == "N":
        X.piece(A / "stage492", f"N{s}")
    elif len(name) > 1:
        S.SWAPPED = (*S.SWAPPED, "said1", "plain1")
        S.trip_one(A / f"stage493/net/score/s{s}", name, 0)
    else:
        score460.read(A / "stage460", A, f"{name}{s}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
