"""Stage 499: made-up people, volumes and codes with known contents, laid out as on the cluster after stage 492. No real data.   python world499.py ADNI WORLD SCANNERS
Every code is made of 300 weak patterns, each seen by T1 and FLAIR partly alike (S, shared) and partly each in its own way (O, own), tuned to the known group numbers and to how slowly the join's agreement rises with the trips (NOTES.md).
60 patterns are anatomy that every network holds; 240 are detail that the region networks hold and the new network hardly does. The codes are the same in every WORLD. What the volumes need besides the anatomy is not:
  shared   S of the detail.   Right: ADDS                       one      O of the detail.   Right: NOTHING TO ADD
  mixed    S and O alike.     No single right word              nothing  nothing.           Right: NOTHING TO ADD
SCANNERS, what differs in the four other studies (each study shifts every number in any case):
  same     nothing else                 moved    O lies in other directions than in ADNI         more     as much of O again, in directions ADNI doesn't have
  less     T1 and FLAIR share less      better   they share more                                 swapped  they share other details than in ADNI: half of them more, half less
S499_SMALL=1: 776 and 450 people instead of 1,552 and 1,354 (then S409_TRAIN=560 S476_TRIAL=1 for the programs)."""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SEEDS, SPLITS = (42, 1, 2), ("train", "val", "test")
RIGHT = {"shared": "ADDS", "one": "NOTHING TO ADD", "nothing": "NOTHING TO ADD"}
A, B = 60, 240   # patterns
SHARED = np.r_[np.linspace(.95, .35, A), np.random.default_rng(499).permutation(np.linspace(.95, .1, B))]   # how alike T1 and FLAIR see each pattern, on ADNI
HEART = .6       # how far a network pulls the two codes of its training people together: the usual network's agree .93 in them and .61 in new people (stage 474)


def sizes():
    small = bool(os.environ.get("S499_SMALL"))
    return ((560, 138, 78), (225, 115, 75, 35)) if small else ((1121, 275, 156), (708, 351, 230, 65))


def patterns(scanners, r):
    """(shared part, [T1's own, FLAIR's own]) of the 300 patterns, people by patterns, each at its size, and which people are new."""
    (n, m), k = (sum(x) for x in sizes()), A + B
    new = np.arange(n + m) >= n
    fall = lambda q, p: np.arange(1, q + 1) ** -p / np.sqrt((np.arange(1, q + 1) ** (-2.0 * p)).sum())
    size, rho = np.r_[fall(A, .7), fall(B, .4)], SHARED
    there = {"less": .6 * rho, "better": 1 - .5 * (1 - rho), "swapped": np.where((np.arange(k) >= A) & (r.permutation(k) % 2 == 0), .9, np.where(np.arange(k) >= A, .25, rho))}.get(scanners, rho)
    much = np.where(new[:, None], there, rho)
    return r.standard_normal((n + m, k)) * np.sqrt(much) * size, [r.standard_normal((n + m, k)) * np.sqrt(1 - much) * size for _ in range(2)], new


def coded(shared, own, new, scanners, study, g, wide, detail, noise):
    """One network: number j means the same in both scan types. detail: how loud it holds the region networks' detail."""
    weight = np.r_[np.ones(A), np.full(B, detail)]
    load, away, level = g.standard_normal((A + B, wide)) * weight[:, None], g.standard_normal((2, A + B, wide)) * weight[:, None], 3 * g.standard_normal((2, wide))
    out = []
    for v in range(2):
        x = shared @ load + own[v] @ load
        if scanners in ("moved", "more"):
            x[new] = (shared @ load + own[v] @ away[v] + (own[v] @ load if scanners == "more" else 0))[new]
        x = x + noise * g.standard_normal(x.shape) + level[v]
        x[new] += .5 * g.standard_normal((4, wide))[study]
        out.append(x)
    out, first = np.stack(out), sizes()[0][0]
    middle = (out[:, :first] - level[:, None]).mean(0)   # learned by heart
    out[:, :first] += HEART * (middle + level[:, None] - out[:, :first])
    return out.astype(np.float32)


def volumes(world, shared, own, r, k, much=1.0):
    """k volumes of everybody, `much` of them the detail. They need most what both scan types show well, so that the step costs about as little reading as on ADNI."""
    a, b, unit = slice(0, A), slice(A, A + B), lambda x: x / x.std(0)
    mix = lambda x, on, w: unit(x)[:, on] * w @ r.standard_normal((on.stop - on.start, k))
    s, o = unit(mix(shared, b, SHARED[b] ** 8)), unit(mix(own[0], b, 1) + mix(own[1], b, 1))
    more = {"shared": s, "one": o, "mixed": (s + o) / 2 ** .5, "nothing": 0}[world]
    return unit(mix(shared, a, SHARED[a] ** 8)) + much * more + 1.3 * r.standard_normal((len(shared), k))


def networks(scanners, seed=499):
    """{(N, seed): raw 512 numbers, ...} for N, P and U, the pieces that `volumes` needs, and the study of every new person."""
    r, study = np.random.default_rng([seed, 1]), np.repeat(np.arange(4), sizes()[1])
    shared, own, new = patterns(scanners, r)
    make = lambda kind, s, *q: coded(shared, own, new, scanners, study, np.random.default_rng([seed, kind, s]), 512, *q)
    return {(k, s): make(i, s, *q) for i, (k, q) in enumerate((("N", (.1, .1)), ("P", (1, .1)), ("U", (.15, .25)))) for s in SEEDS}, shared, own, study


def main(adni, world, scanners):
    """The networks' own files, the people and volumes, then what stage 492 left on the cluster: made by its own functions."""
    import core281 as C
    import score425 as S
    import torch

    import score486 as E
    import score492 as X

    A_, (split, others) = Path(adni), sizes()
    n, m = sum(split), sum(others)
    ends = np.cumsum((0, *split))
    ids, parts = np.array([f"made{i:05d}" for i in range(n)]), {k: slice(*ends[i:i + 2]) for i, k in enumerate(SPLITS)}
    put = lambda f, **x: ((A_ / f).parent.mkdir(parents=True, exist_ok=True), np.savez(A_ / f, **x))
    code, shared, own, study = networks(scanners)
    r = np.random.default_rng(9)
    there, turn, names, head = r.permutation(m + 100)[:m], r.permutation(m), [x for g in S.GROUPS for x in S.LIST[g]], .1 * r.standard_normal(m)
    (A_ / "stage384").mkdir(parents=True, exist_ok=True)
    np.save(A_ / "stage384/ids.npy", ids)
    much = 2.0 if os.environ.get("S499_SMALL") else 1.0   # with few people a reader finds less of the detail
    y = volumes(world, shared, own, np.random.default_rng([499, 7]), len(names), much)[n:]
    put("stage425/people.npz", rows=there, study=study, y=y + r.standard_normal((4, len(names)))[study] + head[:, None], head=head, use=np.ones(len(names), bool), more=1 + .01 * r.standard_normal((m, 2)), who_file="made up")

    def save(f, x, new):   # the new people in another order, found by their rows
        put(f, **{f"code_{a}": x[:, b] for a, b in parts.items()}, **{f"ids_{a}": ids[b] for a, b in parts.items()}, meta=json.dumps({"made": "up", "step": 20000}))
        put(new, code=x[:, n:][:, turn], rows=there[turn], study=study[turn], who_file="made up")

    def said(x, s):
        g = np.random.default_rng([493, s])
        weight, bias = (g.standard_normal((292, 512)) * np.geomspace(1, .1, 292)[:, None] / 512 ** .5).astype(np.float32), g.standard_normal(292).astype(np.float32)
        return weight, bias, X.L.turned(E.answers([E.trainers(c.astype(np.float64), slice(0, split[0])) for c in x], weight.astype(np.float64), bias.astype(np.float64)))

    for s in SEEDS:
        save(X.FILES["P"].format(s), code["P", s], f"stage425/codes/r{s}.npz")
        save(X.FILES["U"].format(s), code["U", s], f"stage460/codes/p{s}.npz")
        run = X.V.RUN.format("aimalign481_", s)
        save(f"stage{481 if s == 42 else 487}/exports/{run}_step20000.npz", code["N", s], f"stage492b/codes/k{s}.npz")
        weight, bias, z = said(code["N", s][:, :n], s)
        (A_ / "runs" / run).mkdir(parents=True, exist_ok=True)
        torch.save({"step": 20000, "small": {f"say.{v}.{k}": torch.from_numpy(q) for v in range(2) for k, q in (("weight", weight), ("bias", bias))}}, A_ / f"runs/{run}/model_20000.pt")
        put(f"{'stage486' if s == 42 else f'stage487/s{s}'}/local/set_said.npz", t1=z[0], flair=z[1])
    formula = said(coded(shared, own, np.arange(n + m) >= n, scanners, study, np.random.default_rng([499, 3]), 512, .1, 0), 7)[2]
    put("stage492b/local/set_E0.npz", t1=formula[0][n:], flair=formula[1][n:])
    used, held = (355, 136) if os.environ.get("S499_SMALL") else (710, 272)   # ADNI's people with measures, part A of stage 492
    rows = np.sort(np.r_[r.choice(split[0], used, replace=False), split[0] + r.choice(n - split[0], held, replace=False)])
    for f, w in (("people", "shared"), ("people_one", "one")):   # whatever the world, ADNI's measures need shared detail, as the real ones do; people_one is for a planted fault
        put(f"stage418u/local/{f}.npz", y=volumes(w, shared, own, np.random.default_rng([499, 8]), 253, much)[rows], rows=rows, held=rows >= split[0], seed=C.BOOT_SEED_FS, cov=r.standard_normal((len(rows), 3)), at=np.arange(len(rows)), n_train=split[0])
    put("stage418u/local/own.npz", own=r.standard_normal((len(rows), 253)), size=r.standard_normal((len(rows), 10)))
    np.save(A_ / "stage418u/local/wmh.npy", np.zeros(len(rows)))
    left_by_492(A_, ids, X)
    print("WORLD", world, scanners, "MADE", flush=True)


def left_by_492(A_, ids, X):
    from joblib import Parallel, delayed

    import other492 as O

    B_, n = A_ / "stage492b", X.W.N
    for f in (B_, A_ / "stage460"):
        if not (f / "people.npz").exists():
            (f / "people.npz").symlink_to((A_ / "stage425/people.npz").resolve())
    O.codes(SimpleNamespace(o=B_, adni=A_))
    code = {("N", s): X.answers(A_, s, ids)[0] for s in SEEDS} | {("P", s): X.opened(A_ / X.FILES["P"].format(s), ids) for s in SEEDS}
    blocks = {q: X.block(x, n, q[0] == "N") for q, x in code.items()}
    O_ = A_ / "stage492"
    X.W.start(O_, A_)
    (O_ / "local/trips").mkdir(exist_ok=True)
    for s in SEEDS:
        for name, other in (("NP", ("P", s)), ("NN", ("N", X.NEXT[s]))):
            both = X.joined(blocks["N", s], blocks[other])
            np.savez(O_ / f"local/set_{name}{s}.npz", t1=both[0], flair=both[1])
    (B_ / "local/parts").mkdir(exist_ok=True)
    jobs, joins = int(os.environ.get("S499_JOBS", 4)), [f"{k}{s}" for k in ("NP", "NN") for s in SEEDS]
    Parallel(n_jobs=jobs, batch_size=1)([delayed(O.piece)(B_, k) for k in O.todo(B_) if "_" not in k and k[:2] != "PP"] + [delayed(X.piece)(O_, k) for k in joins])
    (O_ / "answer.json").write_text(json.dumps({"values": {f"{k}|{t}": {q: float(v[0]) for q, v in X.load(O_, k, t).items()} for k in joins for t in X.times(k)}}))


if __name__ == "__main__":
    main(*sys.argv[1:4])
