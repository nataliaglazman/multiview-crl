"""Stage 495, follow-up (RULES_flair.md): the line of alignment against graphs, and the networks, from T1 alone and from FLAIR alone.
  python flair495.py nets | formula | look [jobs] | show"""
import json
import sys
from pathlib import Path

import numpy as np

import new495 as N

O, F1, N1 = N.O, N.F1, N.N1
LINE = (0.0, .5, .75, 1.25, 2.0, 3.0)
F1.VERSIONS |= {f"t{t:g}": (f"line{t:g}", 0, 0) for t in LINE}
NETS = [(v, s) for v in "nsc" for s in N.SEEDS]
TASKS = [(f"t{t:g}", 42, h) for h in ("FLAIR", "T1") for t in LINE] + [(v, s, h) for h in ("FLAIR", "T1") for v, s in NETS] + [("t0.75", 42, "side"), ("t1.25", 42, "side")]


def nets():
    N1.codes()


def formula():
    """As new495.formula, with the penalty that it chose."""
    N.older()
    import pairs476 as P

    both, n, at = N.scans()
    held_back = json.loads((N.HERE / "back/formula.json").read_text())["held back"]
    places = []
    for x in both:
        y = N.numbers(x, N.brain_of(x, n))
        places.append(P.places(N.scaled(y, n), n))
        del y
    P.ALPHAS = np.array([held_back])
    told, _ = P.ask(places, n, P.choose(places, n))
    s = told[0][:n].std(0)
    for t in LINE:
        np.savez(O / f"local/line{t:g}_42.npz", clean=N.turn_down([x[at] for x in told], s, t))
    print("LINE DONE", n, "training people", len(s), flush=True)


def one(version, seed, how, p):
    """Stage 491's program for the graph; beside it the 253 measures from one scan type."""
    import align474 as M
    import read420 as A

    import bias304 as B

    if version.startswith("t"):
        with np.load(O / f"local/{F1.VERSIONS[version][0]}_42.npz") as d:
            N1.WIDTH[version] = float(d["clean"].shape[2])
    N1.one(version, seed, how, p)
    path = O / f"parts/read_{version}_{seed}_{how}.npz"
    if how == "side" or path.exists():
        return
    big, _ = F1.measures(p)
    new, w = np.flatnonzero(p.held), B.weights(int(p.held.sum()), p.seed)
    v = {"T1": 0, "FLAIR": 1}[how]
    k = np.stack([M.gram(c[v], fit) for (fit, _), c in zip(p.folds, F1.made(version, seed, p))])
    read = A.predicted(p, k, np.full(5, N1.WIDTH.get(version, 512.0)), big)[new]
    groups, gw = A.P.groups_of()
    np.savez(path, measures=1 - B.unread(w, big[new], read) @ gw[:253, groups.index(A.MAIN)])


def look(jobs):
    from joblib import Parallel, delayed

    import flair495 as me

    p = F1.people()
    (O / "parts").mkdir(exist_ok=True)
    Parallel(n_jobs=jobs)(delayed(me.one)(*t, p) for t in TASKS)
    print("LOOK DONE", len(TASKS), flush=True)


def ends(x):
    """(copies, 1 + subsets) of the graph score: stage 489's; one copy: the people's part alone."""
    import answer489 as A9

    x = np.atleast_2d(x)
    if len(x) > 1:
        return [float(q) for q in A9.ends(x)[:3]] + [x[:, 0].tolist()]
    half = 1.96 * 2 * float(x[0, 1:].std())
    return [float(x[0, 0]), float(x[0, 0]) - half, float(x[0, 0]) + half, x[:, 0].tolist()]


def draws(x):
    """(copies, 1 + draws) of a reading: people as drawn, the copies drawn again with them (stage 406)."""
    x = np.atleast_2d(x)
    pick = np.random.default_rng([406, len(x)]).integers(0, len(x), (x.shape[1] - 1, len(x)))
    d = x[:, 1:][pick, np.arange(x.shape[1] - 1)[:, None]].mean(1)
    return [float(x[:, 0].mean()), *(float(q) for q in np.percentile(d, [2.5, 97.5])), x[:, 0].tolist()]


def show():
    F1.people()
    said, line = json.loads((N.HERE / "back/answer.json").read_text())["versions"], json.loads((N.HERE / "back/extra.json").read_text())
    part = lambda v, s, h, what="score": np.load(O / f"parts/{v}_{s}_{h}.npz")[what]
    read = lambda v, s, h: np.load(O / f"parts/read_{v}_{s}_{h}.npz")["measures"]
    seeds = lambda v: (42,) if v.startswith("t") else N.SEEDS
    get = lambda v, h, what="score": np.stack([part(v, s, h, what) for s in seeds(v)])
    of = lambda v, h: np.stack([read(v, s, h) for s in seeds(v)])
    old = {"t1.25": "k", "t0.75": "m", "n": "n", "s": "s", "c": "c"}
    far = {f"one scan {v}": abs(float((get(v, "T1")[:, 0] + get(v, "FLAIR")[:, 0]).mean() / 2) - said[o]["one scan"][0]) for v, o in old.items()}
    far |= {f"both {v}": abs(float(part(v, 42, "side")[0]) - said[o]["F1"][0]) for v, o in list(old.items())[:2]}
    ok = max(far.values()) <= .005
    a, b = "t0", "t1.25"
    loss = {h: get(a, h) - get(b, h) for h in ("FLAIR", "T1")}
    g = {"1, FLAIR alone": ends(loss["FLAIR"]), "2, T1 alone": ends(loss["T1"]), "2, T1's loss minus FLAIR's": ends(loss["T1"] - loss["FLAIR"]),
         "t 0 minus t 3, FLAIR alone": ends(get(a, "FLAIR") - get("t3", "FLAIR")), "t 0 minus t 3, T1 alone": ends(get(a, "T1") - get("t3", "T1"))}
    g |= {f"{x} - c, {h} alone": ends(get(x, h) - get("c", h)) for x in "ns" for h in ("FLAIR", "T1")}
    r = {f"{x} - c, {h} alone": draws(of(x, h) - of("c", h)) for x in "ns" for h in ("FLAIR", "T1")} | {f"t 0 minus t {t:g}, {h} alone": draws(of(a, h) - of(f"t{t:g}", h)) for t in (1.25, 3.0) for h in ("FLAIR", "T1")}
    m, q = g["1, FLAIR alone"], r["n - c, FLAIR alone"]
    words = {"1": "SHARED INFORMATION IS LOST" if m[0] >= .05 and m[1] > 0 else "NOT FLAIR'S" if m[2] < .05 else "CAN'T TELL", "3": "SHARED INFORMATION IS LEFT OUT" if q[0] >= .015 and q[1] > 0 else "NOT SHOWN" if q[2] < .015 else "CAN'T TELL"}
    rows = {v: {h: {"F1": float(get(v, h)[:, 0].mean()), "253 measures": float(of(v, h)[:, 0].mean()), "seven": float(get(v, h, "whole")[:, 0].mean()), "own parts of the seven": float(get(v, h, "own")[:, 0].mean()),
                    "seven, each": get(v, h, "whole")[:, 0].mean(0).tolist()} for h in ("T1", "FLAIR")} for v in [f"t{t:g}" for t in LINE] + list("nsc")}
    (O / "flair.json").write_text(json.dumps({"gate": {"ok": ok, "distances": far}, "words": words, "graph gaps": g, "reading gaps": r, "versions": rows}, indent=1))
    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    L = [f"GATE {'PASS' if ok else 'FAIL'}: largest distance {max(far.values()):.4f}"] + ([f"1: {words['1']}: {f(m)}", f"3: {words['3']}: {f(q)}", "", "graph score"] + [f"  {k}: {f(v)}" for k, v in g.items()] + ["253 measures"] + [f"  {k}: {f(v)}" for k, v in r.items()] if ok else [json.dumps(far)])
    if ok:
        L += ["", "version | F1 T1, FLAIR | 253 measures T1, FLAIR | seven T1, FLAIR | their own parts T1, FLAIR"]
        L += [f"  {v} | " + " | ".join(f"{q['T1'][k]:.3f}, {q['FLAIR'][k]:.3f}" for k in ("F1", "253 measures", "seven", "own parts of the seven")) for v, q in rows.items()]
    (O / "flair.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    import flair495 as me

    a = sys.argv[1:]
    {"nets": me.nets, "formula": me.formula, "look": lambda: me.look(int((a[1:] or [8])[0])), "show": me.show}[a[0]]()
