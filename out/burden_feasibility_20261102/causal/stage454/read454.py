"""Stage 454 (rules: RULES.md): bias left by the joined code, and what still adds to it. Stage 384's reader and bias, through stage 453's program. Nothing is trained; group results only leave the cluster.

  python read454.py prepare O ADNI --jobs J    gate 1, products between people
  python read454.py arms O --jobs J
  python read454.py bias O --jobs J
  python read454.py result O ADNI              gates 2 to 4, result.json, rule.txt; exit 1 if a gate fails
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import read384 as Q
import read453 as P

SEEDS = P.SEEDS
P.WHERE = {**{k: v for k, v in P.WHERE.items() if k != "T"}, **{f"r{s}": (f"stage330/joined/F16_s{s}.npz", 512) for s in SEEDS}}
Q.CODES = {k: f for k, (f, _) in P.WHERE.items()}
R = {s: [f"{g}s{s}" for g in P.G16] for s in SEEDS}
PAIRS = {42: (1, 2), 1: (42, 2), 2: (42, 1)}  # the second copies set beside each seed
two = lambda a, b: "n{}+n{}".format(*sorted((a, b), key=SEEDS.index))
JOINS = {
    **{f"r{s}": [f"r{s}"] for s in SEEDS}, **{f"R{s}": R[s] for s in SEEDS}, **{f"{k}{s}": [f"{k}{s}"] for k in "nd" for s in SEEDS},
    **{f"R{s}+{k}{s}": [*R[s], f"{k}{s}"] for k in "nd" for s in SEEDS}, **{two(a, b): two(a, b).split("+") for a, b in ((42, 1), (42, 2), (1, 2))},
    **{f"P42+{x}+n{s}": ["P42", x, f"n{s}"] for x in ("S", "P1", "P2") for s in SEEDS},
}
Q.ARMS = {k: [v] for k, v in JOINS.items()}
KINDS = {"Rs": "r{0}", "P16": "R{0}", "W": "n{0}", "P16+W": "R{0}+n{0}", "P16+U": "R{0}+d{0}"}
BIAS = [(f.format(s), "side") for f in KINDS.values() for s in SEEDS] + [(two(a, b), "side") for a, b in ((42, 1), (42, 2), (1, 2))] + [(f.format(s), "T1") for f in ("R{0}", "R{0}+n{0}") for s in SEEDS]
SAME = [f.format(s) for f in ("R{0}", "n{0}", "d{0}", "R{0}+n{0}", "R{0}+d{0}") for s in SEEDS]  # read by stage 453
LINE, KEEP = .010, 1e-4
WAYS = {"bias": "gentler adjustment", "usual": "usual adjustment"}
HALVED = {"Rs": 52, "W": 39}
OUT = ("ST147SV", "ST149SV", "ST148SV", "ST154SV", "ST28SA", "ST152SV", "ST153SV", "ST155SV")  # not among stage 395's 245


def one_gram(o, adni, k):
    import read454  # noqa: F401  a worker gets this stage's codes

    Q.gram(o, adni, k)


def prepare(o, adni, jobs):
    from joblib import Parallel, delayed

    (o / "local").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(adni / "stage384/local/people.npz", o / "local/people.npz")
    held, _ = P.held_rows(o)
    _, ids = P.code(adni, P.FIRST, None)
    for k in P.WHERE:
        P.code(adni, k, ids)
    Parallel(n_jobs=jobs)(delayed(one_gram)(o, adni, k) for k in P.WHERE)
    print(f"PREPARED {len(P.WHERE)} codes, {sum(len(i) for i in ids)} people, {len(held)} scored; gate 1 passes", flush=True)


def one(o, k, how, what):
    import read454

    (read454.Q.bias_part if what == "bias" else lambda o, *t: read454.Q.arm_part(o, "all", *t))(o, k, 0, how)


def go(o, jobs, todo, what):
    from joblib import Parallel, delayed

    (o / ("bias" if what == "bias" else "parts")).mkdir(exist_ok=True)
    Parallel(n_jobs=jobs, batch_size=1)(delayed(one)(o, *t, what) for t in todo)
    print(what.upper(), len(todo), flush=True)


def word(v, yes, no):
    return yes if v[0] >= LINE and v[1] > 0 else no if v[2] < LINE else "CAN'T TELL"


def result(o, adni):
    import all371 as M

    g = Q.groups()
    main = next(iter(g))
    raw = {t: dict(np.load(o / "bias/{}_0_{}.npz".format(*t))) for t in BIAS}
    side = {k: raw[k, "side"] for k, h in BIAS if h == "side"}
    apart = lambda a, b: float(np.abs(a - b).max())
    old = {k: np.load(adni / f"stage421/bias_run/bias/{k}_0_side.npz") for k in (f"{x}{s}" for x in "rn" for s in SEEDS)}
    keep = np.array([i for i, n in enumerate(M.NAMES) if n not in OUT])
    assert len(keep) == 245
    price = side["r42"]["price"]
    count = lambda x: int((x[keep] <= price[0][keep] / 2).sum())
    halved = {}
    for k, f in {**KINDS, "two copies of W": None}.items():
        each = [side[c]["bias"][0] for c in ([f.format(s) for s in SEEDS] if f else [k for k in side if k.startswith("n") and "+" in k])]
        halved[k] = {"middle of the copies": count(np.median(each, 0)), "each copy": [count(x) for x in each]}
    gates = {
        "1": "pass (prepare)",
        "2, largest distance to stage 453": max(apart(np.load(Q.file_of(o, "all", k, 0, h)), np.load(Q.file_of(adni / "stage453", "all", k, 0, h))) for k in SAME for h in Q.HOWS),
        "3, largest distance to stage 421's bias": max(apart(side[k][w], old[k][w]) for k in old for w in WAYS),
        "3, made-up studies": max(apart(side[k]["price"], old[k]["price"]) for k in old),
        "3, halved": [halved[k]["middle of the copies"] for k in HALVED],
        "4, readings beside the bias": max(apart(v["unread"], np.load(Q.file_of(o, "all", k, 0, h))) for (k, h), v in raw.items()),
    }
    a, b, c, d, e = list(gates.values())[1:]
    gates["pass"] = good = a <= KEEP and b <= Q.KEEP_BIAS and c <= 1e-9 and d == list(HALVED.values()) and e <= 1e-6
    if not good:
        print("RESULT A GATE FAILS", json.dumps(gates), flush=True)
        return False
    ends = lambda x: Q.ends(x, 95.0)
    left = lambda codes, way, n=main, h="side": np.mean([raw[k, h][way] @ g[n] for k in codes], axis=0)
    line = lambda k, s=Q.BOTH, n=main: Q.reading(o, k, s)[0] @ g[n]
    mean = lambda ks, s, n: np.mean([line(k, s, n) for k in ks], axis=0)
    of = {**{k: [f.format(s) for s in SEEDS] for k, f in KINDS.items()}, "two copies of W": [k for k in side if k.startswith("n") and "+" in k]}
    out = {"gates": gates, "nothing adjusted": float(price[0] @ g[main]), "halved, of 245": halved, "1": {}, "bias left": {}, "2": {}, "3": {}, "R2": {k: {s: ends(line(k, s)) for s in (Q.BOTH, "one scan")} for k in JOINS}}
    for way, said in WAYS.items():
        for k, codes in of.items():
            out["bias left"][f"{k}; {said}"] = {"mean": ends(left(codes, way)), "each copy": [float(raw[c, "side"][way][0] @ g[main]) for c in codes]}
            if k != "P16+W":
                out["1"][f"{k} less P16+W; {said}"] = {n: ends(left(codes, way, n) - left(of["P16+W"], way, n)) for n in g}
        for s in SEEDS:
            out["1"][f"P16 less P16+W, seed {s}; {said}"] = {main: ends(left([f"R{s}"], way) - left([f"R{s}+n{s}"], way))}
        out["1"][f"P16 less P16+W, T1 alone; {said}"] = {main: ends(left(of["P16"], way, h="T1") - left(of["P16+W"], way, h="T1"))}
        for k in ("P16", "P16+W"):
            out["bias left"][f"{k}, T1 alone; {said}"] = {"mean": ends(left(of[k], way, h="T1"))}
    passed = [v[0] >= LINE and v[1] > 0 for v in (out["1"][f"P16 less P16+W; {said}"][main] for said in WAYS.values())]
    sets = {("2", f"beside W{s}"): ([f"P42+S+n{s}"], [f"P42+P1+n{s}", f"P42+P2+n{s}"]) for s in SEEDS} | {("3", f"seed {s}"): ([f"R{s}+n{s}"], [two(s, t) for t in PAIRS[s]]) for s in SEEDS}
    for (q, name), (x, y) in sets.items():
        out[q][name] = {f"{s}; {n}": ends(mean(x, s, n) - mean(y, s, n)) for s, n in [(Q.BOTH, n) for n in g] + [("one scan", main)]}
    key = f"{Q.BOTH}; {main}"
    out["words"] = {"1": ("NO GAIN", "IN PART", "LEAVES LESS")[sum(passed)], "2": word(out["2"]["beside W42"][key], "STILL ADDS", "NOTHING LEFT TO GAIN"), "3": word(out["3"]["seed 42"][key], "PARCELS ADD", "NO MORE THAN A SECOND COPY")}
    (o / "result.json").write_text(json.dumps(out, indent=1))
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    lines = ["GATES PASS " + json.dumps(gates), f"1: {out['words']['1']}  (above 0: P16+W leaves less; line .010)"]
    lines += [f"  {q}; {n}: {f(x)}" for q, v in out["1"].items() for n, x in v.items() if n == main or q.startswith("P16 less P16+W; ")]
    lines += [f"  bias left, nothing adjusted {out['nothing adjusted']:.3f}"] + [f"  bias left, {k}: {f(v['mean'])}; copies " + " ".join(f"{x:.4f}" for x in v.get("each copy", [])) for k, v in out["bias left"].items()]
    lines += [f"  halved of 245, {k}: {v['middle of the copies']} {v['each copy']}" for k, v in halved.items()]
    for q, head, first in (("2", "small matches inside four parcels, beside W", "beside W42"), ("3", "P16+W less two copies of W", "seed 42")):
        lines += [f"{q}: {out['words'][q]}  ({head}; line .010)"] + [f"  {name}; {n}: {f(x)}" for name, v in out[q].items() for n, x in v.items() if name == first or n.endswith(main)]
    lines += ["R2"] + [f"  {k}: both scans {f(v[Q.BOTH])}; one scan {f(v['one scan'])}" for k, v in out["R2"].items()]
    (o / "rule.txt").write_text("\n".join(lines) + "\n")
    print("RESULT the gates pass; " + json.dumps(out["words"]), flush=True)
    return True


if __name__ == "__main__":
    import read454 as me  # one module, also for the workers

    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("prepare", "arms", "bias", "result"))
    p.add_argument("o", type=Path)
    p.add_argument("adni", type=Path, nargs="?")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if a.what == "prepare":
        me.prepare(a.o, a.adni, a.jobs)
    elif a.what == "result":
        raise SystemExit(0 if me.result(a.o, a.adni) else 1)
    else:
        me.go(a.o, a.jobs, [(k, h) for k in me.JOINS for h in Q.HOWS] if a.what == "arms" else me.BIAS, a.what)
