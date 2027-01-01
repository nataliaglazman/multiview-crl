"""Stage 481 (RULES.md): how well a person's two codes agree and what they tell, as they are and after stage 474's step. Processor only; files with one row a person stay in O on the cluster.
  python score481.py codes O --adni A [--new FILE] | reads | trips | protocol O --adni A [--jobs J] | step | net O --adni A"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import align474 as M
import check476 as W

TRIPS = (0, .1, .25, .5, 1, 2, 4)
W.FILES["old"] = ("stage476", "aimpairs476F_")
W.SAVED["old"] = (None, None, 165.8)
WORDS = {"old": "agnostic network (476)", "new": "alignment built in (481)", "plain": "usual contrastive", "detail": "LD, fine detail", "shared": "shared detail (attempt 25)", "big": "small matches and plain match", "asked": "the numbers asked for, no network"}
BEFORE = {"plain": (.268, .599), "detail": (.323, .344), "shared": (.319, .392), "big": (.318, .433), "old": (.322, .231)}   # reading, agreement (stage 476)
TRIPPED = {("plain", 1): (.2504, .6757), ("detail", 1): (.3047, .6395), ("shared", 1): (.2963, .6386), ("big", .1): (.3174, .5098), ("big", .25): (.3137, .5871), ("big", .5): (.3076, .6654), ("big", 1): (.2955, .7473), ("big", 2): (.2782, .8201), ("big", 4): (.2547, .8801)}   # stage 474, seed 42
KEEP, MORE, WORSE, FAR = -.03, .015, -.005, -.015
PARTS = ("read", "own", "faint")
ALONE, SWAPPED = (0, 1), ("old", "new", "plain", "detail")   # where T1 and FLAIR are also read alone; which networks' readers are also used on the other scan type


# --- making and reading the codes --------------------------------------------------------------------------------------


def codes(a):
    """The finished networks' codes, and the new one's if --new gives its file."""
    O, A = a.o, a.adni
    p, ids, _ = W.start(O, A)
    files = {k: A / folder / "exports" / f"{W.RUN.format(tag)}_step{W.STEP:05d}.npz" for k, (folder, tag) in W.FILES.items()} | ({"new": a.new} if a.new else {})
    for k, f in files.items():
        if (O / f"local/gram_{k}.npz").exists():
            continue
        code, who = W.Q.code_file(f)
        if not np.array_equal(np.concatenate(who), ids) or code.shape[2] != 512 or not np.isfinite(code).all():
            W.stop(f"{k}: a code of other people, another size, or not finite")
        np.savez(O / f"local/set_{k}.npz", t1=code[0], flair=code[1])
        W.J.save(O, k, list(code), p)
    print("CODES", *files, flush=True)


def reads(a):
    """Stage 476's readings and counts of every set, as they are."""
    from joblib import Parallel, delayed

    import check476 as me

    todo = [(n, h) for n in W.names(a.o) for h in W.HOWS]
    Parallel(n_jobs=a.jobs)([delayed(me.count_one)(a.o, n) for n in W.names(a.o)] + [delayed(me.read_one)(a.o, *t) for t in todo])
    print("READS", len(todo), flush=True)


def weights_of():
    import all371 as X

    main = X.weights(X.COUNTS)
    faint = np.isin(X.NAMES, json.loads((W.HERE / "groups419.json").read_text())["groups"]["faint"])
    zero, ten = np.zeros(253), np.zeros(10)
    return {"read": np.r_[main, zero, ten], "own": np.r_[zero, main, ten], "faint": np.r_[zero, faint / faint.sum(), ten]}


def trip_one(O, name, t):
    """One network after t trips (0: as it is). Group numbers in every draw, but for `agree` (a sum a person)."""
    import bias304 as F

    path = O / f"local/trips/{name}_{t}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p = W.Q.people_of(O, "all")
    with np.load(O / "local/own.npz") as d:
        y = np.hstack([p.y, d["own"], d["size"]])
    m, w, columns = (y - y.mean(0)) / y.std(0), F.weights(int(p.held.sum()), p.seed), weights_of()
    train, new, at = np.flatnonzero(~p.held), np.flatnonzero(p.held), np.full(len(p.held), -1)
    at[new] = np.arange(len(new))
    z, out = [M.scaled(x[p.rows], train) for x in W.numbers(O, name)], {}
    steps = [M.Step(z, train, np.intersect1d(new, fit)) for fit, _ in p.folds] if t else None
    made = [s.change("trip", t) for s in steps] if t else [list(z)] * 5
    same = [s.change("trip", t / 2, shared=True) for s in steps] if t else made   # FLAIR's code in T1's numbers: half of each trip
    far, alike = np.empty((2, 2, 2, len(new))), []
    for (fit, o), c, q in zip(p.folds, made, same):
        a, b = np.intersect1d(new, fit), np.intersect1d(new, o)
        far[..., at[b]] = M.agreement(c, a, b)
        alike.append(W.P.alike(*(M.scaled(x, a)[b] for x in q)))
    out["agree"], out["number by number"] = far, np.median(np.mean(alike, 0))
    k = [np.stack([M.gram(c[v], fit) for (fit, _), c in zip(p.folds, made)]) for v in range(2)]
    for how, (x, wide) in ({"side": (k[0] + k[1], 1024)} | ({"T1": (k[0], 512), "FLAIR": (k[1], 512)} if t in ALONE else {})).items():
        r = 1 - M.reading(p, w, m, x, wide)
        out |= {f"{how}|{n}": r @ g for n, g in columns.items()}
    if t in ALONE and name in SWAPPED:
        out |= {f"swap|{n}": (1 - M.swapped(p, w, m, same, i, 1 - i)) @ columns["read"] for i, n in enumerate(("T1 to FLAIR", "FLAIR to T1"))}
    if not all(np.isfinite(x).all() for x in out.values()):
        W.stop(f"{name}, {t} trips: not finite")
    np.savez(path.with_name(f".{path.name}"), **out)
    os.replace(path.with_name(f".{path.name}"), path)
    print("TRIPS", name, t, flush=True)


def trips(a):
    from joblib import Parallel, delayed

    import score481 as me

    (a.o / "local/trips").mkdir(exist_ok=True)
    todo = [(n, t) for n in W.names(a.o) for t in (TRIPS if n != "asked" else (0,))]
    Parallel(n_jobs=a.jobs)(delayed(me.trip_one)(a.o, *q) for q in todo)
    print("TRIPS", len(todo), flush=True)


# --- the words --------------------------------------------------------------------------------------------------------


def ends(x):
    """[value, low, high] of a number worked out in every draw (the first is everybody once)."""
    return [float(x[0]), *(float(q) for q in np.percentile(x[1:], (2.5, 97.5)))]


def level(wanted, agree, read):
    """agree, read (points, draws): the reading where a path first gets to `wanted` (draws); not a number where it never does."""
    out = np.full(len(wanted), np.nan)
    for b, goal in enumerate(wanted):
        on = np.flatnonzero(agree[:, b] >= goal)
        if len(on):
            j = on[0]
            q = 1. if j == 0 else (goal - agree[j - 1, b]) / (agree[j, b] - agree[j - 1, b])
            out[b] = read[j, b] if j == 0 else (1 - q) * read[j - 1, b] + q * read[j, b]
    return out


def reads_more(d):
    return "READS MORE" if d[0] >= MORE and d[1] > 0 else "NOT MORE" if d[0] < MORE and d[2] < 2 * MORE else "CAN'T TELL"


def against(d):
    if d[0] >= MORE and d[1] > 0:
        return "BETTER"
    if d[0] < WORSE and d[2] < 0:
        return "WORSE"
    return "NO WORSE" if d[0] >= WORSE and d[1] > FAR else "CAN'T TELL"


def kept(d):
    return "KEPT" if d[1] > KEEP else "LOWER" if d[0] <= KEEP and d[2] < 0 else "CAN'T TELL"


def follows(three, agreement, reading):
    if three in ("BETTER", "NO WORSE"):
        return "BUILD IT IN" if (agreement, reading) == ("KEPT", "READS MORE") else "NOT ENOUGH BY ITSELF"
    return "KEEP THE STEP AFTER TRAINING" if three in ("WORSE", "NOT ALIGNED") else "NO CHOICE FROM ONE COPY"


def compare(new, path, i="read"):
    """Question 3: the network as it is against another one's trips at its agreement. new: {agree, read, ...}; path: the other's points."""
    a = np.stack([x["agree"] for x in path])
    r = level(new["agree"], a, np.stack([x[i] for x in path]))
    if new["agree"][0] <= a[0, 0]:
        return "NOT ALIGNED", None
    if not np.isfinite(r[0]) or np.isfinite(r).mean() < .99:
        return "OUT OF REACH", None
    d = ends(np.where(np.isfinite(r), new[i] - r, np.nanmax(new[i] - r)))   # at most 1 draw in 100 does not get there
    return against(d), d


# --- tables -----------------------------------------------------------------------------------------------------------


def load(O, name, t):
    """Everything of one network after t trips, in every draw."""
    import bias304 as F

    p = W.Q.people_of(O, "all")
    w = F.weights(int(p.held.sum()), p.seed)
    with np.load(O / f"local/trips/{name}_{t}.npz") as d:
        x = {k: d[k] for k in d.files}
    far = x.pop("agree")
    whole = [np.mean([1 - (w @ far[i, v, 0]) / (w @ far[i, v, 1]) for v in range(2)], 0) for i in range(2)]
    return {"agree": whole[0], "agree 64": whole[1], **{h: x[f"{h}|read"] for h in ("T1", "FLAIR") if f"{h}|read" in x}, "alike": float(x["number by number"]), **{n: x[f"side|{n}"] for n in PARTS}, **{k: v for k, v in x.items() if k.startswith("swap")}}


def line_of(name, x, more=""):
    f = lambda v: f"{v[0]:.3f}"
    swap = f"{x['swap|T1 to FLAIR'][0]:.3f}, {x['swap|FLAIR to T1'][0]:.3f}" if "swap|T1 to FLAIR" in x else "-"
    alone = f"{f(x['T1'])}, {f(x['FLAIR'])}" if "T1" in x else "-"
    return f"{name} | {f(x['agree'])} | {x['alike']:.2f} | {f(x['agree 64'])} | {f(x['read'])} | {alone} | {f(x['own'])} | {f(x['faint'])} | {swap}{more}"


HEAD = "network | agreement | number by number | 64 directions | reading, both | T1, FLAIR | own parts | faintest third | reader swapped T1 to FLAIR, FLAIR to T1"
g3 = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"


def gate(O, x, counts):
    """Gate 2: what was scored before comes back."""
    far = {f"{n}, as it is": max(abs(x[n, 0]["read"][0] - r), abs(x[n, 0]["agree"][0] - a)) for n, (r, a) in BEFORE.items()}
    trip = {f"{n}, {t} trips": max(abs(x[n, t]["read"][0] - r), abs(x[n, t]["agree"][0] - a)) for (n, t), (r, a) in TRIPPED.items()}
    count = {f"{n}, count": abs(counts[n] - W.SAVED[n][2]) for n in BEFORE}
    two = {f"{n}, stage 476's own reading": float(max(np.abs((1 - np.load(O / f"reads/{n}_{h}.npy")) @ weights_of()["read"] - x[n, 0]["read" if h == "side" else h]).max() for h in W.HOWS)) for n in BEFORE}
    worst = {"as they are (.002)": max(far.values()), "trips (.005)": max(trip.values()), "count (1)": max(count.values()), "both programs' readings (.002)": max(two.values())}
    if not os.environ.get("S476_TRIAL") and not (max(far.values()) <= .002 and max(trip.values()) <= .005 and max(count.values()) <= 1 and max(two.values()) <= .002):
        W.stop(f"networks scored before come out differently: {far | trip | count | two}")
    return {k: float(v) for k, v in worst.items()}


def asked(O):
    """The numbers asked for are there only if pull481.py said TRAIN."""
    return ["asked"] if (O / "local/set_asked.npz").exists() else []


def table(O, names):
    x = {(n, t): load(O, n, t) for n in names for t in (TRIPS if n != "asked" else (0,))}
    counts = {}
    for n in names:
        with np.load(O / f"local/count_{n}.npz") as d:
            counts[n] = float(d["count"][0])
    return x, counts


def at_level(x, name, wanted):
    """A network's trips at a wanted agreement: {part: draws}."""
    path = [x[name, t] for t in TRIPS]
    a = np.stack([q["agree"] for q in path])
    return {k: level(wanted, a, np.stack([q[k] for q in path])) for k in PARTS}


def over(a, b):
    """What a reads more than b, {part: [value, low, high]}; nothing if one of them does not get to the level in every draw."""
    return {k: ends(a[k] - b[k]) for k in PARTS} if all(np.isfinite(q["read"]).all() for q in (a, b)) else None


def step(a):
    """Question 1: stage 474's step on the agnostic network we have."""
    O = a.o
    names = ["old", "detail", "shared", "big", "plain", *asked(O)]
    x, counts = table(O, names)
    worst, goal = gate(O, x, counts), x["plain", 0]["agree"]
    old, ld = at_level(x, "old", goal), at_level(x, "detail", goal)
    d1, d2 = over(old, x["plain", 0]), over(old, ld)
    words = {"1a": reads_more(d1["read"]) if d1 else "OUT OF REACH", "1b": against(d2["read"]) if d2 else "OUT OF REACH"}
    lines = [f"1a. The agnostic network after the step, at the usual network's agreement ({goal[0]:.3f}), against the usual network: {words['1a']}", f"1b. against LD with the same step: {words['1b']}", "", HEAD]
    lines += [line_of(WORDS[n] + ("" if n == "asked" else ", as it is"), x[n, 0], f" | count {counts[n]:.1f}") for n in names]
    lines += ["", "after the step"] + [line_of(f"{WORDS[n]}, {t} trips", x[n, t]) for n in ("old", "detail", "plain") for t in TRIPS[1:]]
    said = lambda d: "; ".join(f"{k} {g3(d[k])}" for k in PARTS) if d else "a network does not get there in every draw"
    lines += ["", f"at the usual network's agreement: agnostic reads {old['read'][0]:.3f}, own {old['own'][0]:.3f}, faintest {old['faint'][0]:.3f}; LD {ld['read'][0]:.3f}, {ld['own'][0]:.3f}, {ld['faint'][0]:.3f}; usual {x['plain', 0]['read'][0]:.3f}, {x['plain', 0]['own'][0]:.3f}, {x['plain', 0]['faint'][0]:.3f}",
              f"agnostic minus usual: {said(d1)}", f"agnostic minus LD: {said(d2)}", "", "gate 2, largest distances: " + json.dumps(worst)]
    W.write(O, "step", lines, {"words": words, "1a": d1, "1b": d2, "gate 2": worst, "level": float(goal[0]), "at the level": {n: {k: float(v[0]) for k, v in q.items()} if np.isfinite(q["read"]).all() else None for n, q in (("old", old), ("detail", ld))}, "values": values(x), "count": counts})
    print("STEP DONE", flush=True)


def values(x):
    return {f"{n}|{t}": {k: float(np.ravel(v)[0]) for k, v in q.items()} for (n, t), q in x.items()}


def net(a):
    """Questions 2 and 3: the new network."""
    O = a.o
    names = ["new", "old", "detail", "shared", "big", "plain", *asked(O)]
    x, counts = table(O, names)
    worst, told = gate(O, x, counts), W.scanner_of(O)
    new, path = x["new", 0], [x["old", t] for t in TRIPS]
    d2 = {"agree": ends(new["agree"] - x["plain", 0]["agree"]), **{k: ends(new[k] - x["plain", 0][k]) for k in PARTS}}
    three, d3 = compare(new, path)
    rest = {k: compare(new, path, k)[1] for k in PARTS[1:]}
    words = {"2a": kept(d2["agree"]), "2b": reads_more(d2["read"]), "3": three}
    words["what follows"] = follows(three, words["2a"], words["2b"])
    lines = [words["what follows"], f"3. built in against the step after training, at the same agreement ({new['agree'][0]:.3f}): {three}" + (f", {g3(d3)}" if d3 else ""),
             f"2a. agreement against the usual network's: {words['2a']}, {g3(d2['agree'])}", f"2b. reading against the usual network's: {words['2b']}, {g3(d2['read'])}", "", HEAD]
    pro = lambda n: "" if told is None or n not in told["t1_protocol"]["sets"] else f" | protocol told, T1 {told['t1_protocol']['sets'][n]['T1']:.2f}, FLAIR {told['flair_protocol']['sets'][n]['FLAIR']:.2f}"
    lines += [line_of(WORDS[n] + ("" if n == "asked" else ", as it is"), x[n, 0], f" | count {counts[n]:.1f}{pro(n)}") for n in names]
    lines += ["", "after the step"] + [line_of(f"{WORDS[n]}, {t} trips", x[n, t]) for n in ("new", "old", "detail", "plain") for t in TRIPS[1:]]
    if d3:
        there = at_level(x, "old", new["agree"])
        lines += ["", f"at the new network's agreement the old one reads {there['read'][0]:.3f}, own {there['own'][0]:.3f}, faintest {there['faint'][0]:.3f}", "built in minus afterwards: " + "; ".join(f"{k} {g3(v)}" for k, v in {"read": d3, **rest}.items() if v)]
    goal, more = x["plain", 0]["agree"], {}
    for n in ("detail", "old"):   # described: both after the step, at the usual network's agreement
        d = over(at_level(x, "new", goal), at_level(x, n, goal))
        if d:
            more[n] = d
            lines.append(f"at the usual network's agreement, both after as much of the step as they need, new minus {WORDS[n]}: " + "; ".join(f"{k} {g3(v)}" for k, v in more[n].items()))
    lines += ["", "against the usual network: " + "; ".join(f"{k} {g3(v)}" for k, v in d2.items()), "gate 2, largest distances: " + json.dumps(worst)]
    W.write(O, "net", lines, {"words": words, "2": d2, "3": {"read": d3, **rest}, "at the usual agreement": more, "gate 2": worst, "values": values(x), "count": counts, "protocol": told})
    print("NET DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("codes", "reads", "trips", "protocol", "step", "net"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--new", type=Path)
    q.add_argument("--jobs", type=int, default=16)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    W.K.free()
    import score481

    {"codes": score481.codes, "reads": score481.reads, "trips": score481.trips, "protocol": W.protocol, "step": score481.step, "net": score481.net}[a.what](a)
