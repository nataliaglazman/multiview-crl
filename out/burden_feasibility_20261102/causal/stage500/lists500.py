"""Stage 500 (RULES.md), no training: what would a network know if it were asked for patterns that the T1-FLAIR pairs choose region by region? Processor only; files with one row a person stay in O on the cluster.
  python lists500.py numbers | choose | lists | pieces | count | protocol | answer  O --adni A --maps maps330.npz [--work FOLDER] [--jobs J]"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import check476 as W
import layers409 as L
import pairs476 as P
import pull481 as U
import score481 as S
import score492 as J

SPLITS, VIEWS, MAPS, NUMBERS, MOST = ("train", "val", "test"), ("t1", "flair"), {"GEO16": 16, "GEO64": 64}, 13, int(os.environ.get("S500_MOST", 512))   # S500_MOST: the trial on made-up people only, who are fewer than 512
WIDE = 512   # the reader treats every list as so many numbers a scan type
WORDS = {"E": "present task, whole brain at once", "R": "region by region, 16 regions", "ER": "present task + 16 regions", "EE": "present task + the same from other filters", "R64": "region by region, 64 regions", "ER64": "present task + 64 regions"}
PAIRS = {"1": ("ER", "E"), "2": ("ER", "EE"), "3": ("R", "E"), "other filters against E": ("EE", "E"), "64 regions, with E": ("ER64", "E"), "64 regions, alone": ("R64", "E")}
MORE, SOME, OTHER = .015, .005, J.OTHER
TODO = [(n, t) for t in S.TRIPS[::-1] for n in WORDS]


# --- the present task's raw numbers, and the region of each -----------------------------------------------------------


def present(A, v, whole=False):
    """Stage 481's formula for one scan type; whole: with the matrix that makes its 292 numbers."""
    with np.load(A / "stage481/asked_B.npz") as d:
        return P.Random({k[:-2]: d[k] for k in d.files if k.endswith(f"_{v}") and (whole or not k.startswith("matrix"))} | ({} if whole else {"matrix": np.zeros((1, 1), np.float32)}))


def some(A, v, rows):
    """A few people's raw numbers (rows: places in train, val, test one after the other), at the present task's spread and cut."""
    import torch

    torch.set_num_threads(1)
    bank = [np.load(A / f"bank_n4_96/{s}_{VIEWS[v]}.npy", mmap_mode="r") for s in SPLITS]
    first, net, out = np.cumsum([0, *map(len, bank)]), present(A, v), []
    with torch.no_grad():
        for r in rows:
            s = int(np.searchsorted(first, r, side="right") - 1)
            x = net.numbers(torch.from_numpy(np.asarray(bank[s][r - first[s]], np.float32))[None, None])
            out.append(((x - net.average) / net.spread).clamp(-P.CUT, P.CUT).numpy()[0])
    return np.stack(out)


def where(net, geo):
    """The region of every place, and how many places lay outside all regions (they go to the nearest one)."""
    from scipy.ndimage import distance_transform_edt

    if geo.shape != net.shape:
        W.stop(f"regions of {geo.shape} for scans of {net.shape}")
    pick = lambda x: x[net.box][::2, ::2, ::2].ravel()[net.keep.numpy()]
    near = distance_transform_edt(geo < 0, return_distances=False, return_indices=True)
    return pick(geo[tuple(near)]), int((pick(geo) < 0).sum())


def numbers(a):
    from joblib import Parallel, delayed

    O, A = a.o, a.adni
    _, ids, others = W.start(O, A)
    if not np.array_equal(np.concatenate([np.load(A / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS]), ids):
        W.stop("the scans are of other people")
    note, was = {"people": {"training": W.N, "neither trained nor scored": len(others), "all": len(ids)}}, U.unturned(W.numbers(A / "stage481", "asked"))
    a.work.mkdir(parents=True, exist_ok=True)
    maps = np.load(a.maps)
    for v, view in enumerate(VIEWS):
        rows, x = np.array_split(np.arange(len(ids)), max(1, len(ids) // 8)), None
        for r, y in zip(rows, Parallel(n_jobs=a.jobs, return_as="generator")(delayed(some)(A, v, r) for r in rows)):
            x = np.lib.format.open_memmap(a.work / f"x_{view}.npy", "w+", np.float32, (len(ids), y.shape[1])) if x is None else x
            x[r] = y
        net, few = present(A, v, True), np.linspace(0, W.N - 1, 20).astype(int)
        again = (np.asarray(x[few], np.float64) - net.middle.numpy()) @ net.matrix.numpy().astype(np.float64)
        r = min(float(np.corrcoef(p, q)[0, 1]) for p, q in zip(again.T, was[v][few].T))
        if not r >= .999 or not np.isfinite(x).all() or x.shape[1] != NUMBERS * int(net.keep.sum()):
            W.stop(f"gate 1: the raw numbers of {view} are not the present task's: r {r:.4f}")
        at = {m: where(net, maps[m]) for m in MAPS}
        if any(len(np.unique(g)) != MAPS[m] for m, (g, _) in at.items()):
            W.stop("a region without a place")
        np.savez(a.work / f"at_{view}.npz", **{m: g for m, (g, _) in at.items()})
        note[view] = {"lowest r with stage 481's numbers": r, "places": int(net.keep.sum()), "outside all regions": {m: out for m, (_, out) in at.items()}, "places of the smallest and largest region": {m: [int(f(np.bincount(g))) for f in (np.min, np.max)] for m, (g, _) in at.items()}}
    (O / "made_numbers.json").write_text(json.dumps(note, indent=1))
    print("NUMBERS, gate 1 holds:", {v: round(note[v]["lowest r with stage 481's numbers"], 5) for v in VIEWS}, flush=True)


# --- the pairs choose inside a region ----------------------------------------------------------------------------------


def region(O, work, name, g):
    """One region's shared patterns, each as loud as its two scans agree in people left out. For the 16 regions also what mixed-up pairs share."""
    path = O / f"local/regions/{name}_{g}.npz"
    if path.exists():
        return
    both, n = [], W.N
    for view in VIEWS:
        with np.load(work / f"at_{view}.npz") as d:
            on = np.flatnonzero(d[name] == g)
            places = len(d[name])
        x = np.load(work / f"x_{view}.npy", mmap_mode="r")
        both.append(P.places(np.asarray(x[:, (np.arange(NUMBERS)[:, None] * places + on).ravel()]), n))
    got = P.choose(both, n)
    told, _ = P.ask(both, n, got)
    s, more = got["strength"][: told[0].shape[1]], {}
    told = [x * np.sqrt((s**2).mean()) for x in told]
    if max(float(np.abs(x[:n].std(0) - s).max()) for x in told) > 1e-6 or not all(np.isfinite(x).all() for x in told):
        W.stop(f"{name} {g}: a number is not as loud as its two scans agree")
    if name == "GEO16":
        z = both[1]["z"].copy()
        z[:n] = z[:n][np.random.default_rng([500, g]).permutation(n)]
        more = {"mixed": max(P.choose([both[0], {**both[1], "z": z}], n)["count"])}
    np.savez(path.with_name(f".{path.name}"), t1=told[0], flair=told[1], s=s, shared=max(got["count"]), held=got["alpha"], edge=got["edge"], **more)
    os.replace(path.with_name(f".{path.name}"), path)
    print("REGION", name, g, flush=True)


def choose(a):
    from joblib import Parallel, delayed

    import lists500 as me

    (a.o / "local/regions").mkdir(exist_ok=True)
    todo = [(m, g) for m, k in MAPS.items() for g in range(k)]
    Parallel(n_jobs=a.jobs, batch_size=1)(delayed(me.region)(a.o, a.work, *q) for q in todo)
    print("CHOSEN", len(todo), flush=True)


# --- the lists ---------------------------------------------------------------------------------------------------------


def one_list(regions):
    """All regions' numbers side by side, the ones that agree best first; mean square of the loudness 1. regions: [(T1's, FLAIR's, loudness)]."""
    s = np.concatenate([r[2] for r in regions])
    order, size = np.argsort(-s, kind="stable"), np.sqrt((s**2).mean())
    return [np.hstack([r[v] for r in regions])[:, order] / size for v in range(2)], s[order] / size


def loudest(both, n, most=MOST):
    """At most `most` numbers: the loudest mixtures over both scan types' training people, the same mixtures for both, each with its largest weight positive. Also the share of the loudness that they keep."""
    if both[0].shape[1] <= most:
        return both, 1.0
    y = np.vstack([x[:n] - x[:n].mean(0) for x in both])
    wide = y.shape[1] > len(y)
    e, u = np.linalg.eigh(y @ y.T if wide else y.T @ y)
    k = min(most, int((e > 1e-10 * e[-1]).sum()))   # directions in which the training people differ at all
    e, u = e[::-1], u[:, ::-1][:, :k]
    if wide:
        u = y.T @ u / np.sqrt(e[:k])
    u = u * np.sign(u[np.abs(u).argmax(0), np.arange(k)])
    return [x @ u for x in both], float(e[:k].sum() / e.sum())


def turned_down(both, n, others, wanted, most=MOST):
    """Stage 481's rule: weakly shared numbers turned down by the smallest step at which the list, as a network would be asked for it, agrees as well as wanted in people neither trained on nor scored."""
    s, _ = U.strengths(both, n)
    rows = {}
    for t in U.GRID:
        if t <= 0:
            continue
        now, share = loudest(U.at(both, s, t), n, most)
        rows[str(float(t))] = float(U.agree(L.turned(now), others)[0])
        if rows[str(float(t))] >= wanted:
            return now, {"t": float(t), "agreement at each t": rows, "numbers before mixing": len(U.factors(s, t)), "numbers": now[0].shape[1], "loudness kept": share}
    W.stop(f"the list does not agree as well as wanted at any t: {rows}")


def join(one, two, n):
    """Two lists side by side at equal total loudness, then the loudest mixtures."""
    out = [[(x - x[:n].mean(0)) / np.sqrt(x[:n].var(0).sum()) for x in both] for both in (one, two)]
    return loudest([np.hstack(q) for q in zip(*out)], n)


def lists(a):
    O, A, n = a.o, a.adni, W.N
    p, ids, others = W.start(O, A)
    wanted = float(os.environ.get("S481_WANTED", json.loads((A / "stage481/pull.json").read_text())["usual"][0]))
    now, note = {"E": U.unturned(W.numbers(A / "stage481", "asked"))}, {"wanted": wanted}
    again, how = turned_down(U.unturned(W.numbers(A / "stage476", "F")), n, others, wanted, WIDE)
    if again[0].shape != now["E"][0].shape or max(float(np.abs(x - y).max()) for x, y in zip(again, now["E"])) > 1e-6:
        W.stop(f"the rule does not give the present task again: {how}")
    second, note["the same from other filters"] = turned_down(U.unturned(W.numbers(A / "stage476", "F2")), n, others, wanted, WIDE)
    for m, k in MAPS.items():
        got = [dict(np.load(O / f"local/regions/{m}_{g}.npz")) for g in range(k)]
        if m == "GEO16":
            mixed = [float(d["mixed"] / d["shared"]) for d in got]
            if not max(mixed) < .10:
                W.stop(f"gate 4: mixed-up pairs share {max(mixed):.3f} of what the true ones do")
            note["mixed-up pairs, largest share of the true"] = max(mixed)
        name = "R" if m == "GEO16" else "R64"
        both, s = one_list([(d["t1"], d["flair"], d["s"]) for d in got])
        now[name], how = turned_down(both, n, others, wanted)
        note[name] = how | {"shared in people left out, each region": [float(d["shared"]) for d in got], "numbers of each region": [len(d["s"]) for d in got], "penalty at an end": sum(str(d["edge"]) != "" for d in got)}
        now[f"E{name}"], share = join(now["E"], now[name], n)
        note[f"E{name}"] = {"numbers": now[f"E{name}"][0].shape[1], "loudness kept": share}
    now["EE"], share = join(now["E"], second, n)
    note["EE"] = {"numbers": now["EE"][0].shape[1], "loudness kept": share}
    for name in WORDS:
        x = L.turned([np.asarray(y, np.float64) for y in now[name]])
        loud = [y[:n].var(0).sum() for y in x]
        if x[0].shape[1] > MOST or not all(np.isfinite(y).all() for y in x) or abs(loud[0] / loud[1] - 1) > .05:
            W.stop(f"{name}: too many numbers, not finite, or T1 and FLAIR not equally loud ({loud})")
        np.savez(O / f"local/set_{name}.npz", t1=x[0], flair=x[1])
        note.setdefault(name, {})["agreement in the people neither trained on nor scored"] = U.agree(x, others).tolist()
    np.savez(O / "local/other_filters.npz", t1=second[0], flair=second[1])
    (O / "local/trips").mkdir(exist_ok=True)
    (O / "made_lists.json").write_text(json.dumps(note, indent=1))
    print("LISTS", {k: (v.get("t"), v.get("numbers")) for k, v in note.items() if isinstance(v, dict)}, flush=True)


# --- scoring ------------------------------------------------------------------------------------------------------------


def piece(O, name, t):
    """One list after t trips: stage 492's piece, with 512 as the number of columns for every list (stage 481 scored the present task so). `agree` holds a sum a person and stays on the cluster."""
    import bias304 as F

    M, path = J.M, O / f"local/trips/{name}_{t}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p = W.Q.people_of(O, "all")
    with np.load(O / "local/own.npz") as d:
        y = np.hstack([p.y, d["own"], d["size"]])
    m, w, cols = (y - y.mean(0)) / y.std(0), F.weights(int(p.held.sum()), p.seed), J.columns()
    train, new, at = np.flatnonzero(~p.held), np.flatnonzero(p.held), np.full(len(p.held), -1)
    at[new] = np.arange(len(new))
    z = [M.scaled(x[p.rows], train) for x in W.numbers(O, name)]
    made, far, out = [M.Step(z, train, np.intersect1d(new, fit)).change("trip", t) for fit, _ in p.folds] if t else [z] * 5, np.empty((2, 2, 2, len(new))), {}
    for (fit, o), c in zip(p.folds, made):
        b = np.intersect1d(new, o)
        far[..., at[b]] = M.agreement(c, np.intersect1d(new, fit), b)
    k = [np.stack([M.gram(c[v], fit) for (fit, _), c in zip(p.folds, made)]) for v in range(2)]
    for how, (x, wide) in ({"side": (k[0] + k[1], 2 * WIDE)} | ({} if t else {"T1": (k[0], WIDE), "FLAIR": (k[1], WIDE)})).items():
        r = 1 - M.reading(p, w, m, x, wide)
        out |= {f"{how}|{q}": r @ g for q, g in cols.items()}
    cross = J.swapped(p, w, m, made, WIDE)
    out |= {f"swap|{q}": (cross[0] + cross[1]) @ g / 2 for q, g in cols.items()}
    out["agree"] = far
    if not all(np.isfinite(x).all() for x in out.values()):
        W.stop(f"{name}, {t} trips: not finite")
    np.savez(path.with_name(f".{path.name}"), **out)
    os.replace(path.with_name(f".{path.name}"), path)
    print("PIECE", name, t, flush=True)


def one(O, what, name, t):
    W.count_one(O, name) if what == "count" else piece(O, name, t)


def spread(a, what, todo):
    from joblib import Parallel, delayed

    import lists500 as me

    Parallel(n_jobs=a.jobs, batch_size=1)(delayed(me.one)(a.o, what, *q) for q in todo)
    print(what.upper(), len(todo), flush=True)


# --- the words ----------------------------------------------------------------------------------------------------------


def first_half(d):
    if d is None:
        return "CAN'T TELL"
    return "MORE" if d[0] >= MORE and d[1] > 0 else "NOT MORE" if d[0] < MORE and d[2] < 2 * MORE else "CAN'T TELL"


def second_half(d):
    if d is None:
        return "CAN'T TELL"
    return "SEEN" if d[0] >= MORE / 2 and d[1] > 0 else "NOT SEEN" if d[0] < MORE / 2 and d[2] < MORE else "CAN'T TELL"


def regions(d):
    return "THE REGIONS" if d is not None and d[0] >= SOME and d[1] > 0 else "NOT SHOWN"


def follows(one, seen, two):
    if one == "NOT MORE":
        return "TOO LITTLE"
    if (one, seen) == ("MORE", "SEEN"):
        return "WORTH ONE TRAINING" if two == "THE REGIONS" else "MORE FILTERS, NOT REGIONS"
    return "CAN'T TELL"


def answer(a):
    O, A = a.o, a.adni
    x = {n: [J.load(O, n, t) for t in S.TRIPS] for n in WORDS}
    before, far = json.loads((A / "stage481/net.json").read_text())["values"]["asked|0"], {}
    far["E as before (.002)"] = max(abs(float(x["E"][0][k][0]) - before[k]) for k in ("agree", "read"))
    if not far["E as before (.002)"] <= .002:
        W.stop(f"gate 2: the present task scores differently: {far}")
    keys = ("read", OTHER, "own", "faint")
    level = {q: {k: None if (d := J.level(x[i], x[j], k)) is None else S.ends(d) for k in keys} for q, (i, j) in PAIRS.items()}
    asis = {q: {k: S.ends(x[i][0][k] - x[j][0][k]) for k in ("agree", *keys)} for q, (i, j) in PAIRS.items()}
    nets = {}
    for name in ("NN42", "NP42"):   # stage 492's joins of trained networks, on the same people: described
        if (A / f"stage492/local/trips/{name}_4.npz").exists():
            nets[name] = [J.load(A / "stage492", name, t) for t in S.TRIPS]
    beside = {n: {k: None if (d := J.level(z, x["ER"], k)) is None else S.ends(d) for k in ("read", OTHER)} for n, z in nets.items()}
    words = {"1 (i)": first_half(level["1"]["read"]), "1 (ii)": second_half(level["1"][OTHER]), "2": regions(level["2"]["read"]), "3 (i)": first_half(level["3"]["read"]), "3 (ii)": second_half(level["3"][OTHER])}
    words["what follows"] = follows(words["1 (i)"], words["1 (ii)"], words["2"])
    made, told, counts = json.loads((O / "made_lists.json").read_text()), W.scanner_of(O), {}
    for n in WORDS:
        with np.load(O / f"local/count_{n}.npz") as d:
            counts[n] = float(d["count"][0])
    g = lambda v: "out of reach" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    lines = [words["what follows"], f"1. present task + regions against the present task, same agreement: {words['1 (i)']}, {g(level['1']['read'])}; the other scan type's reader: {words['1 (ii)']}, {g(level['1'][OTHER])}",
             f"2. the same against present task + other filters: {words['2']}, {g(level['2']['read'])}; the other scan type's reader {g(level['2'][OTHER])}",
             f"3. regions alone against the present task: {words['3 (i)']}, {g(level['3']['read'])}; the other scan type's reader: {words['3 (ii)']}, {g(level['3'][OTHER])}", "",
             "list | numbers | loudness kept | agreement | 64 directions | reading, both; T1; FLAIR | the other scan type's reader | own parts | faintest third | count of what is shared | protocol told from T1, FLAIR"]
    for n, name in WORDS.items():
        v, s = lambda k, q=x[n][0]: float(np.ravel(q[k])[0]), [told[f"{h.lower()}_protocol"]["sets"].get(n, {}).get(h, np.nan) if told else np.nan for h in ("T1", "FLAIR")]
        with np.load(O / f"local/set_{n}.npz") as d:
            size = d["t1"].shape[1]
        lines.append(f"{name} | {size} | {made[n].get('loudness kept', 1):.3f} | {v('agree'):.3f} | {v('agree 64'):.3f} | {v('read'):.3f}; {v('T1|read'):.3f}; {v('FLAIR|read'):.3f} | {v(OTHER):.3f} | {v('own'):.3f} | {v('faint'):.3f} | {counts[n]:.1f} | {s[0]:.2f}, {s[1]:.2f}")
    lines += ["", "at the same agreement (reading; the other scan type's reader; own parts; faintest third)"] + [f"{WORDS[i]} minus {WORDS[j]}: " + "; ".join(g(level[q][k]) for k in keys) for q, (i, j) in PAIRS.items()]
    lines += ["", "as they are (agreement; reading; the other scan type's reader)"] + [f"{WORDS[i]} minus {WORDS[j]}: " + "; ".join(g(asis[q][k]) for k in ("agree", "read", OTHER)) for q, (i, j) in PAIRS.items()]
    lines += ["", "trained networks joined (stage 492, seed 42) minus present task + regions, at the same agreement (reading; the other scan type's reader)"] + [f"{n}: " + "; ".join(g(v) for v in d.values()) for n, d in beside.items()]
    share = made["R"]["shared in people left out, each region"]
    lines += ["", f"shared in people left out, 16 regions: {min(share):.1f} to {max(share):.1f} each, {sum(share):.0f} in all; numbers a region {min(made['R']['numbers of each region'])} to {max(made['R']['numbers of each region'])}; turned down t {made['R']['t']}, 64 regions {made['R64']['t']}",
              f"mixed-up pairs share at most {made['mixed-up pairs, largest share of the true']:.3f} of that", "gates: " + json.dumps(far)]
    W.write(O, "answer", lines, {"words": words, "at the same agreement": level, "as they are": asis, "trained networks": beside, "values": {f"{n}|{t}": {k: float(np.ravel(v)[0]) for k, v in q.items()} for n, z in x.items() for t, q in zip(S.TRIPS, z)}, "count": counts, "protocol": told, "gates": far, "made": made})
    print("ANSWER DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("numbers", "choose", "lists", "pieces", "count", "protocol", "answer"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--maps", type=Path)
    q.add_argument("--work", type=Path, default=Path("/dev/shm/stage500"))
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    W.K.free()
    todo = {"pieces": TODO, "count": [(n, 0) for n in WORDS]}
    {"numbers": numbers, "choose": choose, "lists": lists, "protocol": W.protocol, "answer": answer}[a.what](a) if a.what not in todo else spread(a, a.what, todo[a.what])
