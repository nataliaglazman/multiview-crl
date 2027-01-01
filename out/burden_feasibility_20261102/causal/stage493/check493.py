"""Stage 493, part 1 (RULES.md), no training: would a network of 1 mm scans be asked for more than the one of 2 mm scans? Processor only; files with one row a person stay in O on the cluster.
  python check493.py make O --adni A [--jobs J]                   four sets of numbers from the 1 mm scans (pairs493.SETS), as loud as the pairs agree, turned down by stage 481's rule; asked_D.npz for the card
  python check493.py trips | count | protocol O --adni A [--jobs J]
  python check493.py answer O --adni A"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import check476 as W
import layers409 as L
import pairs476 as P
import pairs493 as T
import pull481 as U
import score481 as S

SPLITS, VIEWS = ("train", "val", "test"), ("t1", "flair")
WORDS = {"A": "as at 2 mm", "B": "finest filters added", "C": "averaged over half the distance, added", "D": "both added", "E": "asked for at 2 mm (stage 481)", "plain1": "usual contrastive, 1 mm", "plain": "usual contrastive, 2 mm", "said": "new network's answers, 2 mm"}
USUAL1 = "stage276/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s42_step20k.npz"
PATHS = ("A", "B", "C", "D", "E")
MORE, ADDS = .015, .005


# --- the numbers ------------------------------------------------------------------------------------------------------


def some(A, v, parts, rows):
    """The raw numbers of a few people (rows: places in train, val, test one after the other)."""
    import torch

    torch.set_num_threads(1)
    bank = [np.load(A / f"bank_n4_192/{s}_{VIEWS[v]}.npy", mmap_mode="r") for s in SPLITS]
    first = np.cumsum([0, *map(len, bank)])
    with np.load(A / "stage481/asked_B.npz") as d:
        old = {k: d[k] for k in (f"shape_{v}", f"brain_{v}", f"filters_{v}")}
    net, out = T.Finer(T.bare(old, v, bank[0].shape[1], parts)), []
    with torch.no_grad():
        for r in rows:
            s = int(np.searchsorted(first, r, side="right") - 1)
            out.append(net.numbers(torch.from_numpy(np.asarray(bank[s][r - first[s]], np.float32))[None, None]).numpy()[0])
    return np.stack(out)


def scaled(x, n, places):
    """Stage 476's: every number at equal spread over the training people and cut, map by map; in place. Returns the averages and spreads."""
    mean, sd = np.empty(x.shape[1]), np.empty(x.shape[1])
    for i in range(0, x.shape[1], places):
        m = slice(i, i + places)
        mean[m], s = x[:n, m].mean(0, dtype=np.float64), x[:n, m].std(0, dtype=np.float64)
        sd[m] = np.maximum(s, np.percentile(s, W.K.LOW))
        x[:, m] = np.clip((x[:, m] - mean[m]) / sd[m], -W.K.CUT, W.K.CUT)
    return mean, sd


def products(x, n):
    """pairs476.places, first half: products with the training people, which add up over parts."""
    middle, g = x[:n].mean(0, dtype=np.float64), np.zeros((len(x), n))
    for i in range(0, x.shape[1], 32768):
        y = x[:, i:i + 32768] - middle[i:i + 32768]
        g += y @ y[:n].T
    return middle, g


def places(g, middle, n):
    """pairs476.places, second half."""
    lam, u = np.linalg.eigh(g[:n])
    on = lam > 1e-9 * lam[-1]
    lam, u = lam[on][::-1], u[:, on][:, ::-1]
    return dict(z=g @ (u / np.sqrt(lam)), size=lam / n, turn=u / np.sqrt(lam), middle=middle)


def one_set(name, both, others, wanted):
    """The pairs choose; loud as they agree; turned down until the numbers agree as well as wanted (stage 481)."""
    n = W.N
    got = P.choose(both, n)
    told, turn = P.ask(both, n, got)
    s, gate = U.strengths(told, n)
    t, rows = U.choose(told, s, others, wanted)
    return dict(name=name, held=got["alpha"], edge=got["edge"], shared=max(got["count"]), asked=told[0].shape[1], t=t, rows={str(q): v.tolist() for q, v in rows.items()}, gate=gate, told=told, turn=turn, s=s)


def make(a):
    from joblib import Parallel, delayed

    O, A = a.o, a.adni
    for folder in ("local", "reads", "bias", "logs"):
        (O / folder).mkdir(parents=True, exist_ok=True)
    p, ids, others = W.start(O, A)
    n, parts = W.N, T.SETS["D"]
    if not np.array_equal(np.concatenate([np.load(A / f"bank_n4_192/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS]), ids):
        W.stop("the 1 mm scans are of other people")
    with np.load(A / "stage481/asked_B.npz") as d:
        old = {k: d[k] for k in d.files if k.split("_")[0] in ("shape", "brain", "filters", "ids")}
    if str(old["ids"]) != hashlib.sha256("\n".join(ids[:n]).encode()).hexdigest():
        W.stop("stage 481's numbers are of other people")
    wanted = float(os.environ.get("S481_WANTED", json.loads((A / "stage481/pull.json").read_text())["usual"][0]))
    note, xs, learned, inner = {"wanted": wanted, "people": {"training": n, "scored": int(p.held.sum()), "neither": len(others)}}, [], [], []
    for v in range(2):
        rows = np.array_split(np.arange(len(ids)), max(1, len(ids) // 8))
        x = None
        for r, y in zip(rows, Parallel(n_jobs=a.jobs, return_as="generator")(delayed(some)(A, v, parts, r) for r in rows)):
            x = np.empty((len(ids), y.shape[1]), np.float32) if x is None else x
            x[r] = y
        if not np.isfinite(x).all():
            W.stop("a number is not finite")
        k = x.shape[1] // sum(T.PARTS.values())
        learned.append(scaled(x, n, k))
        at, first = {}, 0
        for q in parts:
            at[q] = slice(first, first + k * T.PARTS[q])
            first = at[q].stop
        inner.append({q: products(x[:, at[q]], n) for q in parts})
        xs.append((x, at))
        note[f"places, {VIEWS[v]}"] = k
        L.say(VIEWS[v], "numbers done", x.shape)
    both = {name: [places(sum(g[q][1] for q in want), np.concatenate([g[q][0] for q in want]), n) for g in inner] for name, want in T.SETS.items()}
    made = Parallel(n_jobs=min(4, a.jobs))(delayed(one_set)(name, b, others, wanted) for name, b in both.items())
    for m in made:
        name, now = m["name"], U.at(m["told"], m["s"], m["t"] or 4.0)
        note[name] = {k: m[k] for k in ("held", "edge", "shared", "asked", "t", "rows", "gate")} | {"kept": now[0].shape[1]}
        if m["edge"] == "high":
            W.stop(f"{name}: the penalty is at its upper end")
        W.keep(O, name, now, p)
        L.say(name, f"shared in people left out {m['shared']:.1f}, t {m['t']}, {now[0].shape[1]} numbers")
        if name == "D":
            f, fixed = U.factors(m["s"], m["t"] or 4.0), {}
            for v, ((x, at), b, w) in enumerate(zip(xs, both["D"], m["turn"])):
                fixed |= {f"{k}_{v}": y for k, y in {**T.bare(old, v, 2 * int(old[f"shape_{v}"][0]), parts), "average": learned[v][0].astype(np.float32), "spread": learned[v][1].astype(np.float32),
                                                     "middle": b["middle"].astype(np.float32), "matrix": P.matrix(x, n, b, w[:, :len(f)] * f)}.items()}
            np.savez(O / ".asked_D.npz", ids=str(old["ids"]), **fixed)
            os.replace(O / ".asked_D.npz", O / "asked_D.npz")
            card(O, A, now, note)
    with np.load(A / "stage481/local/set_asked.npz") as d:
        np.savez(O / "local/set_E.npz", t1=d["t1"], flair=d["flair"])
    code, who = W.Q.code_file(A / USUAL1)
    if not np.array_equal(np.concatenate(who), ids):
        W.stop("the usual 1 mm network's codes are of other people")
    np.savez(O / "local/set_plain1.npz", t1=code[0], flair=code[1])
    note["usual 1 mm network on the people who are neither"] = U.agree([c.astype(np.float64) for c in code], others).tolist()
    (O / "made.json").write_text(json.dumps(note, indent=1))
    print("MADE", " ".join(f"{m['name']}: {m['shared']:.1f}" for m in made), flush=True)


def card(O, A, now, note):
    """The version that a training would use gives the same numbers, from the scans themselves."""
    import torch

    torch.set_num_threads(4)
    few = np.linspace(0, W.N - 1, 12).astype(int)
    for v, net in enumerate(T.load(O / "asked_D.npz")[0]):
        x = np.asarray(np.load(A / f"bank_n4_192/train_{VIEWS[v]}.npy", mmap_mode="r")[few], np.float32)
        mine, want = net(torch.from_numpy(x)[:, None], 2).numpy(), now[v][few]
        r = min(float(np.corrcoef(c, d)[0, 1]) for c, d in zip(mine.T, want.T))
        note[f"the version for the card, {VIEWS[v]}"] = {"lowest r": r, "largest gap": float(np.abs(mine - want).max())}
        if not r >= .99:
            W.stop(f"the version for the card gives other numbers: r {r:.3f}")


# --- scoring ----------------------------------------------------------------------------------------------------------


TODO = [(n, t) for t in S.TRIPS[::-1] for n in PATHS] + [("plain1", 0)]


def one(O, what, name, t):
    W.count_one(O, name) if what == "count" else S.trip_one(O, name, t)


def spread(a, what, todo):
    from joblib import Parallel, delayed

    import check493 as me

    (a.o / "local/trips").mkdir(exist_ok=True)
    Parallel(n_jobs=a.jobs)(delayed(me.one)(a.o, what, *q) for q in todo)
    print(what.upper(), len(todo), flush=True)


def beside(x, y, k="read"):
    """x minus y in every draw, the one that agrees less taken along stage 474's step to the other's agreement. x, y: a set's points of the step, the first as it is. None if it does not get there."""
    goal = np.maximum(x[0]["agree"], y[0]["agree"])
    r = [S.level(goal, np.stack([q["agree"] for q in z]), np.stack([q[k] for q in z])) for z in (x, y)]
    d = r[0] - r[1]
    if not np.isfinite(d[0]) or np.isfinite(d).mean() < .99:
        return None
    return S.ends(d[np.isfinite(d)])


def more(d):
    if d is None:
        return "CAN'T TELL"
    return "MORE" if d[0] >= MORE and d[1] > 0 else "NOT MORE" if d[0] < MORE and d[2] < 2 * MORE else "CAN'T TELL"


def adds(d):
    return "ADDS" if d is not None and d[0] >= ADDS and d[1] > 0 else "NOT SHOWN"


def follows(one, two):
    if one == "MORE":
        return "TRAIN ONE COPY AT 1 MM" if two == "ADDS" else "THE FINER TASK NEEDS NO 1 MM SCANS"
    return "A 1 MM COPY WOULD KNOW NO MORE" if one == "NOT MORE" else "CAN'T TELL"


def answer(a):
    O, A = a.o, a.adni
    made = json.loads((O / "made.json").read_text())
    x = {n: [S.load(O, n, t) for t in S.TRIPS] for n in PATHS} | {"plain1": [S.load(O, "plain1", 0)], "plain": [S.load(A / "stage481", "plain", 0)], "said": [S.load(A / "stage486", "said", 0)]}
    first = json.loads((A / "stage481/net.json").read_text())["values"]["asked|0"]
    far = {"stage 481's numbers again (.002)": max(abs(float(x["E"][0][k][0]) - first[k]) for k in ("agree", "read")),
           "from averaged 1 mm scans against from 2 mm scans, agreement (.03)": abs(float(x["A"][0]["agree"][0] - x["E"][0]["agree"][0])), "the same, reading (.010)": abs(float(x["A"][0]["read"][0] - x["E"][0]["read"][0]))}
    if not os.environ.get("S476_TRIAL") and not all(v <= g for v, g in zip(far.values(), (.002, .03, .010))):
        W.stop(f"a gate: {far}")
    d = {f"{i} against {j}": {k: beside(x[i], x[j], k) for k in S.PARTS} for i, j in (("D", "A"), ("D", "C"), ("B", "A"), ("C", "A"))}
    words = {"1": more(d["D against A"]["read"]), "2": adds(d["D against C"]["read"])}
    words["what follows"] = follows(words["1"], words["2"])
    told = W.scanner_of(O)
    f3 = lambda v: "out of reach" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    lines = [words["what follows"], f"1. does the finer task know more (D against A, at the same agreement)? {words['1']}, {f3(d['D against A']['read'])}", f"2. does that take 1 mm scans (D against C)? {words['2']}, {f3(d['D against C']['read'])}", "",
             "numbers | shared in people left out | t, numbers kept | agreement | number by number | reading, both; T1; FLAIR | own parts | faintest third | protocol told from T1, FLAIR"]
    for n, q in x.items():
        m, v = made.get(n), lambda k, q=q[0]: float(np.ravel(q[k])[0])
        s = [told[f"{h.lower()}_protocol"]["sets"].get(n, {}).get(h, np.nan) if told else np.nan for h in ("T1", "FLAIR")]
        lines.append(f"{n}: {WORDS[n]} | " + (f"{m['shared']:.1f} | {m['t']}, {m['kept']}" if m else "- | -") + f" | {v('agree'):.3f} | {v('alike'):.2f} | {v('read'):.3f}; {v('T1'):.3f}; {v('FLAIR'):.3f} | {v('own'):.3f} | {v('faint'):.3f} | {s[0]:.2f}, {s[1]:.2f}")
    lines += ["", "at the same agreement"] + [f"{k}: " + "; ".join(f"{q} {f3(v)}" for q, v in e.items()) for k, e in d.items()] + ["", "gates: " + json.dumps(far)]
    W.write(O, "check", lines, {"words": words, "against": d, "gates": far, "made": made, "values": {f"{n}|{t}": {k: float(np.ravel(v)[0]) for k, v in q[i].items()} for n, q in x.items() for i, t in enumerate(S.TRIPS[:len(q)])}, "protocol": told})
    print("CHECK DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("make", "trips", "count", "protocol", "answer"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    W.K.free()
    todo = {"count": [(n, 0) for n in (*PATHS, "plain1")], "trips": TODO}
    {"make": make, "protocol": W.protocol, "answer": answer}[a.what](a) if a.what not in todo else spread(a, a.what, todo[a.what])
