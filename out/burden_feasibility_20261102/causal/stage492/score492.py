"""Stage 492 (RULES.md), part A: what do 16 region networks add to the new network's answers, also when T1 and FLAIR have to agree as well? Saved codes, no training, processors only; files with one row a person stay in O on the cluster.
  python score492.py codes | pieces | answer  O --adni A [--jobs J]
A code is named by its blocks and its seed. N the new network's answers, P 16 regions at 1 mm, Q 16 regions at 2 mm, W whole brain at 1 mm with small matches, U usual network, S regions at 2 mm trained with moves of 3 mm (seed 42 only).
NP42: N and P of seed 42 joined. NN42, PP42: the same network twice, seed 42 with the next seed."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import align474 as M
import check476 as W
import layers409 as L
import score481 as S
import score486 as E
import score487 as V

SEEDS, NEXT, STEP = (42, 1, 2), {42: 1, 1: 2, 2: 42}, W.STEP
FILES = {"P": "stage330/joined/F16_s{}.npz", "Q": "stage305/joined/R512_s{}.npz", "W": f"stage421/exports/adni_n4_192_codebatch_predict0_small256w4_c512_20k_j3_aeenc5_scanonly_s{{}}_step{STEP:05d}.npz",
         "U": f"stage333/exports/{V.RUN.format('', '{}')}_step{STEP:05d}.npz", "S": "stage330/shift/joined/S16_s{}.npz"}
WORDS = {"N": "new network, its answers", "P": "16 regions, 1 mm", "Q": "16 regions, 2 mm", "W": "whole brain, 1 mm, small matches", "U": "usual network", "S": "16 regions, 2 mm, moves of 3 mm"}
JOINS = ("NP", "NN", "NQ", "PP", "NW", "UP", "NS")   # the first three come first in the queue
of = lambda k: (42,) if "S" in k else SEEDS
TODO = [f"{k}{s}" for k in JOINS for s in of(k)] + [f"{k}{s}" for k in WORDS if k != "S" for s in SEEDS]
SAVED = {"N": "said", "U": "plain"}   # stages 486 and 487 scored them: their pieces have to come back
READ = {"P": "r", "W": "n"}           # stage 421 read them
PAIRS = {"2a": ("NQ", "NN"), "2b": ("NP", "NN"), "2c": ("NP", "NQ"), "4": ("NP", "PP"), "W in place of P": ("NW", "NN"), "P with the usual network, against P with the new one": ("UP", "NP")}
ADDS, KEEP, NEAR, OTHER = .015, 1e-6, 1e-4, "swap|read"   # OTHER: the reading by the other scan type's reader
times = lambda name: S.TRIPS if len(name.rstrip("0123456789")) == 2 else (0,)


# --- the codes --------------------------------------------------------------------------------------------------------


def block(both, n, own_sizes):
    """One network's numbers as a join takes them: each at spread 1 over the n training people, as the scoring does with a code alone (own_sizes: left as they are), and a total variance of 1."""
    out = []
    for x in both:
        z = x - x[:n].mean(0)
        z = z if own_sizes else z / (x[:n].std(0) + 1e-12)
        out.append(z / np.sqrt(z[:n].var(0).sum()))
    return out


def joined(one, two):
    """Two blocks side by side, then the study's fixed turn: the scoring brings every number to the same spread, which would undo the blocks' equal weights."""
    return L.turned([np.hstack(q) for q in zip(one, two)])


def answers(A, s, ids):
    """The new network's answers for everybody, made from its codes and its one answer layer, and how far the saved ones are."""
    run = V.RUN.format("aimalign481_", s)
    code = opened(A / f"stage{481 if s == 42 else 487}/exports/{run}_step{STEP:05d}.npz", ids)
    weight, bias = V.layer_of(A / f"runs/{run}/model_{STEP:05d}.pt")
    said = L.turned(E.answers([E.trainers(c, slice(0, W.N)) for c in code], weight, bias))
    saved = W.numbers(A / ("stage486" if s == 42 else f"stage487/s{s}"), "said")
    return said, max(float((np.abs(a - b) / b.std(0)).max()) if a.shape == b.shape else np.inf for a, b in zip(said, saved))


def opened(path, ids):
    """[T1's, FLAIR's] 512 numbers of everybody, if the file holds the study's people in their order."""
    code, who = W.Q.code_file(path)
    if len(who[0]) != W.N or not np.array_equal(np.concatenate(who), ids):
        W.stop(f"{path.name}: other people, or another order")
    if code.shape != (2, len(ids), 512) or not np.isfinite(code).all() or np.allclose(code[0], code[1]):
        W.stop(f"{path.name}: {code.shape}, not finite, or one code for both scan types")
    return list(code.astype(np.float64))


def same_people(one, two):
    """Whom one code finds alike the other finds alike too, if row i is the same person in both: correlation of the products between people, and the largest of 100 random orders."""
    k, r = [], np.random.default_rng(492)
    for both in (one, two):
        z = np.hstack([(x - x.mean(0)) / (x.std(0) + 1e-12) for x in both])
        k.append(z @ z.T)
    on, all_ = ~np.eye(len(k[0]), dtype=bool), np.arange(len(k[0]))
    alike = lambda i: float(np.corrcoef(k[0][on], k[1][np.ix_(i, i)][on])[0, 1])
    return alike(all_), max(alike(r.permutation(all_)) for _ in range(100))


def codes(a):
    O, A, n = a.o, a.adni, W.N
    _, ids, _ = W.start(O, A)
    code, far = {}, {}
    for s in SEEDS:
        code["N", s], far[s] = answers(A, s, ids)
        if not far[s] <= KEEP:
            W.stop(f"the answers of seed {s} are not the ones that were scored: {far[s]:.1e} of a number's spread away")
        code |= {(k, s): opened(A / f.format(s), ids) for k, f in FILES.items() if s in of(k)}
    for k in FILES:
        for s in of(k):
            if len(of(k)) > 1 and np.allclose(code[k, s][0], code[k, NEXT[s]][0]):
                W.stop(f"{k}: seeds {s} and {NEXT[s]} are one network")
    alike = {f"{k}{s}": same_people([x[n:] for x in code["N", s]], [x[n:] for x in both]) for (k, s), both in code.items() if k != "N"}   # the 431 people outside the training set
    if not all(own > max(.05, chance) for own, chance in alike.values()):
        W.stop(f"a file's rows are not the people of its names: {({k: v for k, v in alike.items() if not v[0] > max(.05, v[1])})}")
    blocks = {q: block(x, n, q[0] == "N") for q, x in code.items()}
    size, worst = {}, 0.0
    for name in TODO:
        k, s = name.rstrip("0123456789"), int(name.lstrip("NPQWUS"))
        if len(k) == 1:
            both = code[k, s]
        else:
            pair = blocks[k[0], s], blocks[k[1], NEXT[s] if k[0] == k[1] else s]
            both = joined(*pair)
            few = np.linspace(0, len(ids) - 1, 50).astype(int)   # products between people: the turn changes nothing, and both blocks weigh the same
            worst = max(worst, *(float(np.abs(x[few] @ x[few].T - sum(b[v][few] @ b[v][few].T for b in pair)).max()) for v, x in enumerate(both)))
            worst = max(worst, *(abs(float(b[v][:n].var(0).sum()) - 1) for b in pair for v in range(2)))
        if not all(np.isfinite(x).all() for x in both):
            W.stop(f"{name} is not finite")
        np.savez(O / f"local/set_{name}.npz", t1=both[0], flair=both[1])
        size[name] = both[0].shape[1]
    if not worst <= 1e-9:
        W.stop(f"a join is not its two blocks at equal weights: {worst:.1e}")
    (O / "local/trips").mkdir(exist_ok=True)
    (O / "made.json").write_text(json.dumps({"people": len(ids), "training people": n, "answers, distance to the saved ones": far, "people alike in the new network's answers and in this code, and in random orders": alike, "joins, distance to their blocks": worst, "numbers a scan type": size}, indent=1))
    print(f"CODES {len(TODO)}; the answers are the saved ones within {max(far.values()):.1e}", flush=True)


# --- scoring ----------------------------------------------------------------------------------------------------------


def columns():
    """{name: weight of each of the 253 measures, their 253 own parts and 10 numbers for size}: stage 481's three, the kinds and stage 384's other groups."""
    g, none, ten = W.Q.groups(), np.zeros(253), np.zeros(10)
    few = "12 medial temporal measures"
    return S.weights_of() | {k: np.r_[v, none, ten] for k, v in g.items() if k != next(iter(g))} | {f"{few}, own parts": np.r_[none, g[few], ten]}


def swapped(p, w, m, made, wide):
    """[T1 to FLAIR, FLAIR to T1]: a reader fitted on one scan type's codes, used on the other's of the people left out. Stage 474's (align474.swapped), but for the number of columns, which it fixes at 512."""
    import score260

    import bias304 as F

    grid, out = score260.GRIDS["wide"], []
    for v in range(2):
        pred = np.zeros(m.shape)
        for (fit, o), c in zip(p.folds, made):
            x, n = np.vstack([M.scaled(c[v], fit)[fit], M.scaled(c[1 - v], fit)[o]]), len(fit)
            pred[o], *_ = score260.kprime_columns(W.Q.kernel_of(x @ x.T, float(wide), np.arange(n), np.arange(n, len(x)), grid), m[fit], grid["ridge"])
        out.append(1 - F.unread(w, m[p.held], pred[p.held]))
    return out


def piece(O, name):
    """One code at every number of trips it needs: stage 481's trip_one, with the numbers of a join counted as they are and more groups of measures. `agree` holds a sum a person and stays on the cluster."""
    import bias304 as F

    left = [t for t in times(name) if not (O / f"local/trips/{name}_{t}.npz").exists()]
    if not left:
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    p = W.Q.people_of(O, "all")
    with np.load(O / "local/own.npz") as d:
        y = np.hstack([p.y, d["own"], d["size"]])
    m, w, cols = (y - y.mean(0)) / y.std(0), F.weights(int(p.held.sum()), p.seed), columns()
    train, new, at = np.flatnonzero(~p.held), np.flatnonzero(p.held), np.full(len(p.held), -1)
    at[new] = np.arange(len(new))
    z = [M.scaled(x[p.rows], train) for x in W.numbers(O, name)]
    one = z[0].shape[1] if len(times(name)) > 1 else 512   # a code alone is read as before (the answers too: 512 was used for their 292)
    steps = [M.Step(z, train, np.intersect1d(new, fit)) for fit, _ in p.folds] if any(left) else None
    for t in left:
        made, far, out = [s.change("trip", t) for s in steps] if t else [z] * 5, np.empty((2, 2, 2, len(new))), {}
        for (fit, o), c in zip(p.folds, made):
            b = np.intersect1d(new, o)
            far[..., at[b]] = M.agreement(c, np.intersect1d(new, fit), b)
        k = [np.stack([M.gram(c[v], fit) for (fit, _), c in zip(p.folds, made)]) for v in range(2)]
        for how, (x, wide) in ({"side": (k[0] + k[1], 2 * one)} | ({} if t else {"T1": (k[0], one), "FLAIR": (k[1], one)})).items():
            r = 1 - M.reading(p, w, m, x, wide)
            out |= {f"{how}|{n}": r @ g for n, g in cols.items()}
        cross = swapped(p, w, m, made, one)
        out |= {f"swap|{n}": (cross[0] + cross[1]) @ g / 2 for n, g in cols.items()} | ({} if t else {f"{h}|read": r @ cols["read"] for h, r in zip(("T1 to FLAIR", "FLAIR to T1"), cross)})
        out["agree"] = far
        if not all(np.isfinite(x).all() for x in out.values()):
            W.stop(f"{name}, {t} trips: not finite")
        path = O / f"local/trips/{name}_{t}.npz"
        np.savez(path.with_name(f".{path.name}"), **out)
        os.replace(path.with_name(f".{path.name}"), path)
    print("PIECE", name, len(left), flush=True)


def pieces(a):
    from joblib import Parallel, delayed

    import score492 as me

    Parallel(n_jobs=a.jobs, batch_size=1)(delayed(me.piece)(a.o, n) for n in TODO)
    print("PIECES", len(TODO), flush=True)


def load(O, name, t):
    """Group numbers of one code after t trips, in every draw of people."""
    import bias304 as F

    p = W.Q.people_of(O, "all")
    w = F.weights(int(p.held.sum()), p.seed)
    with np.load(O / f"local/trips/{name}_{t}.npz") as d:
        x = {k: d[k] for k in d.files}
    far = x.pop("agree")
    whole = [np.mean([1 - (w @ far[i, v, 0]) / (w @ far[i, v, 1]) for v in range(2)], 0) for i in range(2)]
    return {"agree": whole[0], "agree 64": whole[1]} | {k.removeprefix("side|"): v for k, v in x.items()}


# --- the comparisons --------------------------------------------------------------------------------------------------


def level(one, two, k="read"):
    """One copy: two codes at the same agreement, in every draw the higher of the two as they are. The one below gets as much of the step as brings it there, the other stays as it is.
    one, two: their points, from no trip to four. -> reading of one minus reading of two (draws); None if one of them doesn't get there."""
    goal, got = np.maximum(one[0]["agree"], two[0]["agree"]), []
    for path in (one, two):
        r = S.level(goal, np.stack([x["agree"] for x in path]), np.stack([x[k] for x in path]))
        if not np.isfinite(r[0]) or np.isfinite(r).mean() < .99:
            return None
        got.append(r)
    d = got[0] - got[1]   # at most 1 draw in 100 is out of reach: it counts for the code that is already there
    return np.where(np.isfinite(got[0]), np.where(np.isfinite(got[1]), d, np.nanmax(d)), np.nanmin(d))


def needed(one, two):
    """How many trips each of the two needs for that, with everybody counted once."""
    goal = np.maximum(one[0]["agree"], two[0]["agree"])[:1]
    return [float(S.level(goal, np.stack([x["agree"][:1] for x in path]), np.array(S.TRIPS, float)[:, None])[0]) for path in (one, two)]


def word(d):
    if d is None:
        return "OUT OF REACH"
    if d[0] >= ADDS and d[1] > 0 and min(d[3]) > 0:
        return "ADDS"
    return "NOTHING TO ADD" if d[0] < ADDS and d[2] < ADDS else "CAN'T TELL"


def seen(d):
    """Is more read, at the same agreement, by a reader that learned on the other scan type? Only detail that both scan types hold can bring that."""
    if d is None:
        return "OUT OF REACH"
    if d[0] >= ADDS / 2 and d[1] > 0 and min(d[3]) > 0:
        return "SEEN"
    return "NOT SEEN" if d[0] < ADDS / 2 and d[2] < ADDS else "CAN'T TELL"


def both(own, other):
    """Questions 2 and 4: ADDS needs both halves; what the other scan type's reader doesn't see is not shared, however much the own reader gains."""
    if own != "OUT OF REACH" and other == "NOT SEEN":
        return "NOTHING TO ADD"
    return "CAN'T TELL" if own == "ADDS" and other != "SEEN" else own


def follows(same, asis, coarse):
    """What follows from questions 2b (same agreement), 3 (as they are) and 2a (the 2 mm regions)."""
    if same == "ADDS":
        return "PARCELS ADD SHARED DETAIL, TRAIN ONE NETWORK WITH IT"
    if same == "NOTHING TO ADD" and coarse != "ADDS":
        return {"ADDS": "PARCELS ADD, BUT NOT WHERE THE SCANS AGREE", "NOTHING TO ADD": "NOTHING TO ADD"}.get(asis, "CAN'T TELL")
    return "CAN'T TELL"


def whence(same, coarse, finer):
    """Only if the 1 mm regions add shared detail: is it the regions, or can it be the finer scans? finer: N+P minus N+Q at the same agreement."""
    if same != "ADDS":
        return "-"
    if coarse == "ADDS":
        return "THE REGIONS ADD AT 2 MM TOO"
    return "NOT SEEN AT 2 MM: IT CAN BE THE FINER SCANS" if (coarse, finer) == ("NOTHING TO ADD", "ADDS") else "REGIONS OR FINER SCANS: CAN'T TELL"


def gate(O, A):
    """Gate 3: what was scored before comes back, every draw."""
    far = {}
    for k, name in SAVED.items():
        for s in SEEDS:
            with np.load(O / f"local/trips/{k}{s}_0.npz") as d, np.load(A / ("stage486" if s == 42 else f"stage487/s{s}") / f"local/trips/{name}_0.npz") as e:
                far[f"{k}{s}, stages 486 and 487"] = max(float(np.abs(d[q] - e[r]).max()) for q, r in [(q, q) for q in ("agree", "T1|read", "FLAIR|read", *(f"side|{x}" for x in S.PARTS))] + [(f"{h}|read", f"swap|{h}") for h in ("T1 to FLAIR", "FLAIR to T1")])
    main = S.weights_of()["read"][:253]
    for k, name in READ.items():
        for s in SEEDS:
            with np.load(O / f"local/trips/{k}{s}_0.npz") as d, np.load(A / f"stage421/parts/{name}{s}.npz") as e:
                far[f"{k}{s}, stage 421"] = max(float(np.abs(d[f"{h}|read"] - (1 - e[h][:, :253]) @ main).max()) for h in ("side", "T1", "FLAIR"))
    if not max(far.values()) <= NEAR:
        W.stop(f"what was scored before comes out differently: {far}")
    return far


def compared(x, pairs):
    """x: {code: its points along the step}. The pairs at the same agreement and as they are, the two halves of questions 2 and 4, and the words."""
    keys = [k for k in x["NP42"][1] if k not in ("agree", "agree 64")]
    get = lambda k: [x[f"{k}{s}"] for s in of(k)]
    copies = lambda rows: V.over(rows) if len(rows) > 1 else [*S.ends(rows[0]), [float(rows[0][0])]]   # one copy: people only
    asis = lambda one, two, ks: {k: copies([p[0][k] - q[0][k] for p, q in zip(get(one), get(two))]) for k in ks if k in get(one)[0][0]}

    def same(one, two):
        d = {k: [level(p, q, k) for p, q in zip(get(one), get(two))] for k in keys}
        return None if any(v is None for v in d["read"]) else {k: copies(v) for k, v in d.items()} | {"trips needed": np.mean([needed(p, q) for p, q in zip(get(one), get(two))], 0).tolist()}

    at = {q: same(*k) for q, k in pairs.items()}
    wide = ["agree", "agree 64", *keys, *(f"{h}|{k}" for h in ("T1", "FLAIR") for k in keys), "T1 to FLAIR|read", "FLAIR to T1|read"]
    flat = {q: asis(*k, wide) for q, k in pairs.items()}
    halves = {q: (word(at[q] and at[q]["read"]), seen(at[q] and at[q][OTHER])) for q in pairs if len(q) < 3}
    words = {q: both(*h) for q, h in halves.items()} | {"3": word(flat["2b"]["read"]), "3, 2 mm regions": word(flat["2a"]["read"])}
    words["what follows"] = follows(words["2b"], words["3"], words["2a"])
    words["where it comes from"] = whence(words["2b"], words["2a"], words["2c"])
    return keys, wide, get, asis, at, flat, halves, words


def answer(a):
    O, A = a.o, a.adni
    far = gate(O, A)
    x = {n: [load(O, n, t) for t in times(n)] for n in TODO}
    keys, wide, get, asis, at, flat, halves, words = compared(x, PAIRS)
    one = [x["NS42"], x["NN42"], x["NQ42"]]   # the moves: one copy, people only
    moves = {f"S in place of Q, seed 42, against {n}": None if (d := level(one[0], b)) is None else S.ends(d) for n, b in (("two copies of the new network", one[1]), ("Q", one[2]))}
    own = {k: {q: V.over([p[0][q] for p in get(k)]) for q in wide if q in get(k)[0][0]} for k in WORDS if k != "S"}
    alone = {f"{WORDS[k]} minus {WORDS[j]}": asis(k, j, wide[:2] + keys[:3]) for k in "PQW" for j in "NU"}

    g = lambda d: "a code does not get there" if d is None else f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]" + (f" ({', '.join(f'{c:+.3f}' for c in d[3])})" if len(d) > 3 else "")
    v = lambda k, q: (lambda y: f"{np.mean(y):.3f} ({', '.join(f'{c:.3f}' for c in y)})")([float(p[0][q][0]) for p in get(k)])
    told = {"NN": "new network, two copies", "NP": "new network + 16 regions, 1 mm", "NQ": "new network + 16 regions, 2 mm", "PP": "16 regions, 1 mm, two copies", "NW": "new network + whole brain, 1 mm, small matches", "UP": "usual network + 16 regions, 1 mm", "NS": "new network + 16 regions, 2 mm, moves of 3 mm (seed 42)"}
    need = lambda q: "" if at[q] is None else f"; trips needed {at[q]['trips needed'][0]:.2f} and {at[q]['trips needed'][1]:.2f}"
    two = lambda q: f"{words[q]}. Same agreement: {halves[q][0]}, {g(at[q] and at[q]['read'])}{need(q)}. The other scan type's reader: {halves[q][1]}, {g(at[q] and at[q][OTHER])}"
    lines = [words["what follows"], f"where it comes from: {words['where it comes from']}",
             f"2a. like for like, regions at 2 mm, N+Q minus N+N': {two('2a')}",
             f"2b. main, regions at 1 mm, N+P minus N+N': {two('2b')}",
             f"2c. finer scans, N+P minus N+Q: {two('2c')}",
             f"3. N+P minus N+N', as they are: {words['3']}, {g(flat['2b']['read'])}; agreement {g(flat['2b']['agree'])}; the other scan type's reader {g(flat['2b'][OTHER])}",
             f"   N+Q minus N+N', as they are: {words['3, 2 mm regions']}, {g(flat['2a']['read'])}; agreement {g(flat['2a']['agree'])}; the other scan type's reader {g(flat['2a'][OTHER])}",
             f"4. the other way round, N+P minus P+P': {two('4')}. As they are {g(flat['4']['read'])}, agreement {g(flat['4']['agree'])}",
             "", "1. as they are, mean of the three copies (seeds 42, 1, 2)", "code | agreement | 64 directions | reading, both scans | T1 | FLAIR | reader of T1 on FLAIR | reader of FLAIR on T1 | own parts | faintest third | 12 medial temporal | hippocampus"]
    hip, few = next(k for k in keys if k.startswith("hippocampus")), "12 medial temporal measures"
    for k in [*own, *JOINS]:
        lines.append(f"{WORDS.get(k) or told[k]} | " + " | ".join(v(k, q) for q in ("agree", "agree 64", "read", "T1|read", "FLAIR|read", "T1 to FLAIR|read", "FLAIR to T1|read", "own", "faint", few, hip)))
    lines += ["", "alone, as they are"] + [f"{k}: agreement {g(d['agree'])}; reading {g(d['read'])}" for k, d in alone.items()]
    lines += ["", "after the step: trips, agreement, reading, reading by the other scan type's reader (mean of the copies)"]
    lines += [f"{told[k]}: " + "; ".join(f"{t} " + " ".join(f"{np.mean([p[i][q][0] for p in get(k)]):.3f}" for q in ("agree", "read", OTHER)) for i, t in enumerate(S.TRIPS)) for k in JOINS]
    for q, (i, j) in PAIRS.items():
        lines += ["", f"{q}: {told[i]} minus {told[j]}", "  same agreement: " + ("a code does not get there" if at[q] is None else "; ".join(f"{k} {g(at[q][k])}" for k in keys)), "  as they are: " + "; ".join(f"{k} {g(d)}" for k, d in flat[q].items() if "|" not in k or k.endswith("|read"))]
    lines += ["", *(f"{k}: {g(d)}" for k, d in moves.items()), "", f"gate 3, largest distance to what was scored before: {max(far.values()):.1e}"]
    values = {f"{n}|{t}": {k: float(q[0]) for k, q in y.items()} for n in TODO for t, y in zip(times(n), x[n])}
    W.write(O, "answer", lines, {"words": words, "halves": halves, "same agreement": at, "as they are": flat, "alone": own, "alone, differences": alone, "moves": moves, "values": values, "gate 3": far})
    print("ANSWER DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("codes", "pieces", "answer"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    W.K.free()
    {"codes": codes, "pieces": pieces, "answer": answer}[a.what](a)
