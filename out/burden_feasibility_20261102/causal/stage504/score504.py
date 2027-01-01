"""Stage 504 (RULES.md): do the 16 region networks still add beside the new network at 1 mm, which sees the same scans? Saved codes, no training, processors only; files with one row a person stay in O on the cluster.
Joins, step, readers and words are those of stages 492 and 499: their functions, called as they are on this stage's codes. O/a looks like stage 492's folder (ADNI's 272 people), O/b like stage 492b's (1,354 people of four other studies), O/view holds both under those names.
  python score504.py codes | adni | strength | pieces | answer  O --adni A [--jobs J]
M the new network at 1 mm, its answers; N the same at 2 mm; P 16 regions; C the usual network, whole brain; W whole brain with small matches (all three 1 mm); B 16 regions on blurred scans (seed 42, ADNI only). MP42: M and P of seed 42 joined. MM42: M of seed 42 with the next seed."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import score499 as F

X, B, S, K, V, W, stop = F.X, F.B, F.S, F.K, F.V, F.X.W, F.stop
SEEDS, NEXT, TRIPS, READ, OTHER, MAIN = F.SEEDS, X.NEXT, F.TRIPS, F.READ, F.OTHER, F.MAIN
RUN = "adni_n4_192_codebatch_predict0_{}c512_20k_j3_aeenc5_scanonly_s{}"
NEW_RUN = RUN.format("aimalign493_", "{}")
OLD = {"M": f"stage493/net/exports/{NEW_RUN}_step{X.STEP}.npz", "C": f"stage276/exports/{RUN.format('', '{}')}_step20k.npz", "W": X.FILES["W"], "P": X.FILES["P"]}   # ADNI's 1,552 people
FRESH = {"M": ("stage504/b", "f"), "C": ("stage425", "c"), "W": ("stage425", "n"), "P": ("stage425", "r")}   # the new people
BLURRED = "stage330/joined/B16_s42.npz"
JOINS, WORDS = ("MP", "MM", "MC", "MW"), {"M": "new network at 1 mm, its answers", "N": "new network at 2 mm, its answers", "P": "16 regions, 1 mm", "C": "usual network, whole brain, 1 mm", "W": "small matches, whole brain, 1 mm", "B": "16 regions, blurred scans"}
HERE = [f"{k}{s}" for k in JOINS for s in SEEDS] + ["MB42", "NB42"]
TODO = [f"{k}{s}_{t}" for t in TRIPS for k in (*JOINS, "M", "N") for s in SEEDS] + [f"MP{s}_fixed" for s in SEEDS] + [f"{k}{s}_0" for k in "CW" for s in SEEDS] + ["MP42_fixed.other"]
BEFORE = [f"NP{s}_{t}" for t in (*TRIPS, "fixed") for s in SEEDS] + [f"{k}{s}_0" for k in ("NN", "N", "P") for s in SEEDS]   # stage 499's pieces
PAIRS = {"1": ("MP", "MM"), "2a": ("MP", "MC"), "2b": ("MP", "MW")}


# --- the codes --------------------------------------------------------------------------------------------------------


def folders(O, A):
    for f in ("a/local/trips", "a/local/other", "b/local", "view", "local/pieces"):
        (O / f).mkdir(parents=True, exist_ok=True)
    for link, to in {"view/stage492": O / "a", "view/stage492b": O / "b", "b/people.npz": A / "stage425/people.npz", **{f"{x}/local/set_N{s}.npz": A / f"stage492{y}/local/set_N{s}.npz" for x, y in (("a", ""), ("b", "b")) for s in SEEDS}}.items():
        if not (O / link).exists():
            (O / link).symlink_to(to.resolve())


def codes(a):
    O, A, n = a.o, a.adni, W.N
    folders(O, A)
    _, ids, _ = W.start(O / "a", A)
    p, here, there = S.People(O / "b"), slice(None, len(ids)), slice(len(ids), None)
    everyone, few, code, like, far = np.arange(len(p.study)), np.arange(0, len(p.study), 3), {}, {}, {}
    for s in SEEDS:
        for k, f in OLD.items():
            folder, letter = FRESH[k]
            old, new = X.opened(A / f.format(s), ids), S.load(A / folder, f"{letter}{s}").astype(np.float64)
            if new.shape != (2, len(p.study), 512) or not np.isfinite(new).all() or np.array_equal(new[0], new[1]):
                stop(f"{k}{s}: {new.shape}, not finite, or one code for both scan types")
            like |= {f"{k}{s}, {w}": B.order(old[v][:n], S.without(p.where, new[v], everyone)) for v, w in enumerate(("T1", "FLAIR"))}
            code[k, s] = [np.vstack(q) for q in zip(old, new)]   # ADNI's people first
        said = X.L.turned(X.E.answers([X.E.trainers(c, slice(0, n)) for c in code["M", s]], *V.layer_of(A / f"runs/{NEW_RUN.format(s)}/model_{X.STEP:05d}.pt")))
        saved = W.numbers(A / f"stage493/net/score/s{s}", "said1")
        far[s] = max(float((np.abs(q[here] - r) / r.std(0)).max()) if q[here].shape == r.shape else np.inf for q, r in zip(said, saved))
        if not far[s] <= X.KEEP:
            stop(f"the answers of seed {s} are not the ones that stage 493 scored: {far[s]:.1e} of a number's spread away")
        code["M", s] = said
        code["N", s] = [np.vstack(q) for q in zip(W.numbers(O / "a", f"N{s}"), W.numbers(O / "b", f"N{s}"))]
    if not all(own > max(B.ALIKE, chance) for own, chance in like.values()):
        stop(f"a code of the new people has its numbers in another order than ADNI's: {like}")
    if any(np.allclose(code[k, s][0], code[k, NEXT[s]][0]) for k in OLD for s in SEEDS):
        stop("two seeds are one network")
    inside = lambda x: [S.without(p.where, v[there], everyone)[few] for v in x]
    alike = {f"{k}{s}, four studies": X.same_people(inside(code["C", s]), inside(code[k, s])) for k in "MWPN" for s in SEEDS}   # C's readings come back below, so its rows are the right people
    code["B", 42] = X.opened(A / BLURRED, ids)
    alike |= {f"{k}{s}, ADNI": X.same_people([x[n:len(ids)] for x in code["N", s]], [x[n:len(ids)] for x in both]) for (k, s), both in code.items() if k != "N"}   # the 431 people outside the training set
    if not all(own > max(.05, chance) for own, chance in alike.values()):
        stop(f"a file's rows are not the people of its numbers: {({k: v for k, v in alike.items() if not v[0] > max(.05, v[1])})}")
    blocks, size = {q: X.block(x, n, q[0] in "MN") for q, x in code.items()}, {}
    for name in [*HERE, *(f"{k}{s}" for k in "MCW" for s in SEEDS)]:
        k, s = name.rstrip("0123456789"), int(name.lstrip("MNPCWB"))
        pair = [blocks[k[0], s], blocks[k[-1], NEXT[s] if k == "MM" else s]]
        both = code[k, s] if len(k) == 1 else X.joined(*([v[here] for v in q] for q in pair) if "B" in k else pair)
        if not all(np.isfinite(x).all() for x in both):
            stop(f"{name} is not finite")
        np.savez(O / f"a/local/set_{name}.npz", t1=both[0][here], flair=both[1][here])
        if "B" not in k:
            np.savez(O / f"b/local/set_{name}.npz", t1=both[0][there], flair=both[1][there])
        size[name] = both[0].shape[1]
    (O / "made.json").write_text(json.dumps({"people": [len(ids), len(p.study)], "training people": n, "answers, distance to those of stage 493": far, "numbers a scan type": size, "numbers in ADNI's order, correlation of their pairs, and in random orders": like, "people alike in two codes, and in random orders": alike}, indent=1))
    print(f"CODES {len(size)}; the answers are stage 493's within {max(far.values()):.1e}; numbers in ADNI's order, r at least {min(q[0] for q in like.values()):.2f}, random orders at most {max(q[1] for q in like.values()):.2f}; "
          f"people alike at least {min(q[0] for q in alike.values()):.2f}, random orders at most {max(q[1] for q in alike.values()):.2f}", flush=True)


# --- reading ----------------------------------------------------------------------------------------------------------


def spread(a, what, todo):
    from joblib import Parallel, delayed

    import score504 as me

    return Parallel(n_jobs=a.jobs, batch_size=1)(delayed(getattr(me, what))(a.o, *q) for q in todo)


def local(O, how, name, t):
    """One code of ADNI's 272 people. usual: stage 492's piece (all its trips at once). other: stage 499's reader of the other scan type."""
    path = O / f"a/local/other/{name}_{t}.npz"
    if how == "usual":
        X.piece(O / "a", name)
    elif not path.exists():
        x = F.in_adni(O / "view", name, t)
        if not all(np.isfinite(v).all() for v in x.values()):
            stop(f"{name}, {t} trips: not finite")
        np.savez(path.with_name(f".{path.name}"), **x)
        os.replace(path.with_name(f".{path.name}"), path)


def adni(a):
    todo = [("usual", n, 0) for n in HERE + [f"{k}{s}" for k in "MC" for s in SEEDS]] + [("other", n, t) for t in TRIPS for n in HERE]
    spread(a, "local", todo)
    print("ADNI", len(todo), flush=True)


def within(O, name, trips):
    """Agreement in ADNI's 431 people that no network was trained on, after each number of trips (score499.within, for any join): five parts, the step's penalties and the line between the scan types from four, judged on the fifth."""
    os.sched_setaffinity(0, range(os.cpu_count()))
    x, n = W.numbers(O / "a", name), W.N
    part = np.random.default_rng(499).permutation(len(x[0]) - n) % 5
    far = np.empty((len(trips), 2, 2, len(part)))
    for f in range(5):
        fit, out = np.flatnonzero(part != f), np.flatnonzero(part == f)
        step = F.learned(x, n + fit)
        for i, t in enumerate(trips):
            far[i][..., out] = F.M.agreement(F.after(step, t), n + fit, n + out)[0]
    return [float(np.mean([1 - q[v, 0].sum() / q[v, 1].sum() for v in range(2)])) for q in far]


def strength(a):
    """One number of trips for the three copies, chosen on ADNI's 431 alone: the first at which M+P agrees as well as M+M' does as it is (means of the copies)."""
    todo = [(f"{k}{s}", TRIPS if k == "MP" else (0,)) for k in ("MP", "MM") for s in SEEDS]
    got = dict(zip([n for n, _ in todo], spread(a, "within", todo)))
    path, goal = np.mean([got[f"MP{s}"] for s in SEEDS], 0), float(np.mean([got[f"MM{s}"] for s in SEEDS]))
    t = F.reached(path, goal)
    keep = {"trips": TRIPS[-1] if t is None else round(t, 2), "enough": t is not None, "M+P on ADNI's 431 people after each number of trips": dict(zip(map(str, TRIPS), path.tolist())), "M+M' as it is": goal, "each code": got}
    (a.o / "strength.json").write_text(json.dumps(keep, indent=1))
    print(f"STRENGTH {keep['trips']} trips, chosen on ADNI alone{'' if keep['enough'] else ': the most there is, not enough'}", flush=True)


def away(O, name):
    """One piece of the four studies, as stage 499 reads it."""
    F.piece(O, O / "view", name)


def pieces(a):
    spread(a, "away", [(n,) for n in TODO])
    print("PIECES", len(TODO), flush=True)


# --- the comparisons --------------------------------------------------------------------------------------------------


def copies(rows):
    """Three copies: mean, interval over people and copies, each copy. One copy: interval over people only."""
    return V.over(rows) if len(rows) > 1 else [*X.S.ends(rows[0]), [float(rows[0][0])]]


def same(one, two, keys):
    """Two codes at the same agreement, copy by copy. one, two: each copy's points along the step. None: one of them does not get there."""
    d = {q: [X.level(i, j, q) for i, j in zip(one, two)] for q in keys}
    return None if any(v is None for v in d[READ]) else {q: copies(v) for q, v in d.items()} | {"trips needed": [X.needed(i, j) for i, j in zip(one, two)]}


def halves(d):
    """The word, and its two halves: the usual reader, the other scan type's."""
    h = X.word(d and d[READ]), X.seen(d and d[OTHER])
    return X.both(*h), h


def follows(w):
    """w: {question: word}; "1" the four studies, "1, ADNI" the 272 people."""
    first = {"ADDS": "THE REGIONS STILL ADD BESIDE THE 1 MM NETWORK" + ("" if w["1, ADNI"] == "ADDS" else ", IN FOUR OTHER STUDIES")}.get(w["1"], "CAN'T TELL")
    if w["1"] == "NOTHING TO ADD" and w["1, ADNI"] != "ADDS":
        first = "NO GAIN FROM THE REGIONS BESIDE THE 1 MM NETWORK"
    if w["1"] != "ADDS":
        whence = "-"
    elif w["2a"] == "NOTHING TO ADD":
        whence = "ANY OTHER 1 MM NETWORK ADDS AS MUCH"
    elif w["2a"] == "ADDS" and w["2b"] in ("ADDS", "NOTHING TO ADD"):
        whence = "IT IS THE REGIONS" if w["2b"] == "ADDS" else "SMALL MATCHES ADD AS MUCH AS REGIONS"
    else:
        whence = "REGIONS OR ANOTHER NETWORK: CAN'T TELL"
    better = (w["3"], w["3, agreement"]) == ("ADDS", "KEEPS THE AGREEMENT")
    return {"what follows": first, "where it comes from": whence, "the finished system": "THE FINISHED SYSTEM IS BETTER AT 1 MM" if better else "THE 2 MM NETWORK STAYS IN THE FINISHED SYSTEM"}


def compared(raw, before, here):
    """raw, before: the pieces of the four studies, this stage's and stage 499's. here: {code: its points} on ADNI's 272 people."""
    path = lambda k: [[(raw if k != "NP" else before)[f"{k}{s}_{t}"] for t in TRIPS] for s in SEEDS]
    lone = lambda k: [[before[f"{k}{s}_0"]] for s in SEEDS]
    ours = lambda k: [here[f"{k}{s}"] for s in SEEDS]
    keys, local_ = [q for q in raw["MP42_0"] if q.startswith(("read|", "other|"))], [q for q in here["MP42"][1] if "agree" not in q]
    at = {q: same(path(i), path(j), keys) for q, (i, j) in PAIRS.items()} | {f"{q}, ADNI": same(ours(i), ours(j), local_) for q, (i, j) in PAIRS.items()}
    at |= {"4": same(path("M"), path("N"), keys), "M+C minus M+M'": same(path("MC"), path("MM"), keys), "M+W minus M+M'": same(path("MW"), path("MM"), keys), "M+P minus N+P": same(path("MP"), path("NP"), keys),
           "M+C minus M+M', ADNI": same(ours("MC"), ours("MM"), local_), "M+W minus M+M', ADNI": same(ours("MW"), ours("MM"), local_), "M+B minus M+P, ADNI, seed 42": same([here["MB42"]], [here["MP42"]], local_)}
    fixed = {q: copies([raw[f"MP{s}_fixed"][q] - before[f"NP{s}_fixed"][q] for s in SEEDS]) for q in raw["MP42_0"]}
    asis = lambda i, j: {q: copies([x[0][q] - y[0][q] for x, y in zip(i, j)]) for q in i[0][0] if q in j[0][0]}
    flat = {"1": asis(path("MP"), path("MM")), "1, ADNI": asis(ours("MP"), ours("MM")), "4": asis(path("M"), path("N")), "the finished system minus M+M'": {q: copies([raw[f"MP{s}_fixed"][q] - raw[f"MM{s}_0"][q] for s in SEEDS]) for q in raw["MP42_0"]}}
    less = {q: [(X.level(i, j, q), X.level(k, l, q)) for i, j, k, l in zip(path("NP"), lone("NN"), path("MP"), path("MM"))] for q in (READ, OTHER)}   # beside N, beside M
    less = None if any(d is None for v in less.values() for pair in v for d in pair) else {q: copies([i - j for i, j in v]) for q, v in less.items()}
    words, half = {}, {}
    for q in (*PAIRS, *(f"{q}, ADNI" for q in PAIRS)):
        words[q], half[q] = halves(at[q])
    words["3"], half["3"] = halves(fixed)
    words |= {"3, agreement": F.keeps(fixed["agree"]), "4": "OUT OF REACH" if at["4"] is None else V.more(at["4"][READ])}
    return at, fixed, flat, less, half, words | follows(words)


def opened(folder, names, p):
    out = {}
    for n in names:
        with np.load(folder / f"{n}.npz") as d:
            out[n] = {k: d[k] for k in d.files}
        if str(out[n].pop("met")) != K.draws_met(p):
            stop(f"{n} met other people, folds, draws or volumes")
    return out


def on_adni(O, name):
    """A join's points along the step on ADNI's 272 people, both readers, in every draw."""
    out = []
    for t in TRIPS:
        x = X.load(O / "a", name, t)
        with np.load(O / f"a/local/other/{name}_{t}.npz") as d:
            if not np.abs(d["agree"] - x["agree"]).max() <= (.002 if 0 < t < 1 else 1e-8):   # a join has more numbers than there are people to learn the step from: in the directions they leave open, a power below 1 makes rounding visible
                stop(f"{name}, {t} trips: the two readers met other codes or people")
            out.append({q: v for q, v in x.items() if not q.startswith("swap|")} | {READ: x["read"], OTHER: d[OTHER]})   # swap|: the reader as it was before stage 499
    return out


def gate(O, A, p, raw, before):
    """Gates 4 and 5: what was scored before comes back in every draw, and exchanged people read about nothing."""
    far, main = {}, S.weights(p)[MAIN]
    for s in SEEDS:
        for k, name in (("M", "said1"), ("C", "plain1")):
            with np.load(O / f"a/local/trips/{k}{s}_0.npz") as d, np.load(A / f"stage493/net/score/s{s}/local/trips/{name}_0.npz") as e:
                far[f"{k}{s}, ADNI, stage 493"] = max(float(np.abs(d[q] - e[q]).max()) for q in ("agree", "T1|read", "FLAIR|read", *(f"side|{x}" for x in X.S.PARTS)))
        for k, name in (("C", "c"), ("W", "n")):
            with np.load(A / f"stage460/parts/{name}{s}.npz") as d:
                far[f"{k}{s}, four studies, stage 460"] = float(np.abs(raw[f"{k}{s}_0"][READ] - d["all"] @ main).max())
        far[f"N{s}, four studies, stage 499"] = max(float(np.abs(v - before[f"N{s}_0"][q]).max()) for q, v in raw[f"N{s}_0"].items())
    if not max(far.values()) <= X.NEAR:
        stop(f"what was scored before comes out differently: {far}")
    mixed = {q: float(raw["MP42_fixed.other"][q][0]) for q in (READ, OTHER)}
    if not all(B.MIXED[0] <= x <= B.MIXED[1] for x in mixed.values()):
        stop(f"exchanged people do not read about 0: {mixed}")
    return far, mixed


TOLD = {"M": "M, new network at 1 mm", "N": "N, new network at 2 mm", "P": "P, 16 regions, 1 mm", "C": "C, usual network, whole brain, 1 mm", "W": "W, small matches, whole brain, 1 mm", "MM": "M+M', two copies", "MP": "M+P", "MC": "M+C", "MW": "M+W", "NN": "N+N', two copies", "NP": "N+P"}


def answer(a):
    O, A, p = a.o, a.adni, S.People(a.o / "b")
    raw, before, here = opened(O / "local/pieces", TODO, p), opened(A / "stage499/local/pieces", BEFORE, p), {n: on_adni(O, n) for n in HERE}
    far, mixed = gate(O, A, p, raw, before)
    at, fixed, flat, less, half, words = compared(raw, before, here)
    alone = {k: [X.load(f, f"{k}{s}", 0) for s in SEEDS] for k, f in (("M", O / "a"), ("C", O / "a"), ("N", A / "stage492"))}
    kinds = {q: copies([x[q] - y[q] for x, y in zip(alone["M"], alone["N"])]) for q in alone["M"][0] if "|" not in q}
    sharp = [X.load(A / "stage492", "NP42", t) for t in TRIPS]
    blurred = same([here["NB42"]], [[x | {READ: x["read"]} for x in sharp]], [READ, "cortical thickness", "own", "faint"])
    trips, old = json.loads((O / "strength.json").read_text()), json.loads((A / "stage499/strength.json").read_text())["trips"]
    chosen, goal = trips["M+P on ADNI's 431 people after each number of trips"], trips["M+M' as it is"]

    g = lambda d: "does not get there" if d is None else f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]" + (f" ({', '.join(f'{c:+.3f}' for c in d[3])})" if len(d[3]) > 1 else "")
    v = lambda rows: f"{np.mean(rows):.3f} ({', '.join(f'{c:.3f}' for c in rows)})"
    need = lambda d: "" if d is None else "; trips needed " + ", ".join(f"{i:.2f} and {j:.2f}" for i, j in d["trips needed"])
    said = lambda q, d: f"{words[q]}. Usual reader: {half[q][0]}, {g(d and d[READ])}. The other scan type's reader: {half[q][1]}, {g(d and d[OTHER])}"
    lines = [words["what follows"], f"where it comes from: {words['where it comes from']}", words["the finished system"]]
    title = {"1": "main, M+P minus M+M'", "2a": "M+P minus M+C", "2b": "M+P minus M+W"}
    lines += [f"{q}. {title[q]} at the same agreement, {place}: {said(q + tail, at[q + tail])}{need(at[q + tail])}" for q in PAIRS for place, tail in (("four studies", ""), ("ADNI's 272", ", ADNI"))]
    lines += [f"3. the finished system at 1 mm, {trips['trips']} trips, minus the one at 2 mm, {old} trips: {words['3, agreement']}, {g(fixed['agree'])}; reading: {said('3', fixed)}",
              f"4. M minus N at the same agreement, four studies: {words['4']}, {g(at['4'] and at['4'][READ])}; the other scan type's reader {g(at['4'] and at['4'][OTHER])}{need(at['4'])}; as they are, agreement {g(flat['4']['agree'])}, reading {g(flat['4'][READ])}"]
    show = lambda name, rows, ks: f"{name} | " + " | ".join(v([float(x[q][0]) for x in rows]) if q in rows[0] else "-" for q in ks)
    lines += ["", "four studies, as they are: code | agreement | reading | the other scan type's reader"]
    lines += [show(TOLD[k], [(raw if k not in ("P", "NN", "NP") else before)[f"{k}{s}_0"] for s in SEEDS], ("agree", READ, OTHER)) for k in TOLD]
    lines += [show(f"finished system, {n}", [x[f"{k}{s}_fixed"] for s in SEEDS], ("agree", READ, OTHER)) for n, x, k in (("M+P", raw, "MP"), ("N+P", before, "NP"))]
    lines += ["", "ADNI's 272 people, as they are: code | agreement | reading | the other scan type's reader | own parts | faintest third | cortical thickness"]
    rows = {TOLD[k]: alone[k] for k in "MNC"} | {TOLD[k]: [here[f"{k}{s}"][0] for s in SEEDS] for k in JOINS} | {"M+B, seed 42": [here["MB42"][0]], "N+B, seed 42": [here["NB42"][0]]}
    lines += [show(n, x, ("agree", "read", OTHER, "own", "faint", "cortical thickness")) for n, x in rows.items()]
    lines += ["", "after the step: trips, agreement, reading, the other scan type's reader (mean of the copies)"]
    lines += [f"{place}, {TOLD[k]}: " + "; ".join(f"{t} " + " ".join(f"{np.mean([x[i][q][0] for x in rows]):.3f}" for q in ("agree", READ, OTHER)) for i, t in enumerate(TRIPS)) for place, k, rows in
              [("four studies", k, [[raw[f"{k}{s}_{t}"] for t in TRIPS] for s in SEEDS]) for k in (*JOINS, "M", "N")] + [("ADNI", k, [here[f"{k}{s}"] for s in SEEDS]) for k in JOINS]]
    lines += ["ADNI's 431 people, where the fixed step was chosen, M+P: " + "; ".join(f"{t} {x:.3f}" for t, x in chosen.items()) + f"; M+M' {goal:.3f}"]
    lines += ["", f"how much smaller the regions' gain is beside M than beside N, four studies, at the same agreement: usual reader {g(less and less[READ])}, the other scan type's reader {g(less and less[OTHER])}",
              "M minus N on ADNI, as they are, by kind of measure: " + "; ".join(f"{q} {g(d)}" for q, d in kinds.items()),
              "blurred scans, N+B minus N+P, ADNI, seed 42, at the same agreement: " + ("does not get there" if blurred is None else "; ".join(f"{q} {g(d)}" for q, d in blurred.items() if q != "trips needed"))]
    for q, d in at.items():
        lines += ["", f"{q}, at the same agreement{need(d)}"] + ([] if d is None else [f"{k}: {g(x)}" for k, x in d.items() if k != "trips needed"])
    for q, d in {"3, the finished systems": fixed, **{f"{k}, as they are": x for k, x in flat.items()}}.items():
        lines += ["", q] + [f"{k}: {g(x)}" for k, x in d.items()]
    lines += ["", f"people {len(p.study)}, volumes {len(p.names)}; what was scored before comes back within {max(far.values()):.1e}; exchanged people read " + ", ".join(f"{x:+.3f}" for x in mixed.values())]
    values = {n: {q: float(x[q][0]) for q in ("agree", READ, OTHER)} for n, x in raw.items()} | {f"ADNI|{n}|{t}": {q: float(x[q][0]) for q in ("agree", READ, OTHER)} for n, y in here.items() for t, x in zip(TRIPS, y)}
    W.write(O, "answer", lines, {"words": words, "halves": half, "same agreement": at, "finished": fixed, "as they are": flat, "smaller beside M": less, "M minus N on ADNI by kind": kinds, "blurred beside N": blurred, "trips": trips["trips"], "values": values, "comes back within": far, "exchanged people": mixed, "people": len(p.study), "volumes": len(p.names)})
    print("ANSWER DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("codes", "adni", "strength", "pieces", "answer"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    W.K.free()
    {"codes": codes, "adni": adni, "strength": strength, "pieces": pieces, "answer": answer}[a.what](a)
