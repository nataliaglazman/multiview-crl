"""Stage 499 (RULES.md): does what the 16 region networks add to the new network hold in four other studies when T1 and FLAIR have to agree as well? The codes, joins and people of stage 492; no training, no export, processors only.
The step is stage 492's: its lines from ADNI's 1,121 training people, their penalties from the pairs of ADNI's 431 other people, no labels. It is used unchanged on the 1,354 people of the other studies. New is how the other scan type's reader
chooses its settings (by_the_other). Files with one row a person stay in O on the cluster.
  python score499.py gate | strength | pieces | answer  O --adni A [--jobs J]
gate: the new reader on ADNI's 272 people, before anything of the four studies is opened. A piece is NAME_HOW: NP42_0.5 the join of seed 42 after half a trip of ADNI's step, NP42_fixed after the one strength chosen on ADNI, NP42_fixed.other
the same with the people of each study exchanged, NN42_0 as it is."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import other492 as B
import score492 as X

S, R, K, M, V = B.S, B.R, B.K, X.M, X.V
SEEDS, TRIPS, stop = X.SEEDS, X.S.TRIPS, X.W.stop
ASIS = [f"{k}{s}" for k in ("NN", "N", "P", "U") for s in SEEDS] + ["E0"]
TODO = [f"NP{s}_{t}" for t in TRIPS for s in SEEDS] + [f"NP{s}_fixed" for s in SEEDS] + [f"{n}_0" for n in ASIS] + ["NP42_fixed.other"]
MAIN, READ, OTHER = "both kinds", "read|both kinds", "other|both kinds"
KEEPS = -.015   # half of the lead in agreement that two copies of the new network have there over the usual one


# --- the step ---------------------------------------------------------------------------------------------------------


def both(A, name):
    """[T1's, FLAIR's] numbers of ADNI's 1,552 people, then of the new ones; how many the first are."""
    old, new = X.W.numbers(A / "stage492", name), X.W.numbers(A / "stage492b", name)
    return [np.vstack(q) for q in zip(old, new)], len(old[0])


def learned(x, others):
    """Stage 492's step: lines from ADNI's training people (the first rows), each line's penalty the one that guesses `others`, people no network was trained on, best. It can then change everybody's numbers."""
    train = np.arange(X.W.N)
    return M.Step([M.scaled(v, train) for v in x], train, others)


def after(step, t):
    return step.change("trip", t) if t else step.z


def reached(at, goal):
    """The number of trips at which agreement first gets to the goal, straight lines in between; None if it never does."""
    r = X.S.level(np.array([goal]), np.array(at)[:, None], np.array(TRIPS, float)[:, None])[0]
    return float(r) if np.isfinite(r) else None


def strength(a):
    """One number of trips for the three copies, chosen on the 431 alone: five parts, the step's penalties and the line between the scan types from four, agreement judged on the fifth. The first at which N+P (mean of the copies) agrees as well as N+N' does as it is; four if that isn't enough."""
    from joblib import Parallel, delayed

    import score499 as me

    got = dict(Parallel(n_jobs=a.jobs, batch_size=1)(delayed(me.within)(a.adni, f"{k}{s}") for k in ("NP", "NN") for s in SEEDS))
    path, goal = np.mean([got[f"NP{s}"] for s in SEEDS], 0), float(np.mean([got[f"NN{s}"] for s in SEEDS]))
    t = reached(path, goal)
    keep = {"trips": TRIPS[-1] if t is None else round(t, 2), "enough": t is not None, "agreement on ADNI's 431 people after each number of trips, mean of the copies": dict(zip(map(str, TRIPS), path.tolist())), "two copies of the new network, as they are": goal, "each code": {k: list(v) for k, v in got.items()}}
    (a.o / "strength.json").write_text(json.dumps(keep, indent=1))
    print(f"STRENGTH {keep['trips']} trips, chosen on ADNI alone{'' if keep['enough'] else ': the most there is, not enough'}", flush=True)


def within(A, name):
    os.sched_setaffinity(0, range(os.cpu_count()))
    x, n = X.W.numbers(A / "stage492", name), X.W.N
    part, trips = np.random.default_rng(499).permutation(len(x[0]) - n) % 5, TRIPS if name[:2] == "NP" else (0,)
    far = np.empty((len(trips), 2, 2, len(part)))
    for f in range(5):
        fit, out = np.flatnonzero(part != f), np.flatnonzero(part == f)
        step = learned(x, n + fit)
        for i, t in enumerate(trips):
            far[i][..., out] = M.agreement(after(step, t), n + fit, n + out)[0]
    return name, [float(np.mean([1 - q[v, 0].sum() / q[v, 1].sum() for v in range(2)])) for q in far]


# --- the other scan type's reader -------------------------------------------------------------------------------------


def tried(k, seen, y, penalties, own):
    """For every penalty: the reader's weights, and by how much each fitting person is missed when left out and read from the OTHER scan type's code. k: products between the fitting people's codes of the scan type it learns on; seen: products of
    their other codes with those; own: a person's share in the means that are out of codes and measures. Exact (test499.py leaves people out one by one). Also the smallest denominator."""
    e, u = np.linalg.eigh(k)
    e, to, mixed = np.maximum(e, 0), u.T @ y, seen @ u
    for q in penalties:
        w = 1 / (e + q)
        a, under = u @ (w[:, None] * to), q * (u**2 @ w) - own
        yield a, (y - mixed @ (w[:, None] * to) + ((mixed * u) @ w * q / under)[:, None] * a) / np.reshape(1 - own, (-1, 1)), under.min()


def by_the_other(learn, ask, y, fit, out, own, grid):
    """Learned on one scan type's codes of the fitting people (learn), used on the other scan type's codes of the people left out (ask). As the usual reader: a straight line, then a Gaussian kernel on what the line leaves, the same settings to choose from, each
    measure for itself. New: a setting is judged by the job the reader has, so by how well it reads left-out fitting people from the other scan type. Means are out of learn, ask and y. -> the guesses, the smallest denominator."""
    x, wide = learn[fit], learn.shape[1]
    k, seen, new, size = x @ x.T, ask[fit] @ x.T, ask[out] @ x.T, lambda z: (z**2).sum(1)
    least, a, miss, low = np.full(y.shape[1], np.inf), np.empty(y.shape), np.empty(y.shape), np.inf
    for b, m, under in tried(k, seen, y, grid["ridge"], own):
        e, low = (m**2).sum(0), np.minimum(low, under)
        on = e < least
        least[on], a[:, on], miss[:, on] = e[on], b[:, on], m[:, on]
    rest, guess, curve = y - k @ a, new @ a, np.empty((len(out), y.shape[1]))
    apart = [np.maximum(size(z)[:, None] + size(x) - 2 * q, 0) for z, q in ((x, k), (ask[fit], seen), (ask[out], new))]
    least[:] = np.inf
    for g in grid["gammas"]:
        near, other, far = (np.exp(-g / wide * d) for d in apart)
        for b, m, under in tried(near, other, rest, grid["alphas"], 0.0):
            e, low = ((miss - rest + m) ** 2).sum(0), np.minimum(low, under)   # rest - m: what the kernel adds for a person left out
            on = e < least
            least[on], curve[:, on] = e[on], far @ b[:, on]
    if not np.isfinite(least).all() or not low > 0:
        stop(f"the other scan type's reader: errors not finite, or a denominator of {low:.1e}")
    return guess + curve, low


def in_adni(A, name, t):
    """One join after t trips in ADNI's 272 people, as stage 492 read it (score492.piece: its folds, its step in each of them, its measures), with the new reader. -> agreement and reading in every draw of people."""
    import bias304 as F
    import score260

    os.sched_setaffinity(0, range(os.cpu_count()))
    p, grid = X.W.Q.people_of(A / "stage492", "all"), score260.GRIDS["wide"]
    m, w = (p.y - p.y.mean(0)) / p.y.std(0), F.weights(int(p.held.sum()), p.seed)
    train, new, at = np.flatnonzero(~p.held), np.flatnonzero(p.held), np.cumsum(p.held) - 1
    z, far, pred = [M.scaled(x[p.rows], train) for x in X.W.numbers(A / "stage492", name)], np.empty((2, 2, len(new))), np.zeros((2, *m.shape))
    for fit, out in p.folds:
        a, b = np.intersect1d(new, fit), np.intersect1d(new, out)
        c = M.Step(z, train, a).change("trip", t) if t else z
        far[..., at[b]] = M.agreement(c, a, b)[0]
        c = [M.scaled(x, fit) for x in c]
        for v in range(2):
            pred[v][b] = m[fit].mean(0) + by_the_other(c[v], c[1 - v], m[fit] - m[fit].mean(0), fit, b, np.full(len(fit), 1 / len(fit)), grid)[0]
    read = [(1 - F.unread(w, m[p.held], q[p.held])) @ X.S.weights_of()["read"][:253] for q in pred]
    return {"agree": np.mean([1 - (w @ far[v, 0]) / (w @ far[v, 1]) for v in range(2)], 0), OTHER: np.mean(read, 0)}


def gate_on_adni(a):
    """Gate 2: on ADNI's 272 people the new reader has to say again what stage 492's said: N+P reads more than N+N' at the same agreement, SEEN. Nothing of the four studies is opened before."""
    from joblib import Parallel, delayed

    import score499 as me

    todo = [(f"NP{s}", t) for t in TRIPS for s in SEEDS] + [(f"NN{s}", 0) for s in SEEDS]
    got = dict(zip(todo, Parallel(n_jobs=a.jobs, batch_size=1)(delayed(me.in_adni)(a.adni, *q) for q in todo)))
    was = json.loads((a.adni / "stage492/answer.json").read_text())["values"]
    far = max(abs(float(x["agree"][0]) - was[f"{n}|{t}"]["agree"]) for (n, t), x in got.items())
    if not far <= X.NEAR:
        stop(f"these are not the codes and people of stage 492, part A: agreement is {far:.1e} away")
    pairs = [([got[f"NP{s}", t] for t in TRIPS], [got[f"NN{s}", 0]]) for s in SEEDS]
    d = [X.level(*q, OTHER) for q in pairs]
    d, flat = None if any(v is None for v in d) else V.over(d), V.over([i[0][OTHER] - j[0][OTHER] for i, j in pairs])
    word, show = X.seen(d), lambda d: "does not get there" if d is None else f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] ({', '.join(f'{c:+.3f}' for c in d[3])})"
    said = f"the new reader of the other scan type on ADNI's {int(X.W.Q.people_of(a.adni / 'stage492', 'all').held.sum())} people, N+P minus N+N' at the same agreement: {word}, {show(d)}; as they are {show(flat)}"
    (a.o / "gate.json").write_text(json.dumps({"word": word, "same agreement": d, "as they are": flat, "agreement, distance to stage 492": far, "said": said, "values": {f"{n}|{t}": {k: float(v[0]) for k, v in x.items()} for (n, t), x in got.items()}}, indent=1))
    if word != "SEEN":
        stop(f"GATE ON ADNI: {said}. Stage 492's reader said SEEN. Nothing of the four studies was opened")
    print(f"GATE ON ADNI PASSED: {said}", flush=True)


# --- scoring the four studies -----------------------------------------------------------------------------------------


def scored(p, x):
    """One code of the new people, x: [T1's, FLAIR's] numbers. Part B's reading and agreement (other492.piece), in every draw of people, and beside them the other scan type's reader, both ways."""
    import read384 as Q
    import score260

    grid, wide = score260.GRIDS["wide"], x[0].shape[1]
    y, pred, far, checks = np.zeros(p.y.shape), np.zeros((3, *p.y.shape)), np.empty((2, 2, len(p.study))), [np.inf, 0.0]
    for fit, out in p.folds:
        t = S.without(p.base, p.y, fit)
        t = t / t[fit].std(0)
        y[out] = t[out]
        made = [K.product(p, v, fit, False) for v in x]
        kern = R.ready(Q.kernel_of(made[0][0] + made[1][0], 2 * wide, fit, out, grid), p, fit, max(q[1] for q in made))
        pred[0][out], low = R.two_steps(kern, t[fit], grid["ridge"])[0], [kern.low]
        z = [S.without(p.where, v, fit) for v in x]
        z = [v / (v[fit].std(0) + 1e-12) for v in z]
        for v in range(2):
            far[v][:, out] = B.crossed(z[1 - v], z[v], p.where, fit, out)
        z = [S.without(p.where, v, fit) for v in z]   # last of all, as in the usual reader (score463.product)
        for v in range(2):
            pred[1 + v][out], under = by_the_other(z[v], z[1 - v], t[fit], fit, out, R.own_share(p, fit), grid)
            low.append(under)
        checks = [float(np.min([checks[0], *low])), float(np.maximum(checks[1], kern.left))]
    if not checks[0] > 0 or not checks[1] < B.LEFT:
        stop(f"smallest denominator {checks[0]:.1e}, largest study mean left {checks[1]:.1e}")
    r, groups, keep = [1 - S.share(p, y, q) for q in pred], S.weights(p), {}
    for k, w in groups.items():
        keep |= {f"read|{k}": r[0] @ w, f"other|{k}": (r[1] + r[2]) @ w / 2}
    keep |= {"T1 to FLAIR": r[1] @ groups[MAIN], "FLAIR to T1": r[2] @ groups[MAIN]}
    told = lambda w: np.mean([1 - (w @ far[v, 0]) / (w @ far[v, 1]) for v in range(2)], 0)
    keep["agree"] = told(p.weight)
    for j in np.unique(p.study):
        q = [(1 - S.share(p, y, v, j)) @ groups[MAIN] for v in pred]
        keep |= {f"read|{S.STUDIES[j]}": q[0], f"other|{S.STUDIES[j]}": (q[1] + q[2]) / 2, f"agree|{S.STUDIES[j]}": told(p.weight * (p.study == j))}
    return keep


def piece(O, A, name):
    path = O / f"local/pieces/{name}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    (code, how), p = name.split("_"), S.People(A / "stage492b")
    if how == "0":
        x = X.W.numbers(A / "stage492b", code)
    else:
        x, n = both(A, code)
        t = json.loads((O / "strength.json").read_text())["trips"] if how.startswith("fixed") else float(how)
        x = [v[n:] for v in after(learned(x, np.arange(X.W.N, n)), t)]
    if how.endswith("other"):
        x = [v[B.exchanged(p.study)] for v in x]
    keep = scored(p, x)
    if not all(np.isfinite(v).all() for v in keep.values()):
        stop(f"{name} is not finite")
    np.savez(path.with_name(f".{path.name}"), met=K.draws_met(p), **keep)
    os.replace(path.with_name(f".{path.name}"), path)
    print("PIECE", name, flush=True)


def pieces(a):
    from joblib import Parallel, delayed

    import score499 as me

    (a.o / "local/pieces").mkdir(parents=True, exist_ok=True)
    Parallel(n_jobs=a.jobs, batch_size=1)(delayed(me.piece)(a.o, a.adni, n) for n in TODO)
    print("PIECES", len(TODO), flush=True)


# --- the comparisons --------------------------------------------------------------------------------------------------


def keeps(d):
    """Does the finished system agree about as well as two copies of the new network?"""
    return "KEEPS THE AGREEMENT" if d[1] > KEEPS else "LOSES AGREEMENT" if d[2] < KEEPS else "CAN'T TELL"


def gate(O, A, p, raw):
    """Gates 3 and 4: part B's numbers come back in every draw, and exchanged people read about nothing."""
    far, groups = {}, S.weights(p)
    for n in [f"NP{s}" for s in SEEDS] + ASIS:
        with np.load(A / f"stage492b/local/parts/{n}.npz") as d:
            if str(d["met"]) != K.draws_met(p):
                stop(f"{n}: part B met other people, folds, draws or volumes")
            x, old = raw[f"{n}_0"], {"agree": d["agree"]} | {f"read|{k}": d["side"] @ w for k, w in groups.items()} | {f"read|{S.STUDIES[j]}": d[f"study{j}"] @ groups[MAIN] for j in np.unique(p.study)}
        far[n] = max(float(np.abs(x[k] - v).max()) for k, v in old.items())
    if not max(far.values()) <= X.NEAR:
        stop(f"part B's numbers come out differently: {far}")
    mixed = {k: float(raw["NP42_fixed.other"][k][0]) for k in (READ, OTHER)}
    if not all(B.MIXED[0] <= x <= B.MIXED[1] for x in mixed.values()):
        stop(f"exchanged people do not read about 0: {mixed}")
    return far, mixed


def compared(raw):
    """The two comparisons at the same agreement, the finished system against each code, and the words."""
    keys = [k for k in raw["NP42_0"] if k.startswith(("read|", "other|"))]
    path = {s: [raw[f"NP{s}_{t}"] for t in TRIPS] for s in SEEDS}
    of = lambda k, s: raw["E0_0" if k == "E" else f"NP{s}_fixed" if k == "F" else f"{k}{s}_0"]   # F: the finished system

    def same(k):
        if any((path[s][0]["agree"] >= of(k, s)["agree"]).mean() > .01 for s in SEEDS):
            stop(f"N+P agrees as well as {k} without the step: the rules expect the other way round")
        d = {q: [X.level(path[s], [of(k, s)], q) for s in SEEDS] for q in keys}
        return None if any(v is None for v in d[READ]) else {q: V.over(v) for q, v in d.items()} | {"trips needed": [X.needed(path[s], [of(k, s)])[0] for s in SEEDS]}

    at = {k: same(k) for k in ("NN", "N")}
    minus = lambda i, j: {q: V.over([of(i, s)[q] - of(j, s)[q] for s in SEEDS]) for q in raw["NP42_0"]}
    flat = {k: minus("NP", k) for k in ("NN", "N")}
    fixed = {k: minus("F", k) for k in ("NN", "N", "NP", "P", "U", "E")}
    halves = {k: (X.word(d and d[READ]), X.seen(d and d[OTHER])) for k, d in (("1", at["NN"]), ("2", at["N"]), ("3", fixed["NN"]))}
    words = {k: X.both(*h) for k, h in halves.items()} | {"3, agreement": keeps(fixed["NN"]["agree"])}
    words["what follows"] = follows(words)
    level = {k: {q: V.over([of(k, s)[q] for s in SEEDS]) for q in raw["NP42_0"]} for k in ("F", "NP", "N", "NN", "P", "U", "E")}
    return at, flat, fixed, halves, words, level


def follows(w):
    if w["1"] == "ADDS":
        return "THE PARCELS ADD SHARED DETAIL IN FOUR OTHER STUDIES TOO" + (", AND ONE FIXED STEP IS ENOUGH" if (w["3"], w["3, agreement"]) == ("ADDS", "KEEPS THE AGREEMENT") else "")
    return "NOT SHOWN IN FOUR OTHER STUDIES" if w["1"] == "NOTHING TO ADD" else "CAN'T TELL"


TOLD = {"F": "N+P after the fixed step (the finished system)", "NP": "N+P as it is", "N": "new network, its answers (N)", "NN": "new network, two copies (N+N')", "P": "16 regions, 1 mm (P)", "U": "usual network (U)", "E": "the numbers the new network is asked for, by formula (E)"}


def answer(a):
    O, A, p = a.o, a.adni, S.People(a.adni / "stage492b")
    raw = {}
    for n in TODO:
        with np.load(O / f"local/pieces/{n}.npz") as d:
            raw[n] = {k: d[k] for k in d.files}
        if str(raw[n].pop("met")) != K.draws_met(p):
            stop(f"{n} met other people, folds, draws or volumes")
    far, mixed = gate(O, A, p, raw)
    at, flat, fixed, halves, words, level = compared(raw)
    chosen = json.loads((O / "strength.json").read_text())
    g = lambda d: "does not get there" if d is None else f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] ({', '.join(f'{c:+.3f}' for c in d[3])})"
    v = lambda d: f"{d[0]:.3f} ({', '.join(f'{c:.3f}' for c in d[3])})"
    said = lambda q, d: f"{words[q]}. Usual reader: {halves[q][0]}, {g(d and d[READ])}. The other scan type's reader: {halves[q][1]}, {g(d and d[OTHER])}"
    need = lambda d: "" if d is None else "; trips needed " + ", ".join(f"{t:.2f}" for t in d["trips needed"])
    lines = [words["what follows"],
             f"1. main, N+P minus N+N' at the same agreement: {said('1', at['NN'])}{need(at['NN'])}",
             f"2. N+P minus N at the same agreement: {said('2', at['N'])}{need(at['N'])}",
             f"3. the finished system, {chosen['trips']} trips for every copy, chosen on ADNI alone: {words['3, agreement']}, N+N' {g(fixed['NN']['agree'])}; reading against N+N': {said('3', fixed['NN'])}",
             "", "code | agreement | reading | the other scan type's reader | T1 to FLAIR | FLAIR to T1"]
    lines += [f"{TOLD[k]} | " + " | ".join(v(d[q]) for q in ("agree", READ, OTHER, "T1 to FLAIR", "FLAIR to T1")) for k, d in level.items()]
    lines += ["", *(f"the finished system minus {TOLD[k]}: agreement {g(d['agree'])}; reading {g(d[READ])}; the other scan type's reader {g(d[OTHER])}" for k, d in fixed.items())]
    lines += ["", *(f"as they are, N+P minus {TOLD[k]}: agreement {g(d['agree'])}; reading {g(d[READ])}; the other scan type's reader {g(d[OTHER])}" for k, d in flat.items())]
    lines += ["", "N+P after the step: trips, agreement, reading, the other scan type's reader (mean of the copies)", "; ".join(f"{t} " + " ".join(f"{np.mean([raw[f'NP{s}_{t}'][q][0] for s in SEEDS]):.3f}" for q in ("agree", READ, OTHER)) for t in TRIPS)]
    lines += ["", "in ADNI's 431 people, where the fixed step was chosen: " + "; ".join(f"{t} {x:.3f}" for t, x in chosen["agreement on ADNI's 431 people after each number of trips, mean of the copies"].items()) + f"; N+N' {chosen['two copies of the new network, as they are']:.3f}"]
    for title, d in (("1, at the same agreement", at["NN"]), ("3, the finished system minus N+N'", fixed["NN"])):
        lines += ["", title] + ([] if d is None else [f"{k}: {g(x)}" for k, x in d.items() if k != "trips needed"])
    lines += ["", f"gate 2, {json.loads((O / 'gate.json').read_text())['said']}", f"people {len(p.study)}, volumes {len(p.names)}; part B's numbers come back within {max(far.values()):.1e}; exchanged people read " + ", ".join(f"{x:+.3f}" for x in mixed.values())]
    X.W.write(O, "answer", lines, {"words": words, "halves": halves, "same agreement": at, "as they are": flat, "finished": fixed, "levels": level, "trips": chosen["trips"],
                                   "values": {n: {k: float(x[k][0]) for k in ("agree", READ, OTHER)} for n, x in raw.items()}, "part B comes back within": far, "exchanged people": mixed, "people": len(p.study), "volumes": len(p.names)})
    print("ANSWER DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("gate", "strength", "pieces", "answer"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    X.W.K.free()
    {"gate": gate_on_adni, "strength": strength, "pieces": pieces, "answer": answer}[a.what](a)
