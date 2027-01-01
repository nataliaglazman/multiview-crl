"""Stage 486 (RULES.md), part 1: the new network's own answers as its code. No training; processor only; files with one row a person stay in O on the cluster.
  python score486.py codes | count | trips | protocol | answer  O --adni A [--jobs J]"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

import check476 as W
import layers409 as L
import pull481 as U
import score481 as S

MADE = {"said": "answers", "flat": "answers, every one equally loud", "rest": "remainder, what the answers ignore", "any": "any 292 mixtures of the code"}
USED = {"new": "new network's code (481)", "asked": "the numbers asked for, no network", "old": "agnostic network (476)", "detail": "LD, fine detail", "plain": "usual contrastive (333)"}
S.SWAPPED = (*S.SWAPPED, "said")
EPS, MOVE, NEAR, SHARE = 1e-6, .03, .005, "remainder's share of the variance, T1 and FLAIR"
times = lambda n: S.TRIPS if n in ("said", "new", "old", "detail", "plain") else (0,)


# --- the answers ------------------------------------------------------------------------------------------------------


def trainers(x, rows):
    """local415.standard: scaled as the training scales a code, over these people."""
    return (x - x[rows].mean(0)) / (x[rows].std(0, ddof=1) + EPS)


def network(A):
    """The finished codes of everybody (T1's, FLAIR's), the ids of the three groups, and the one answer layer."""
    import torch

    run = W.RUN.format("aimalign481_")
    code, who = W.Q.code_file(A / f"stage481/exports/{run}_step{W.STEP:05d}.npz")
    state = torch.load(A / f"runs/{run}/model_{W.STEP:05d}.pt", map_location="cpu", weights_only=True)
    layers = [[state["small"][f"say.{v}.{k}"].double().numpy() for k in ("weight", "bias")] for v in range(2)]
    if state["step"] != W.STEP or not all(np.array_equal(*q) for q in zip(*layers)):
        W.stop("not the last step, or the two answer layers are not one")
    return code.astype(np.float64), who, *layers[0]


def answers(z, weight, bias):
    return [x @ weight.T + bias for x in z]


def missed(code, weight, bias, wanted, rows):
    """The task's error in these people, as the training prints it: 1 = no better than their mean."""
    out = []
    for c, y in zip(code, wanted):
        said = answers([trainers(c[rows], slice(None))], weight, bias)[0]
        out.append(float(((said - y[rows]) ** 2).mean() / y[rows].var(0, ddof=1).mean()))
    return out


def parts(code, n, weight, bias):
    """Every set of numbers of part 1, (T1's, FLAIR's) for everybody, and the remainder's share of the code's variance."""
    z = [trainers(c, slice(0, n)) for c in code]
    k = len(weight)
    _, s, vt = np.linalg.svd(weight)
    if s[-1] < 1e-3 * s[0]:
        W.stop("the answer layer ignores more directions than it has to")
    said, mix = answers(z, weight, bias), np.linalg.qr(np.random.default_rng(486).standard_normal((weight.shape[1], k)))[0]
    left = [x @ vt[k:].T for x in z]
    share = [float(r[:n].var(0).sum() / x[:n].var(0).sum()) for r, x in zip(left, z)]
    return {"said": L.turned(said), "flat": said, "rest": L.turned(left), "any": [x @ mix for x in z]}, share


def codes(a):
    O, A = a.o, a.adni
    _, ids, _ = W.start(O, A)
    code, who, weight, bias = network(A)
    if not np.array_equal(np.concatenate(who), ids) or len(who[0]) != W.N or not np.isfinite(code).all():
        W.stop("codes of other people, or not finite")
    wanted = U.unturned(W.numbers(A / "stage481", "asked"))
    if wanted[0].shape != (len(ids), len(weight)):
        W.stop(f"{len(weight)} answers for {wanted[0].shape} asked numbers")
    few = lambda n: np.linspace(0, n - 1, min(128, n)).astype(int)   # run476.py's people
    printed = json.loads((A / "stage481/curves/B42.json").read_text())["second task on unmoved scans"]
    far, note = 0.0, {}
    for name, rows in (("training people", few(len(who[0]))), ("other people", len(who[0]) + few(len(who[1])))):
        line = [x for x in printed if x.startswith(f"step {W.STEP}, {len(rows)} {name}:")]
        if len(line) != 1:
            W.stop(f"the training printed {len(line)} lines for {name}")
        then = [float(q) for q in re.search(r"T1 ([\d.]+) FLAIR ([\d.]+)", line[0]).groups()]
        now = missed(code, weight, bias, wanted, rows)
        note[name] = {"printed by the training": then, "from the saved codes": now}
        far = max(far, *np.abs(np.subtract(then, now)))
    if not far <= NEAR:
        W.stop(f"the answers are not those of the training: {note}")
    made, share = parts(code, W.N, weight, bias)
    p = W.Q.people_of(O, "all")
    rows = p.rows[p.held]
    direct = {n: float(np.mean(W.P.alike(x[0][rows], x[1][rows]))) for n, x in {"new": list(code), **made}.items()}
    for n, x in made.items():
        if not all(np.isfinite(q).all() for q in x):
            W.stop(f"{n} is not finite")
        np.savez(O / f"local/set_{n}.npz", t1=x[0], flair=x[1])
    (O / "local/trips").mkdir(exist_ok=True)
    for n in USED:   # stage 481's finished pieces, only read
        for f in [f"trips/{n}_{t}.npz" for t in times(n)] + [f"count_{n}.npz"]:
            link = O / "local" / f
            if not link.exists():
                link.symlink_to((A / "stage481/local" / f).resolve(strict=True))
    (O / "made.json").write_text(json.dumps({"gate 1, error": note, "largest distance": float(far), "answers": len(weight), "remainder": code.shape[2] - len(weight), SHARE: share, "mean correlation number by number": direct}, indent=1))
    print("CODES", *made, f"gate 1 holds, {far:.4f} apart", flush=True)


# --- scoring ----------------------------------------------------------------------------------------------------------


def one(O, what, name, t):
    W.count_one(O, name) if what == "count" else S.trip_one(O, name, t)


def spread(a, what, todo):
    from joblib import Parallel, delayed

    import score486 as me

    Parallel(n_jobs=a.jobs)(delayed(me.one)(a.o, what, *q) for q in todo)
    print(what.upper(), len(todo), flush=True)


# --- the words --------------------------------------------------------------------------------------------------------


def moves(d):
    if d[0] >= MOVE and d[1] > 0:
        return "RAISES IT"
    if d[0] <= -MOVE and d[2] < 0:
        return "LOWERS IT"
    return "ABOUT THE SAME" if -MOVE < d[1] and d[2] < MOVE else "CAN'T TELL"


def follows(one, agreement, reading, three):
    if one == "RAISES IT" and three in ("BETTER", "NO WORSE"):
        return "USE THE ANSWERS" if (agreement, reading) == ("KEPT", "READS MORE") else "HELPS, NOT ENOUGH"
    if one in ("ABOUT THE SAME", "LOWERS IT") or three in ("WORSE", "NOT ALIGNED"):
        return "KEEP THE STEP AFTER TRAINING"
    return "NO CHOICE FROM ONE COPY"


def answer(a):
    O, A = a.o, a.adni
    x = {(n, t): S.load(O, n, t) for n in (*MADE, *USED) for t in times(n)}
    counts = {}
    for n in (*MADE, *USED):
        with np.load(O / f"local/count_{n}.npz") as d:
            counts[n] = float(d["count"][0])
    before = json.loads((A / "stage481/net.json").read_text())
    far = max(max(abs(v - before["values"][k][q]) for q, v in row.items()) for k, row in S.values(x).items() if k in before["values"])
    if not far <= 1e-6 or max(abs(counts[n] - before["count"][n]) for n in USED) > 1e-6:
        W.stop(f"stage 481's pieces give another table, {far:.1e} apart")
    said, new, usual, path = x["said", 0], x["new", 0], x["plain", 0], [x["new", t] for t in S.TRIPS]
    d1 = S.ends(said["agree"] - new["agree"])
    d2 = {k: S.ends(said[k] - usual[k]) for k in ("agree", *S.PARTS)}
    three, d3 = S.compare(said, path)
    rest = {k: S.compare(said, path, k)[1] for k in S.PARTS[1:]}
    words = {"1": moves(d1), "2a": S.kept(d2["agree"]), "2b": S.reads_more(d2["read"]), "3": three}
    words["what follows"] = follows(words["1"], words["2a"], words["2b"], three)
    level, ld = {n: S.at_level(x, n, said["agree"]) for n in ("new", "detail")}, S.over(said, S.at_level(x, "detail", said["agree"]))
    note, told, old = json.loads((O / "made.json").read_text()), W.scanner_of(O), before["protocol"]

    def protocol(n):
        q = told if n in MADE else old
        return "" if q is None or n not in q["t1_protocol"]["sets"] else " | {}, {}".format(*(f"{q[f'{h.lower()}_protocol']['sets'][n][h]:.2f}" for h in ("T1", "FLAIR")))

    lines = [words["what follows"], f"1. agreement of the answers minus the code's: {words['1']}, {S.g3(d1)}", f"2a. agreement against the usual network's: {words['2a']}, {S.g3(d2['agree'])}", f"2b. reading against the usual network's: {words['2b']}, {S.g3(d2['read'])}",
             f"3. against the step after training, at the answers' agreement ({said['agree'][0]:.3f}): {three}" + (f", {S.g3(d3)}" if d3 else ""), "", S.HEAD + " | count | protocol told from T1, FLAIR"]
    lines += [S.line_of((MADE | USED)[n], x[n, 0], f" | {counts[n]:.1f}{protocol(n)}") for n in (*MADE, *USED)]
    lines += ["", "after the step"] + [S.line_of(f"{(MADE | USED)[n]}, {t} trips", x[n, t]) for n in ("said", "new") for t in S.TRIPS[1:]] + [""]
    if d3:
        lines += [f"at the answers' agreement the code after the step reads {level['new']['read'][0]:.3f}, own {level['new']['own'][0]:.3f}, faintest {level['new']['faint'][0]:.3f}", "answers minus the code after the step: " + "; ".join(f"{k} {S.g3(v)}" for k, v in {"read": d3, **rest}.items() if v)]
    if ld:
        lines += [f"at the answers' agreement LD after the step reads {level['detail']['read'][0]:.3f}", "answers minus LD after the step: " + "; ".join(f"{k} {S.g3(v)}" for k, v in ld.items())]
    lines += ["against the usual network: " + "; ".join(f"{k} {S.g3(v)}" for k, v in d2.items()), f"the remainder: {note['remainder']} directions, {100 * np.mean(note[SHARE]):.1f}% of the code's variance",
              "gate 1: " + json.dumps(note["gate 1, error"]), f"gate 2: stage 481's table comes back, {far:.1e} apart"]
    W.write(O, "answer", lines, {"words": words, "1": d1, "2": d2, "3": {"read": d3, **rest}, "against LD after the step": ld, "values": S.values(x), "count": counts, "made": note, "protocol": told, "gate 2": far})
    print("ANSWER DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("codes", "count", "trips", "protocol", "answer"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    W.K.free()
    todo = {"count": [(n, 0) for n in MADE], "trips": [(n, t) for n in MADE for t in times(n)]}
    {"codes": codes, "protocol": W.protocol, "answer": answer}[a.what](a) if a.what not in todo else spread(a, a.what, todo[a.what])
