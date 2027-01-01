"""Stage 487 (RULES.md): three copies of stage 481's network with their answers as the code (stage 486), against three copies of the usual and of the hand-made network. Processor only; files with one row a person stay on the cluster.
  python score487.py codes O/s1 --adni A --seed 1        one new copy: gate 2, and the numbers of its four codes
  python score487.py trips | count | protocol  O/s1 --adni A [--jobs J]
  python score487.py answer O --adni A                   all three copies"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

import check476 as W
import pull481 as U
import score481 as S
import score486 as M

SEEDS, STEP = (42, 1, 2), W.STEP
RUN = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}"
CODES = {"new": ("stage487", "aimalign481_"), "detail": ("stage418p", "aimlocal418_small256w0_"), "plain": ("stage333", "")}
WORDS = {"said": "new network, its answers", "new": "new network, its code", "detail": "LD, hand-made fine detail", "plain": "usual contrastive"}
BEFORE = {("plain", 1): (.2648, .6110), ("plain", 2): (.2646, .6056), ("detail", 1): (.3195, .3449), ("detail", 2): (.3190, .3479)}   # reading, agreement (stage 478's saved answer)
NEAR = .005
TODO = [(n, t) for n in WORDS for t in (S.TRIPS if n != "plain" else (0,))]


# --- one copy ---------------------------------------------------------------------------------------------------------


def layer_of(path):
    """The one answer layer of a finished network."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    two = [[state["small"][f"say.{v}.{k}"].double().numpy() for k in ("weight", "bias")] for v in range(2)]
    if state["step"] != STEP or not all(np.array_equal(*q) for q in zip(*two)):
        W.stop("not the last step, or the two answer layers are not one")
    return two[0]


def codes(a):
    O, A, seed = a.o, a.adni, a.seed
    if seed not in SEEDS[1:]:
        W.stop(f"seed {seed} is not a new copy")
    _, ids, _ = W.start(O, A)
    got = {}
    for n, (folder, tag) in CODES.items():
        code, who = W.Q.code_file(A / folder / "exports" / f"{RUN.format(tag, seed)}_step{STEP:05d}.npz")
        if not np.array_equal(np.concatenate(who), ids) or len(who[0]) != W.N or code.shape[2] != 512 or not np.isfinite(code).all():
            W.stop(f"{n}: codes of other people, another size, or not finite")
        got[n] = [c.astype(np.float64) for c in code]
    weight, bias = layer_of(A / f"runs/{RUN.format(CODES['new'][1], seed)}/model_{STEP:05d}.pt")
    wanted = U.unturned(W.numbers(A / "stage481", "asked"))
    if wanted[0].shape != (len(ids), len(weight)):
        W.stop(f"{len(weight)} answers for {wanted[0].shape} asked numbers")
    few, far, note = lambda n: np.linspace(0, n - 1, min(128, n)).astype(int), 0.0, {}   # run476.py's people
    printed = json.loads((O.parent / f"curves/B{seed}.json").read_text())
    if printed["seed"] != seed:
        W.stop("another copy's log")
    for name, rows in (("training people", few(len(who[0]))), ("other people", len(who[0]) + few(len(who[1])))):
        line = [x for x in printed["second task on unmoved scans"] if x.startswith(f"step {STEP}, {len(rows)} {name}:")]
        if len(line) != 1:
            W.stop(f"the training printed {len(line)} lines for {name}")
        then, now = [float(q) for q in re.search(r"T1 ([\d.]+) FLAIR ([\d.]+)", line[0]).groups()], M.missed(got["new"], weight, bias, wanted, rows)
        note[name] = {"printed by the training": then, "from the saved codes": now}
        far = max(far, *np.abs(np.subtract(then, now)))
    if not far <= NEAR:
        W.stop(f"the answers are not those of the training: {note}")
    made, share = M.parts(got["new"], W.N, weight, bias)
    got["said"] = made["said"]
    for n, x in got.items():
        if not all(np.isfinite(q).all() for q in x):
            W.stop(f"{n} is not finite")
        np.savez(O / f"local/set_{n}.npz", t1=x[0], flair=x[1])
    (O / "local/trips").mkdir(exist_ok=True)
    (O / "made.json").write_text(json.dumps({"seed": seed, "gate 2": note, "largest distance": float(far), "answers": len(weight), M.SHARE: share}, indent=1))
    print(f"CODES of seed {seed}, gate 2 holds, {far:.4f} apart", flush=True)


def one(O, what, name, t):
    W.count_one(O, name) if what == "count" else S.trip_one(O, name, t)


def spread(a, what, todo):
    from joblib import Parallel, delayed

    import score487 as me

    Parallel(n_jobs=a.jobs)(delayed(me.one)(a.o, what, *q) for q in todo)
    print(what.upper(), len(todo), flush=True)


# --- three copies -----------------------------------------------------------------------------------------------------


def over(x):
    """x (copies, 1 + draws) -> [mean, low, high, each copy]: copies are drawn again beside the people (stage 406's seed)."""
    x = np.asarray(x)
    n, draws = len(x), x.shape[1] - 1
    pick = np.random.default_rng([406, n]).integers(0, n, (draws, n))
    again = x[pick, np.arange(1, draws + 1)[:, None]].mean(1)
    return [float(x[:, 0].mean()), *(float(q) for q in np.percentile(again, (2.5, 97.5))), x[:, 0].tolist()]


def beside(said, path, k="read"):
    """One copy, every draw: the answers minus another code after as much of the step as brings it to the answers' agreement. None if it doesn't get there."""
    r = S.level(said["agree"], np.stack([x["agree"] for x in path]), np.stack([x[k] for x in path]))
    if not np.isfinite(r[0]) or np.isfinite(r).mean() < .99:
        return None
    return np.where(np.isfinite(r), said[k] - r, np.nanmax(said[k] - r))   # at most 1 draw in 100 does not get there


def agrees(d):
    return "KEPT" if d[1] > -.03 else "LOWER" if d[0] <= -.03 and d[2] < 0 and max(d[3]) < 0 else "CAN'T TELL"


def more(d):
    if d[0] >= .015 and d[1] > 0 and min(d[3]) > 0:
        return "READS MORE"
    return "NOT MORE" if d[0] < .015 and d[2] < .03 else "CAN'T TELL"


def against(d):
    if d is None:
        return "OUT OF REACH"
    if d[0] >= .015 and d[1] > 0 and min(d[3]) > 0:
        return "BETTER"
    if d[0] < -.005 and d[2] < 0 and max(d[3]) < 0:
        return "WORSE"
    return "NO WORSE" if d[0] >= -.005 and d[1] > -.015 else "CAN'T TELL"


def alone(agree, read):
    """The two new copies by themselves (rules, question 1)."""
    return all(a >= -.03 and r >= .015 for a, r in zip(agree[3][1:], read[3][1:]))


def follows(a, b, new, two):
    if a == "LOWER" or b == "NOT MORE":
        return "IT DOES NOT HOLD"
    if (a, b, new) != ("KEPT", "READS MORE", True):
        return "CAN'T TELL YET"
    return "IT HOLDS, USE IT IN PLACE OF THE HAND-MADE TASK" if two in ("BETTER", "NO WORSE") else "IT HOLDS, THE HAND-MADE TASK IS NOT REPLACED"


def joined(one, two):
    """Two tables of how well the protocol is told, of different sets of numbers."""
    return {k: {"sets": v["sets"] | two[k]["sets"]} for k, v in one.items()}


def answer(a):
    O, A = a.o, a.adni
    where = {42: A / "stage486", 1: O / "s1", 2: O / "s2"}
    x = {s: {(n, t): S.load(where[s], n, t) for n, t in TODO} for s in SEEDS}
    counts, told = {}, {}
    for s in SEEDS:
        for n in WORDS:
            with np.load(where[s] / f"local/count_{n}.npz") as d:
                counts[n, s] = float(d["count"][0])
        told[s] = W.scanner_of(where[s])
    if told[42]:   # stage 486 read its own sets; the rest of seed 42 was read in stage 481
        told[42] = joined(json.loads((A / "stage481/net.json").read_text())["protocol"], told[42])
    first = json.loads((A / "stage486/answer.json").read_text())["values"]
    far = {"seed 42 (stage 486)": max(abs(float(x[42][n, t][k][0]) - first[f"{n}|{t}"][k]) for n, t in TODO for k in ("agree", "read")),
           "usual and LD, copies 1 and 2": max(max(abs(x[s][n, 0]["read"][0] - r), abs(x[s][n, 0]["agree"][0] - g)) for (n, s), (r, g) in BEFORE.items())}
    far = {k: float(v) for k, v in far.items()}
    if far["seed 42 (stage 486)"] > 1e-6 or (far["usual and LD, copies 1 and 2"] > .002 and not os.environ.get("S476_TRIAL")):
        W.stop(f"what was scored before comes out differently: {far}")
    keys = ("agree", *S.PARTS)
    said = [x[s]["said", 0] for s in SEEDS]
    d1 = {k: over([q[k] - x[s]["plain", 0][k] for q, s in zip(said, SEEDS)]) for k in keys}
    level = {}
    for n in ("detail", "new"):
        d = {k: [beside(q, [x[s][n, t] for t in S.TRIPS], k) for q, s in zip(said, SEEDS)] for k in S.PARTS}
        level[n] = None if any(v is None for v in d["read"]) else {k: over(v) for k, v in d.items()}
    asis = {n: {k: over([q[k] - x[s][n, 0][k] for q, s in zip(said, SEEDS)]) for k in keys} for n in ("detail", "new")}
    words = {"1a": agrees(d1["agree"]), "1b": more(d1["read"]), "both new copies by themselves": alone(d1["agree"], d1["read"]), "2": against(level["detail"] and level["detail"]["read"]), "3": against(level["new"] and level["new"]["read"])}
    words["what follows"] = follows(words["1a"], words["1b"], words["both new copies by themselves"], words["2"])
    g = lambda d: f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] ({', '.join(f'{c:+.3f}' for c in d[3])})"
    m = lambda f: (lambda v: f"{np.mean(v):.3f} ({', '.join(f'{q:.3f}' for q in v)})")([f(s) for s in SEEDS])
    p = lambda n, h: "-" if any(told[s] is None for s in SEEDS) else f"{np.mean([told[s][f'{h.lower()}_protocol']['sets'][n][h] for s in SEEDS]):.2f}"
    lines = [words["what follows"], f"1a. agreement, answers minus usual: {words['1a']}, {g(d1['agree'])}", f"1b. reading, answers minus usual: {words['1b']}, {g(d1['read'])}", f"both new copies by themselves: {'yes' if words['both new copies by themselves'] else 'no'}",
             f"2. reading, answers minus LD after the step, at the answers' agreement: {words['2']}" + (f", {g(level['detail']['read'])}" if level["detail"] else ""), f"3. reading, answers minus the same network's code after the step, at the answers' agreement: {words['3']}" + (f", {g(level['new']['read'])}" if level["new"] else ""),
             "", "mean of the three copies (seeds 42, 1, 2)", "network | agreement | number by number | 64 directions | reading, both scans | T1 | FLAIR | own parts | faintest third | reader swapped T1 to FLAIR, FLAIR to T1 | count | protocol told from T1, FLAIR"]
    for n, name in WORDS.items():
        v = lambda k, n=n: (lambda s: float(np.ravel(x[s][n, 0][k])[0]))
        lines += [f"{name} | {m(v('agree'))} | {m(v('alike'))} | {np.mean([v('agree 64')(s) for s in SEEDS]):.3f} | {m(v('read'))} | {np.mean([v('T1')(s) for s in SEEDS]):.3f} | {np.mean([v('FLAIR')(s) for s in SEEDS]):.3f} | {np.mean([v('own')(s) for s in SEEDS]):.3f} | {np.mean([v('faint')(s) for s in SEEDS]):.3f} | "
                  f"{np.mean([v('swap|T1 to FLAIR')(s) for s in SEEDS]):.3f}, {np.mean([v('swap|FLAIR to T1')(s) for s in SEEDS]):.3f} | {np.mean([counts[n, s] for s in SEEDS]):.1f} | {p(n, 'T1')}, {p(n, 'FLAIR')}"]
    lines += ["", "answers minus usual: " + "; ".join(f"{k} {g(d1[k])}" for k in S.PARTS[1:])]
    for n in ("detail", "new"):
        lines += [f"answers minus {WORDS[n]}, both as they are: " + "; ".join(f"{k} {g(v)}" for k, v in asis[n].items())]
        if level[n]:
            lines += [f"answers minus {WORDS[n]} after the step, at the answers' agreement: " + "; ".join(f"{k} {g(v)}" for k, v in level[n].items())]
    lines += ["", "gate 2: " + "; ".join(f"seed {s} {json.loads((O / f's{s}/made.json').read_text())['largest distance']:.4f} apart" for s in SEEDS[1:]), "gate 3: " + json.dumps(far)]
    values = {f"{s}|{n}|{t}": {k: float(np.ravel(v)[0]) for k, v in q.items()} for s in SEEDS for (n, t), q in x[s].items()}
    W.write(O, "answer", lines, {"words": words, "1": d1, "at the answers' agreement": level, "as they are": asis, "values": values, "count": {f"{n}|{s}": v for (n, s), v in counts.items()}, "protocol": {str(s): q for s, q in told.items()}, "gate 3": far})
    print("ANSWER DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("codes", "trips", "count", "protocol", "answer"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    W.K.free()
    todo = {"count": [(n, 0) for n in WORDS], "trips": sorted(TODO, key=lambda q: -q[1])}
    {"codes": codes, "protocol": W.protocol, "answer": answer}[a.what](a) if a.what not in todo else spread(a, a.what, todo[a.what])
