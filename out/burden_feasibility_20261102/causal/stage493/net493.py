"""Stage 493, part 2 (RULES2.md): the new network on 1 mm scans, its answers as its code, against the usual 1 mm network, the 2 mm network and the numbers asked for. Processor only; files with one row a person stay on the cluster.
  python net493.py codes O/s42 --adni A --seed 42                     gate 2, and the numbers of one copy
  python net493.py trips | count | protocol O/s42 --adni A [--jobs J]
  python net493.py answer O --adni A --seeds 42 [1 2]"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

import check476 as W
import layers409 as L
import pull481 as U
import score481 as S
import score486 as M
import score487 as V

RUN, STEP, FEW, NEAR = "adni_n4_192_codebatch_predict0_{}c512_20k_j3_aeenc5_scanonly_s{}", W.STEP, 64, .005   # FEW: run493.py's people
WORDS = {"said1": "new network's answers, 1 mm", "code1": "new network's code, 1 mm", "plain1": "usual contrastive, 1 mm", "said": "new network's answers, 2 mm", "D": "the numbers asked for at 1 mm, no network"}
TODO = [("said1", t) for t in S.TRIPS] + [("code1", 0), ("plain1", 0)]
KEYS = ("agree", *S.PARTS)
S.SWAPPED = (*S.SWAPPED, "said1", "code1", "plain1")


def codes(a):
    O, A, seed = a.o, a.adni, a.seed
    _, ids, _ = W.start(O, A)
    got = {}
    for n, f in {"code1": A / f"stage493/net/exports/{RUN.format('aimalign493_', seed)}_step{STEP}.npz", "plain1": A / f"stage276/exports/{RUN.format('', seed)}_step20k.npz"}.items():
        code, who = W.Q.code_file(f)
        if not np.array_equal(np.concatenate(who), ids) or len(who[0]) != W.N or code.shape[2] != 512 or not np.isfinite(code).all():
            W.stop(f"{n}: codes of other people, another size, or not finite")
        got[n] = [c.astype(np.float64) for c in code]
    weight, bias = V.layer_of(A / f"runs/{RUN.format('aimalign493_', seed)}/model_{STEP:05d}.pt")
    wanted = U.unturned(W.numbers(A / "stage493", "D"))
    if wanted[0].shape != (len(ids), len(weight)):
        W.stop(f"{len(weight)} answers for {wanted[0].shape} asked numbers")
    printed = json.loads((A / f"stage493/net/curves/s{seed}.json").read_text())
    if printed["seed"] != seed:
        W.stop("another copy's log")
    few, far, note = lambda n: np.linspace(0, n - 1, min(FEW, n)).astype(int), 0.0, {}
    for name, rows in (("training people", few(len(who[0]))), ("other people", len(who[0]) + few(len(who[1])))):
        line = list({x for x in printed["second task on unmoved scans"] if x.startswith(f"step {STEP}, {len(rows)} {name}:")})   # printed on schedule and again at the end: the same line
        if len(line) != 1:
            W.stop(f"the training printed {len(line)} different lines for {name}")
        then, now = [float(q) for q in re.search(r"T1 ([\d.]+) FLAIR ([\d.]+)", line[0]).groups()], M.missed(got["code1"], weight, bias, wanted, rows)
        note[name] = {"printed by the training": then, "from the saved codes": now}
        far = max(far, *np.abs(np.subtract(then, now)))
    if not far <= NEAR:
        W.stop(f"the answers are not those of the training: {note}")
    got["said1"] = L.turned(M.answers([M.trainers(c, slice(0, W.N)) for c in got["code1"]], weight, bias))
    for n, x in got.items():
        if not all(np.isfinite(q).all() for q in x):
            W.stop(f"{n} is not finite")
        np.savez(O / f"local/set_{n}.npz", t1=x[0], flair=x[1])
    (O / "local/trips").mkdir(exist_ok=True)
    (O / "made.json").write_text(json.dumps({"seed": seed, "gate 2": note, "largest distance": float(far), "answers": len(weight), "matched among all, held-out people": printed["curve"][-1]["matched"],
                                             "the same, usual 1 mm network": printed["partner"][-1]["matched"]}, indent=1))
    print(f"CODES of seed {seed}, gate 2 holds, {far:.4f} apart", flush=True)


def one(O, what, name, t):
    W.count_one(O, name) if what == "count" else S.trip_one(O, name, t)


def spread(a, what, todo):
    from joblib import Parallel, delayed

    import net493 as me

    Parallel(n_jobs=a.jobs)(delayed(me.one)(a.o, what, *q) for q in todo)
    print(what.upper(), len(todo), flush=True)


# --- the words --------------------------------------------------------------------------------------------------------


def beside(x, y, k="read"):
    """Every draw of x minus y, the one that agrees less taken along stage 474's step to the other's agreement (part 1's comparison). None if it does not get there."""
    goal = np.maximum(x[0]["agree"], y[0]["agree"])
    r = [S.level(goal, np.stack([q["agree"] for q in z]), np.stack([q[k] for q in z])) for z in (x, y)]
    d = r[0] - r[1]
    return None if not np.isfinite(d[0]) or np.isfinite(d).mean() < .99 else d


def summed(each):
    """One copy: [value, low, high]. More: [mean, low, high, each copy], people and copies drawn again (stage 487). each: the draws of every copy."""
    if any(d is None for d in each):
        return None
    if len(each) == 1:
        return S.ends(each[0][np.isfinite(each[0])])
    return V.over([np.where(np.isfinite(d), d, np.nanmax(d)) for d in each])


def words_of(d):
    """The words of RULES2.md for one copy (three numbers) or three (stage 487's words)."""
    agree, more = (S.kept, S.reads_more) if len(d["1a"]) == 3 else (V.agrees, V.more)
    w = {"1a": agree(d["1a"]), "1b": more(d["1b"]), "2": more(d["2"]) if d["2"] else "CAN'T TELL"}
    if (w["1a"], w["1b"]) == ("KEPT", "READS MORE"):
        w["what follows"] = "IT HOLDS AT 1 MM, " + ("AND 1 MM READS MORE THAN 2 MM: ASK FOR THREE COPIES" if w["2"] == "READS MORE" and len(d["1a"]) == 3 else "AND 1 MM READS MORE THAN 2 MM" if w["2"] == "READS MORE" else "THE 2 MM NETWORK STAYS")
    else:
        w["what follows"] = "IT DOES NOT HOLD AT 1 MM" if w["1a"] == "LOWER" or w["1b"] == "NOT MORE" else "CAN'T TELL"
    return w


def answer(a):
    O, A, seeds = a.o, a.adni, a.seeds
    before = json.loads((A / "stage493/check.json").read_text())["values"]
    x, counts, told, far = {}, {}, {}, {}
    for s in seeds:
        mine, two = O / f"s{s}", A / "stage486" if s == 42 else A / f"stage487/s{s}"
        x[s] = {n: [S.load(mine, n, t) for t in (S.TRIPS if n == "said1" else (0,))] for n in ("said1", "code1", "plain1")} | {"said": [S.load(two, "said", t) for t in S.TRIPS], "D": [S.load(A / "stage493", "D", t) for t in S.TRIPS]}
        for n, at in {"said1": mine, "code1": mine, "plain1": mine, "said": two, "D": A / "stage493"}.items():
            with np.load(at / f"local/count_{n}.npz") as d:
                counts[n, s] = float(d["count"][0])
        told[s] = W.scanner_of(mine)
        if s == 42:
            far = {n: max(abs(float(x[s][n][0][k][0]) - before[f"{n}|0"][k]) for k in ("agree", "read")) for n in ("plain1", "said", "D")}
    if 42 in seeds and max(far.values()) > .002:
        W.stop(f"what was scored before comes out differently: {far}")
    minus = lambda n, m, k: summed([x[s][n][0][k] - x[s][m][0][k] for s in seeds])
    level = {f"{n} against {m}": {k: summed([beside(x[s][n], x[s][m], k) for s in seeds]) for k in S.PARTS} for n, m in (("said1", "said"), ("said1", "D"))}
    asis = {f"{n} against {m}": {k: minus(n, m, k) for k in KEYS} for n, m in (("said1", "plain1"), ("said1", "said"), ("said1", "D"), ("code1", "said1"))}
    d = {"1a": asis["said1 against plain1"]["agree"], "1b": asis["said1 against plain1"]["read"], "2": level["said1 against said"]["read"]}
    words = words_of(d)
    g = lambda v: "out of reach" if v is None else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" + (f" ({', '.join(f'{c:+.3f}' for c in v[3])})" if len(v) > 3 else "")
    lines = [words["what follows"], f"1a. agreement, answers at 1 mm minus the usual 1 mm network: {words['1a']}, {g(d['1a'])}", f"1b. reading, the same: {words['1b']}, {g(d['1b'])}",
             f"2. reading, answers at 1 mm minus answers at 2 mm, at the same agreement: {words['2']}, {g(d['2'])}", "", f"mean over copies {', '.join(map(str, seeds))}",
             "network | agreement | number by number | 64 directions | reading, both scans | T1 | FLAIR | own parts | faintest third | reader swapped T1 to FLAIR, FLAIR to T1 | count | protocol told from T1, FLAIR"]
    for n, name in WORDS.items():
        v = lambda k, n=n: float(np.mean([np.ravel(x[s][n][0].get(k, np.nan))[0] for s in seeds]))
        p = [np.mean([told[s][f"{h.lower()}_protocol"]["sets"].get(n, {}).get(h, np.nan) if told[s] else np.nan for s in seeds]) for h in ("T1", "FLAIR")]
        lines.append(f"{name} | {v('agree'):.3f} | {v('alike'):.3f} | {v('agree 64'):.3f} | {v('read'):.3f} | {v('T1'):.3f} | {v('FLAIR'):.3f} | {v('own'):.3f} | {v('faint'):.3f} | {v('swap|T1 to FLAIR'):.3f}, {v('swap|FLAIR to T1'):.3f} | {np.mean([counts[n, s] for s in seeds]):.1f} | {p[0]:.2f}, {p[1]:.2f}")
    lines += ["", "at the same agreement"] + [f"{WORDS[k.split()[0]]} minus {WORDS[k.split()[2]]}: " + "; ".join(f"{q} {g(v)}" for q, v in e.items()) for k, e in level.items()]
    lines += ["", "as they are"] + [f"{WORDS[k.split()[0]]} minus {WORDS[k.split()[2]]}: " + "; ".join(f"{q} {g(v)}" for q, v in e.items()) for k, e in asis.items()]
    made = {str(s): json.loads((O / f"s{s}/made.json").read_text()) for s in seeds}
    lines += ["", "gate 2, how far apart: " + ", ".join(f"seed {s} {m['largest distance']:.4f}" for s, m in made.items()), "gate 3: " + json.dumps(far),
              "right scan found among all held-out people, new and usual 1 mm network: " + ", ".join(f"seed {s} {m['matched among all, held-out people']:.3f} and {m['the same, usual 1 mm network']:.3f}" for s, m in made.items())]
    values = {f"{s}|{n}|{t}": {k: float(np.ravel(v)[0]) for k, v in q.items()} for s in seeds for n, z in x[s].items() for t, q in zip(S.TRIPS, z)}
    W.write(O, "answer", lines, {"seeds": seeds, "words": words, "main": d, "at the same agreement": level, "as they are": asis, "values": values, "count": {f"{n}|{s}": v for (n, s), v in counts.items()}, "protocol": {str(s): q for s, q in told.items()}, "gate 2": made, "gate 3": far})
    print("ANSWER DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("codes", "trips", "count", "protocol", "answer"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--seed", type=int, default=42)
    q.add_argument("--seeds", type=int, nargs="+", default=[42])
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    W.K.free()
    todo = {"count": [(n, 0) for n in ("said1", "code1", "plain1")], "trips": sorted(TODO, key=lambda q: -q[1])}
    {"codes": codes, "protocol": W.protocol, "answer": answer}[a.what](a) if a.what not in todo else spread(a, a.what, todo[a.what])
