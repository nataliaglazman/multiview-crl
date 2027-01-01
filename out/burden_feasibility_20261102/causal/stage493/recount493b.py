"""Stage 493, part 2, counted again (RULES2.md, gate 4). Written before any number of the 1 mm copy existed. Makes the answers by itself (recount487.answers); agreement, step, reader and draws are those of stage 481's
second program (recount481.py, as it is); levels and words are written again from the rules.
  python recount493b.py count O/s42 --adni A --seed 42 [--jobs J]   |   python recount493b.py compare O --adni A --seeds 42 [1 2]"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import recount481 as C
import recount487 as Y

STEP = int(os.environ.get("S476_STEP", 20000))
NAME, SMALL = "adni_n4_192_codebatch_predict0_{}c512_20k_j3_aeenc5_scanonly_s{}", "adni_n4_96_codebatch_predict0_aimalign481_c512_20k_j1p5_aeenc_scanonly_s{}"


def count(a):
    from joblib import Parallel, delayed

    import recount481 as twice

    O, A, s = a.o, a.adni, a.seed
    mine = O / "local/recount"
    mine.mkdir(parents=True, exist_ok=True)
    f = {"said1": mine / "said1_code.npz", "said": mine / "said_code.npz", "plain1": A / f"stage276/exports/{NAME.format('', s)}_step20k.npz"}
    Y.answers(A / f"runs/{NAME.format('aimalign493_', s)}/model_{STEP:05d}.pt", A / f"stage493/net/exports/{NAME.format('aimalign493_', s)}_step{STEP}.npz", f["said1"])
    old = int(os.environ.get("S493_OLD_STEP", 20000))   # the 2 mm network's last step; a rehearsal has another
    Y.answers(A / f"runs/{SMALL.format(s)}/model_{old:05d}.pt", A / f"{'stage481' if s == 42 else 'stage487'}/exports/{SMALL.format(s)}_step{old:05d}.npz", f["said"])
    todo = [(n, t) for t in C.T[::-1] for n in ("said1", "said")] + [("plain1", 0)]
    people = C.shared(O)
    Parallel(n_jobs=a.jobs)(delayed(twice.one)(O, n, f[n], t, *people) for n, t in todo)
    print("RECOUNTED", len(todo), flush=True)


def between(each):
    """each: the draws of every copy. One copy: value, low, high. Three: also each copy, and draw b takes three copies with replacement."""
    if len(each) == 1:
        r = each[0][~np.isnan(each[0])]
        return [float(r[0]), float(np.percentile(r[1:], 2.5)), float(np.percentile(r[1:], 97.5))]
    return list(Y.three([np.where(np.isnan(r), np.nanmax(r), r) for r in each])) if len(each) == 3 else None


def said_of(d):
    """The words of RULES2.md. d: {question: (value, low, high[, each copy]) or None}"""
    all_of = lambda v, sign: all(sign * c > 0 for c in (v[3] if len(v) > 3 else [v[0]]))
    more = lambda v: "CAN'T TELL" if v is None else "READS MORE" if v[0] >= .015 and v[1] > 0 and all_of(v, 1) else "NOT MORE" if v[0] < .015 and v[2] < .03 else "CAN'T TELL"
    v = d["1a"]
    w = {"1a": "KEPT" if v[1] > -.03 else "LOWER" if v[0] <= -.03 and v[2] < 0 and all_of(v, -1) else "CAN'T TELL", "1b": more(d["1b"]), "2": more(d["2"])}
    if w["1a"] == "LOWER" or w["1b"] == "NOT MORE":
        end = "IT DOES NOT HOLD AT 1 MM"
    elif w["1a"] != "KEPT" or w["1b"] != "READS MORE":
        end = "CAN'T TELL"
    elif w["2"] != "READS MORE":
        end = "IT HOLDS AT 1 MM, THE 2 MM NETWORK STAYS"
    else:
        end = "IT HOLDS AT 1 MM, AND 1 MM READS MORE THAN 2 MM" + (": ASK FOR THREE COPIES" if len(v) == 3 else "")
    return w | {"what follows": end}


def compare(a):
    O, seeds = a.o, a.seeds
    first = json.loads((O / "answer.json").read_text())
    x = {(s, n): [dict(np.load(O / f"s{s}/local/recount/{n}_{t}.npz")) for t in (C.T if n != "plain1" else (0,))] for s in seeds for n in ("said1", "said", "plain1")}
    far = {f"{s}|{n}|{t}": max(abs(float(q[k][0]) - first["values"][f"{s}|{n}|{t}"][k]) for k in ("agree", "read")) for (s, n), z in x.items() for t, q in zip(C.T, z)}
    minus = lambda k: between([x[s, "said1"][0][k] - x[s, "plain1"][0][k] for s in seeds])
    each = []
    for s in seeds:
        goal = [max(p, q) for p, q in zip(x[s, "said1"][0]["agree"], x[s, "said"][0]["agree"])]
        r = C.reach(goal, x[s, "said1"]) - C.reach(goal, x[s, "said"])
        each.append(None if np.isnan(r[0]) or np.isnan(r).sum() > .01 * len(r) else r)
    d = {"1a": minus("agree"), "1b": minus("read"), "2": None if any(r is None for r in each) else between(each)}
    w, apart = said_of(d), 0.0
    for q, v in d.items():
        v2 = first["main"][q]
        flat = lambda z: [*z[:3], *(z[3] if len(z) > 3 else [])]
        apart = max(apart, np.inf if (v is None) != (v2 is None) else 0.0 if v is None else max(abs(i - j) for i, j in zip(flat(v), flat(v2))))
    good = max(far.values()) <= .002 and apart <= .002 and w == first["words"] and seeds == first["seeds"]
    lines = [f"{q}: " + ("out of reach" if v is None else f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]") + f" {w[q]}; the first program {first['words'][q]}" for q, v in d.items()]
    lines += [f"words: {w}", f"largest distance, one value {max(far.values()):.1e}, differences and intervals {apart:.1e}", "RECOUNT AGREES" if good else f"RECOUNT DIFFERS: {first['words']}, {far}"]
    (O / "recount.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("count", "compare"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--seed", type=int, default=42)
    q.add_argument("--seeds", type=int, nargs="+", default=[42])
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    {"count": count, "compare": compare}[a.what](a)
