"""Stage 487 counted again (RULES.md, gate 4). Written before any number of the stage existed. Makes the answers by itself; agreement, step, reader and draws are those of stage 481's second program (recount481.py, as it is);
copies, levels and words are written again from the rules.
  python recount487.py count O/s1 --adni A --seed 1 [--jobs J]   |   python recount487.py compare O --adni A"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import recount481 as C

STEP = int(os.environ.get("S476_STEP", 20000))
NAME = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s{}"


def answers(model, export, path):
    """One network's answers for everybody, in the form of a file of codes."""
    import torch

    small = torch.load(model, map_location="cpu", weights_only=True)["small"]
    k, units = small["say.1.weight"].shape
    layer = torch.nn.Linear(units, k).double()
    layer.load_state_dict({"weight": small["say.1.weight"], "bias": small["say.1.bias"]})
    turn = torch.linalg.qr(torch.as_tensor(np.random.default_rng(398).standard_normal((k, k))))[0]
    with np.load(export) as d, torch.no_grad():
        code = {s: torch.as_tensor(d[f"code_{s}"]).double() for s in ("train", "val", "test")}
        mean, sd = code["train"].mean(1, keepdim=True), code["train"].std(1, keepdim=True)
        np.savez(path, **{f"code_{s}": (layer((x - mean) / (sd + 1e-6)) @ turn).numpy() for s, x in code.items()})


def count(a):
    from joblib import Parallel, delayed

    import recount481 as twice

    O, A, s = a.o, a.adni, a.seed
    mine = O / "local/recount"
    mine.mkdir(parents=True, exist_ok=True)
    f = {n: A / f"{folder}/exports/{NAME.format(tag, s)}_step{STEP:05d}.npz" for n, folder, tag in (("new", "stage487", "aimalign481_"), ("detail", "stage418p", "aimlocal418_small256w0_"), ("plain", "stage333", ""))}
    f["said"] = mine / "said_code.npz"
    answers(A / f"runs/{NAME.format('aimalign481_', s)}/model_{STEP:05d}.pt", f["new"], f["said"])
    todo = [(n, t) for t in C.T[::-1] for n in ("new", "detail")] + [("said", 0), ("plain", 0)]
    people = C.shared(O)
    Parallel(n_jobs=a.jobs)(delayed(twice.one)(O, n, f[n], t, *people) for n, t in todo)
    print("RECOUNTED", len(todo), flush=True)


def three(x):
    """x: three lists of 1 + 1,000 numbers. Draw b takes three copies with replacement."""
    rows = np.random.default_rng([406, 3]).integers(0, 3, (len(x[0]) - 1, 3))
    again = [sum(x[c][b + 1] for c in r) / 3 for b, r in enumerate(rows)]
    return sum(q[0] for q in x) / 3, float(np.percentile(again, 2.5)), float(np.percentile(again, 97.5)), [float(q[0]) for q in x]


def said_of(d):
    """The words of RULES.md. d: {question: (mean, low, high, each copy) or None}"""
    w = {}
    v, lo, hi, each = d["1a"]
    w["1a"] = "KEPT" if lo > -.03 else "LOWER" if v <= -.03 and hi < 0 and all(c < 0 for c in each) else "CAN'T TELL"
    v, lo, hi, each = d["1b"]
    w["1b"] = "READS MORE" if v >= .015 and lo > 0 and all(c > 0 for c in each) else "NOT MORE" if v < .015 and hi < .03 else "CAN'T TELL"
    w["both new copies by themselves"] = not any(d["1a"][3][c] < -.03 or d["1b"][3][c] < .015 for c in (1, 2))
    for q in "23":
        if d[q] is None:
            w[q] = "OUT OF REACH"
            continue
        v, lo, hi, each = d[q]
        w[q] = "CAN'T TELL"
        if v >= -.005 and lo > -.015:
            w[q] = "NO WORSE"
        if v < -.005 and hi < 0 and all(c < 0 for c in each):
            w[q] = "WORSE"
        if v >= .015 and lo > 0 and all(c > 0 for c in each):
            w[q] = "BETTER"
    if "LOWER" == w["1a"] or "NOT MORE" == w["1b"]:
        w["what follows"] = "IT DOES NOT HOLD"
    elif w["1a"] == "KEPT" and w["1b"] == "READS MORE" and w["both new copies by themselves"]:
        w["what follows"] = "IT HOLDS, " + ("USE IT IN PLACE OF THE HAND-MADE TASK" if w["2"] in ("NO WORSE", "BETTER") else "THE HAND-MADE TASK IS NOT REPLACED")
    else:
        w["what follows"] = "CAN'T TELL YET"
    return w


def compare(a):
    O, A = a.o, a.adni
    first = json.loads((O / "answer.json").read_text())

    def get(s, n, t):
        at = {1: O / "s1", 2: O / "s2", 42: A / ("stage486" if n == "said" or (n, t > 0) == ("new", True) else "stage481")}[s]
        return dict(np.load(at / f"local/recount/{n}_{t}.npz"))

    seeds, far = (42, 1, 2), {}
    x = {(s, n, t): get(s, n, t) for s in seeds for n in ("said", "new", "detail", "plain") for t in (C.T if n in ("new", "detail") else (0,))}
    for (s, n, t), q in x.items():
        far[f"{s}|{n}|{t}"] = max(abs(float(q[k][0]) - first["values"][f"{s}|{n}|{t}"][k]) for k in ("agree", "read"))
    minus = lambda k: [x[s, "said", 0][k] - x[s, "plain", 0][k] for s in seeds]
    d = {"1a": three(minus("agree")), "1b": three(minus("read"))}
    theirs = {"1a": first["1"]["agree"], "1b": first["1"]["read"]}
    for q, n in (("2", "detail"), ("3", "new")):
        gaps = []
        for s in seeds:
            there = C.reach(x[s, "said", 0]["agree"], [x[s, n, t] for t in C.T])
            gap = x[s, "said", 0]["read"] - there
            if np.isnan(gap[0]) or np.isnan(gap).sum() > .01 * len(gap):
                gaps = None
                break
            gap[np.isnan(gap)] = np.nanmax(gap)
            gaps.append(gap)
        d[q], theirs[q] = three(gaps) if gaps else None, (first["at the answers' agreement"][n] or {}).get("read")
    w = said_of(d)
    apart = 0.0
    for q in d:
        if (d[q] is None) != (theirs[q] is None):
            apart = np.inf
        elif d[q]:
            apart = max(apart, *(abs(i - j) for i, j in zip((*d[q][:3], *d[q][3]), (*theirs[q][:3], *theirs[q][3]))))
    lines = [f"{q}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}] {w[q]}; the first program {first['words'][q]}" for q, v in d.items() if v]
    good = max(far.values()) <= .002 and apart <= .002 and w == first["words"]
    lines += [f"words: {w}", f"largest distance, one value {max(far.values()):.1e}, differences and intervals {apart:.1e}", "RECOUNT AGREES" if good else f"RECOUNT DIFFERS: {first['words']}, {far}"]
    (O / "recount.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("count", "compare"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    {"count": count, "compare": compare}[a.what](a)
