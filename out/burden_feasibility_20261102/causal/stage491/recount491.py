"""Stage 491, gate 3: the new network's answers made again from the network files by torch's own layer (stage 488's second program), its graphs by the second reader and PC (stages 433, 488, 489), own intervals and words.
Shared with the first program: the codes as they left the networks, the people and their folds, the made-up studies, the draws of people.
  python recount491.py all [jobs] | compare"""
import json
import sys

import numpy as np

import new491 as N
import recount489 as R9

O, SEEDS = N.O, N.SEEDS
R9.MAIN = {"s": ("again", False, 0), "n": ("aligned", False, 0)}


def again(seed, p):
    import torch
    from recount488 import said

    state = torch.load(N.NEW[seed][0], map_location="cpu", weights_only=True)
    with np.load(O / f"local/aligned_{seed}.npz") as d:
        code = d["clean"]
    np.savez(O / f"local/again_{seed}.npz", clean=said({"train": code[:, ~p.held], "all": code}, state["small"])["all"])


def one(version, seed):
    R9.one(version, seed)


def every(jobs):
    from joblib import Parallel, delayed

    import recount491 as me

    p = N.F1.people()
    for s in SEEDS:
        again(s, p)
    Parallel(n_jobs=jobs)(delayed(me.one)(v, s) for v in R9.MAIN for s in SEEDS)
    print("AGAIN DONE", flush=True)


def words(score):
    """score(version) -> (3 copies, 1 + subsets). Every word of RULES.md, once more."""
    def better(a, b):
        mean, low, high = R9.graph_ends(score(a) - score(b))
        return "BETTER GRAPH" if mean >= .05 and low > 0 else "WORSE GRAPH" if mean <= -.05 and high < 0 else "NO CLEAR DIFFERENCE"

    def cost(a, b):
        mean, low, high = R9.graph_ends(score(a) - score(b))
        if high < 0:
            return "LOSES A LITTLE" if mean > -.05 else "LOSES SOME"
        return "GAINS" if low > 0 else "NO LOSS THAT COUNTS" if low > -.05 else "CAN'T TELL"

    out = {}
    for v, name in (("s", "answers"), ("n", "code")):
        gap = [float(score(v)[i, 0] - score("c")[i, 0]) for i in (1, 2)]
        out[f"1, {name}"] = better(v, "c")
        out[f"1, {name}, copies"] = "IN THE NEW COPIES TOO" if sum(gap) / 2 >= .05 and all(x > 0 for x in gap) else "NOT IN THE NEW COPIES"
        out[f"2, {name}"] = better(v, "e")
    out["3, answers"], out["3, code"], out["4"] = cost("s", "f"), cost("n", "q"), cost("s", "n")
    both = lambda name: out[f"1, {name}"] == "BETTER GRAPH" and out[f"1, {name}, copies"] == "IN THE NEW COPIES TOO"
    out["in one line"] = "better graphs, from its answers too" if both("answers") else "better graphs from its code, not shown for its answers" if both("code") else "better graphs are not shown for the new network"
    return out


def compare():
    far, score = {}, {}
    for v in ("s", "n", "c", "e", "q", "f"):
        rows = []
        for s in SEEDS:
            with np.load(O / f"parts/{v}_{s}_side.npz") as d:
                rows.append(d["score"])
                first = {k: d[k] for k in ("whole", "own", "found")}
            if v in R9.MAIN:
                twice = json.loads((O / f"again/{v}_{s}.json").read_text())
                far[f"F1 {v} {s}"] = abs(twice["F1"] - float(rows[-1][0]))
                for w in first:
                    far[f"{w} {v} {s}"] = float(np.nanmax(np.abs(np.array(twice[w]) - first[w][0])))
        score[v] = np.stack(rows)
    for s in SEEDS:
        with np.load(O / f"local/answers_{s}.npz") as a, np.load(O / f"local/again_{s}.npz") as b:
            far[f"answers {s}"] = float(np.abs(a["clean"] - b["clean"]).max())
    mine, theirs = words(lambda v: score[v]), json.loads((O / "answer.json").read_text())["words"]
    top = {w: max(x for k, x in far.items() if k.startswith(w)) for w in ("answers", "F1", "whole", "own", "found")}
    out = {"largest distances": top, "words, second program": mine, "same words": mine == theirs}
    out["ok"] = bool(top["answers"] <= 1e-6 and max(top["F1"], top["whole"], top["own"]) <= .002 and mine == theirs)
    (O / "again.json").write_text(json.dumps(out, indent=1))
    print("SECOND PROGRAM", "AGREES" if out["ok"] else "DIFFERS", json.dumps(top), "same words:", mine == theirs, flush=True)


if __name__ == "__main__":
    import recount491 as me

    a = sys.argv[1:]
    {"all": lambda: me.every(int((a[1:] or [12])[0])), "compare": me.compare}[a[0]]()
