"""Stage 486, part 1, counted again (RULES.md, gate 3). Written before any number of the stage was opened. Makes the answers by itself (torch's own layer); agreement, step, reader and draws are those of stage 481's second program
(recount481.py, as it is); the words are written again from the rules. Shared: who the people are, their measures and folds, the seeds.
  python recount486.py count | compare  O --adni A [--jobs J]"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import recount481 as C

NAME = "adni_n4_96_codebatch_predict0_aimalign481_c512_20k_j1p5_aeenc_scanonly_s42"
STEP = int(os.environ.get("S476_STEP", 20000))


def said(A, path):
    """The network's answers for everybody, in the form of a file of codes."""
    import torch

    small = torch.load(A / f"runs/{NAME}/model_{STEP:05d}.pt", map_location="cpu", weights_only=True)["small"]
    k, units = small["say.1.weight"].shape
    layer = torch.nn.Linear(units, k).double()
    layer.load_state_dict({"weight": small["say.1.weight"], "bias": small["say.1.bias"]})
    turn = torch.linalg.qr(torch.as_tensor(np.random.default_rng(398).standard_normal((k, k))))[0]
    with np.load(A / f"stage481/exports/{NAME}_step{STEP:05d}.npz") as d, torch.no_grad():
        code = {s: torch.as_tensor(d[f"code_{s}"]).double() for s in ("train", "val", "test")}
        mean, sd = code["train"].mean(1, keepdim=True), code["train"].std(1, keepdim=True)
        np.savez(path, **{f"code_{s}": (layer((x - mean) / (sd + 1e-6)) @ turn).numpy() for s, x in code.items()})


def count(a):
    from joblib import Parallel, delayed

    import recount481 as twice

    O, A = a.o, a.adni
    mine = O / "local/recount"
    mine.mkdir(parents=True, exist_ok=True)
    said(A, mine / "said_code.npz")
    files = {"said": mine / "said_code.npz", "new": A / f"stage481/exports/{NAME}_step{STEP:05d}.npz"}
    for f in ("new_0", "plain_0"):   # counted by this program in stage 481
        if not (mine / f"{f}.npz").exists():
            (mine / f"{f}.npz").symlink_to((A / f"stage481/local/recount/{f}.npz").resolve(strict=True))
    s = C.shared(O)
    todo = [("said", 0), *(("new", t) for t in C.T[1:])]
    Parallel(n_jobs=a.jobs)(delayed(twice.one)(O, n, files[n], t, *s) for n, t in todo)
    print("RECOUNTED", len(todo), flush=True)


def shifted(v, lo, hi):
    if v >= .03:
        return "RAISES IT" if lo > 0 else "CAN'T TELL"
    if v <= -.03:
        return "LOWERS IT" if hi < 0 else "CAN'T TELL"
    return "ABOUT THE SAME" if max(abs(lo), abs(hi)) < .03 else "CAN'T TELL"


def last(w):
    if w["1"] in ("LOWERS IT", "ABOUT THE SAME") or w["3"] in ("NOT ALIGNED", "WORSE"):
        return "KEEP THE STEP AFTER TRAINING"
    if w["1"] == "CAN'T TELL" or w["3"] in ("CAN'T TELL", "OUT OF REACH"):
        return "NO CHOICE FROM ONE COPY"
    return "USE THE ANSWERS" if w["2a"] == "KEPT" and w["2b"] == "READS MORE" else "HELPS, NOT ENOUGH"


def compare(a):
    O = a.o
    get = lambda n, t: dict(np.load(O / f"local/recount/{n}_{t}.npz"))
    mine, usual, path, first = get("said", 0), get("plain", 0), [get("new", t) for t in C.T], json.loads((O / "answer.json").read_text())
    far = {f"{n}|{t}": max(abs(float(q[k][0]) - first["values"][f"{n}|{t}"][k]) for k in ("agree", "read")) for (n, t), q in {("said", 0): mine, ("plain", 0): usual, **{("new", t): q for t, q in zip(C.T, path)}}.items()}
    d = {"1": C.between(mine["agree"] - path[0]["agree"]), "2a": C.between(mine["agree"] - usual["agree"]), "2b": C.between(mine["read"] - usual["read"])}
    theirs = {"1": first["1"], "2a": first["2"]["agree"], "2b": first["2"]["read"]}
    w = {"1": shifted(*d["1"]), "2a": C.agrees(*d["2a"]), "2b": C.more(*d["2b"])}
    there = C.reach(mine["agree"], path)
    if mine["agree"][0] <= path[0]["agree"][0]:
        w["3"] = "NOT ALIGNED"
    elif np.isnan(there[0]) or np.isnan(there).mean() > .01:
        w["3"] = "OUT OF REACH"
    else:
        gap = mine["read"] - there
        gap[np.isnan(gap)] = np.nanmax(gap)
        d["3"], theirs["3"] = C.between(gap), first["3"]["read"]
        w["3"] = C.beside(*d["3"])
    w["what follows"] = last(w)
    apart = max(max(abs(p - q) for p, q in zip(d[k], theirs[k])) if theirs[k] else np.inf for k in d)
    lines = [f"{k}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}] {w[k]}; the first program {first['words'][k]}" for k, v in d.items()]
    good = max(far.values()) <= .002 and apart <= .002 and w == first["words"]
    lines += [f"words: {w}", f"largest distance, one value {max(far.values()):.1e}, differences and intervals {apart:.1e}", "RECOUNT AGREES" if good else f"RECOUNT DIFFERS: {first['words']}, {far}"]
    (O / "recount.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("count", "compare"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    {"count": count, "compare": compare}[a.what](a)
