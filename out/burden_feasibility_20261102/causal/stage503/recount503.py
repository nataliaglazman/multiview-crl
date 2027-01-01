"""Stage 503 counted again (RULES.md, gate 4). Written before any number of the stage existed. Agreement, step, reader and draws are those of stage 481's second program (recount481.py, as it is);
the errors come from the training's own logs and, without the averages (amendment 1), from the saved networks again; the words are written again from the rules.
  python recount503.py count O --adni A [--jobs J]   |   python recount503.py compare O --adni A"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

import recount481 as C

STEP, EARLY = int(os.environ.get("S476_STEP", 20000)), int(os.environ.get("S503_EARLY", 2500))
NAME = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s42"
FILES = {"new": ("stage503", "aimblend503_", STEP), "detail": ("stage418p", "aimlocal418_small256w0_", STEP), "other": ("stage418p", "aimlocal418_small256w0_itsmove_", STEP),
         "early": ("stage418p", "aimlocal418_small256w0_itsmove_", EARLY), "plain": ("stage333", "", STEP)}
TODO = [(n, t) for t in C.T[::-1] for n in ("new", "detail")] + [(n, 0) for n in ("other", "early", "plain")]


def count(a):
    from joblib import Parallel, delayed

    import recount481 as twice

    (a.o / "local/recount").mkdir(parents=True, exist_ok=True)
    files, people = {n: a.adni / f"{folder}/exports/{NAME.format(tag)}_step{step:05d}.npz" for n, (folder, tag, step) in FILES.items()}, C.shared(a.o)
    Parallel(n_jobs=a.jobs)(delayed(twice.one)(a.o, n, files[n], t, *people) for n, t in TODO)
    print("RECOUNTED", len(TODO), flush=True)


def told(log, step=STEP):
    """The second question's error in people outside the training, (T1's code, FLAIR's code), from the last line the training wrote about that step."""
    last = None
    for line in Path(log).read_text(errors="replace").splitlines():
        if line.startswith(f"second task on unmoved scans, step {step}, ") and "other people: error" in line:
            words = line.split()
            last = float(words[words.index("T1") + 1]), float(words[words.index("FLAIR") + 1])
    if last is None:
        raise SystemExit(f"no error of step {step} in the log")
    return last


def evened(A, name):
    """The second question's error in 128 people outside the training, T1's and FLAIR's code, without each number's average: the layer's constant falls out."""
    import torch

    folder, tag, step = FILES[name]
    small = torch.load(A / f"runs/{NAME.format(tag)}/model_{step:05d}.pt", map_location="cpu", weights_only=True)["small"]
    with np.load(A / f"{folder}/exports/{NAME.format(tag)}_step{step:05d}.npz") as d, np.load(A / "stage418p/targets_local.npz") as t:
        few = np.linspace(0, d["code_val"].shape[1] - 1, min(128, d["code_val"].shape[1])).astype(int)
        code, want = torch.as_tensor(d["code_val"][:, few]).double(), torch.as_tensor(t["rest"][few]).double()   # the rest begins with the same people
    parts, out = want.chunk(2, 1), []
    for v in range(2):
        centre = lambda x: x - x.mean(0)
        there = centre(parts[1 - v])
        said = centre(code[v] / (code[v].std(0) + 1e-6)) @ small[f"say.{v}.weight"].double().T
        out.append(float((said - there).square().mean() / parts[1 - v].var(0).mean()))
    return tuple(out)


def said_of(error, last, best, d):
    """The words of RULES.md. error, last, best: (T1's code, FLAIR's), the new network and attempt 24 at its last and best step; d: {question: (value, low, high) or None}"""
    (t1, flair), line = error, max(best)
    w = {"1": "NO LONGER BY HEART" if t1 <= line and flair <= line else "LESS BY HEART" if last[0] - t1 >= .1 and last[1] - flair >= .1 else "STILL BY HEART"}
    v, lo, hi = d["2b"]
    w["2b"] = "READS MORE" if v >= .015 and lo > 0 else "NOT MORE" if v < .015 and hi < .03 else "CAN'T TELL"
    v, lo, hi = d["3"]
    w["3"] = "KEPT" if lo > -.03 else "LOWER" if v <= -.03 and hi < 0 else "CAN'T TELL"
    for q in ("2a", "4"):
        if d[q] is None:
            w[q] = "OUT OF REACH"
            continue
        v, lo, hi = d[q]
        w[q] = "CAN'T TELL"
        if v >= -.005 and lo > -.015:
            w[q] = "NO WORSE"
        if v < -.005 and hi < 0:
            w[q] = "WORSE"
        if v >= .015 and lo > 0:
            w[q] = "BETTER"
    if w["2b"] == "READS MORE":
        w["what follows"] = "IT WORKS" if w["1"] in ("NO LONGER BY HEART", "LESS BY HEART") and w["4"] in ("BETTER", "NO WORSE") else "HALF WAY"
    else:
        w["what follows"] = "IT DOESN'T WORK" if w["2b"] == "NOT MORE" else "CAN'T TELL"
    return w


def compare(a):
    O, A = a.o, a.adni
    first, far = json.loads((O / "answer.json").read_text()), {}
    x = {(n, t): dict(np.load(O / f"local/recount/{n}_{t}.npz")) for n, t in TODO}
    for (n, t), q in x.items():
        far[f"{n}|{t}"] = max(abs(float(q[k][0]) - first["values"][f"{n}|{t}"][k]) for k in ("agree", "read"))
    error, before = told(A / f"logs/{NAME.format('aimblend503_')}.log"), None
    if not os.environ.get("S476_TRIAL"):
        before = told(A / f"logs/{NAME.format('aimlocal418_small256w0_itsmove_')}.log")
        if max(abs(p - q) for p, q in zip(before, (1.058, 1.150))) > .001:
            raise SystemExit(f"attempt 24's errors are not the rules': {before}")
    new, usual = x["new", 0], x["plain", 0]
    there = [C.reach(usual["agree"], [x[n, t] for t in C.T]) for n in ("new", "detail")]
    gap = there[0] - there[1]
    d = {"2a": C.between(new["read"] - x["other", 0]["read"]), "2b": C.between(new["read"] - usual["read"]), "3": C.between(new["agree"] - usual["agree"]), "4": None if np.isnan(gap).any() else C.between(gap)}
    one = first["as they are"]
    theirs = {"2a": one["other"]["read"], "2b": one["plain"]["read"], "3": one["plain"]["agree"], "4": (first["at the usual agreement"]["detail"] or {}).get("read")}
    heart = {n: evened(A, n) for n in ("new", "other", "early")}
    w = said_of(heart["new"], heart["other"], heart["early"], d)
    apart = max(*(abs(p - q) for p, q in zip(error, first["error"]["other people"])), *(abs(p - q) for n, x_ in heart.items() for p, q in zip(x_, first["error without the averages"][f"{n}, other people"])))
    for q in d:
        if (d[q] is None) != (theirs[q] is None):
            apart = np.inf
        elif d[q]:
            apart = max(apart, *(abs(i - j) for i, j in zip(d[q], theirs[q])))
    good = max(far.values()) <= .002 and apart <= .002 and w == first["words"]
    lines = [f"1: without the averages {', '.join(f'{n} {x_[0]:.4f} {x_[1]:.4f}' for n, x_ in heart.items())} {w['1']}; the first program {first['words']['1']}; as printed {error}, attempt 24 {before}"]
    lines += [f"{q}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}] {w[q]}; the first program {first['words'][q]}" for q, v in d.items() if v]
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
