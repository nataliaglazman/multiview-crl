"""Stage 503 (RULES.md): scoring of the one network, seed 42. Files with one row a person stay in O on the cluster.
  python score503.py codes O --adni A        gate 2; the numbers of every code
  python score503.py trips | count O --adni A [--jobs J]
  python score503.py style O --adni A        stage 420's changed scans (its programs as they are; the card if there is one)
  python score503.py answer O --adni A"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

import check476 as W
import score481 as S

STEP, EARLY, TRIAL = W.STEP, int(os.environ.get("S503_EARLY", 2500)), bool(os.environ.get("S476_TRIAL"))
RUN = "adni_n4_96_codebatch_predict0_{}c512_20k_j1p5_aeenc_scanonly_s42"
CODES = {"new": ("stage503", "aimblend503_", STEP), "other": ("stage418p", "aimlocal418_small256w0_itsmove_", STEP), "early": ("stage418p", "aimlocal418_small256w0_itsmove_", EARLY), "detail": ("stage418p", "aimlocal418_small256w0_", STEP), "plain": ("stage333", "", STEP)}
WORDS = {"new": "the other scan's detail, asked about blends (503)", "other": "the other scan's detail (attempt 24)", "early": "attempt 24 at its best step", "detail": "LD, own detail", "shared": "shared part of its own detail (attempt 25)", "plain": "usual contrastive"}
OLD = ("detail", "shared", "plain")   # their points were saved by stage 481's program
BEFORE = {"plain": (.268, .599), "detail": (.323, .344), "shared": (.319, .392), "other": (.293, None)}   # reading, agreement
BELOW, NEAR = .10, .01   # question 1: this much below attempt 24's error; gate 2
MINE = [(n, t) for n in ("new", "other", "early") for t in S.TRIPS] + [("detail", 0), ("plain", 0)]
STYLES = {"w": "new", "i": "other", "l": "detail", "h": "shared", "s": "plain", "q": "autoencoder", "u": "untrained"}


# --- codes, and gate 2 -------------------------------------------------------------------------------------------------


def errors_of(lines, step, people):
    """What the training printed for one step and group: the same number may be printed twice."""
    found = {re.search(r"error T1 ([\d.]+) FLAIR ([\d.]+)", x).groups() for x in lines if re.match(rf"step {step}, \d+ {people}:", x)}
    if len(found) != 1:
        W.stop(f"step {step}, {people}: {len(found)} different errors printed")
    return [float(x) for x in found.pop()]


def missed(code, layers, wanted):
    """The trainer's own measure (aim418.look): codes scaled over these people, error over the spread of the answers. And the same without each number's average over these people (amendment 1). Each for T1's and FLAIR's code."""
    whole, even = [], []
    for v in range(2):
        x = (code[v] - code[v].mean(0)) / (code[v].std(0, ddof=1) + 1e-6)
        w, b = layers[v]
        off, spread = x @ w.T + b - wanted[1 - v], wanted[1 - v].var(0, ddof=1).mean()
        whole.append(float((off**2).mean() / spread))
        even.append(float(((off - off.mean(0)) ** 2).mean() / spread))
    return whole, even


def codes(a):
    import torch

    O, A = a.o, a.adni
    _, ids, _ = W.start(O, A)
    got, who = {}, None
    for n, (folder, tag, step) in CODES.items():
        code, who = W.Q.code_file(A / folder / "exports" / f"{RUN.format(tag)}_step{step:05d}.npz")
        if not np.array_equal(np.concatenate(who), ids) or len(who[0]) != W.N or code.shape[2] != 512 or not np.isfinite(code).all():
            W.stop(f"{n}: codes of other people, another size, or not finite")
        got[n] = [c.astype(np.float64) for c in code]
        np.savez(O / f"local/set_{n}.npz", t1=code[0], flair=code[1])
    with np.load(A / "stage418p/targets_local.npz") as d:
        told, half = np.concatenate([d["train"], d["rest"]]).astype(np.float64), d["train"].shape[1] // 2
    few, note, even, far = lambda n: np.linspace(0, n - 1, min(128, n)).astype(int), {}, {}, 0.0
    for n, curve in (("new", O / "curves/42.json"), ("other", A / "stage418p/curves/1142.json"), ("early", A / "stage418p/curves/1142.json")):
        _, tag, step = CODES[n]
        state = torch.load(A / f"runs/{RUN.format(tag)}/model_{step:05d}.pt", map_location="cpu", weights_only=True)
        if state["step"] != step:
            W.stop(f"{n}: not step {step}")
        layers = [[state["small"][f"say.{v}.{k}"].double().numpy() for k in ("weight", "bias")] for v in range(2)]
        printed = json.loads(curve.read_text())["second task on unmoved scans"]
        for name, rows in (("training people", few(len(who[0]))), ("other people", len(who[0]) + few(len(who[1])))):
            then, (now, flat) = errors_of(printed, step, name), missed([x[rows] for x in got[n]], layers, [told[rows, v * half:(v + 1) * half] for v in range(2)])
            note[f"{n}, {name}"], even[f"{n}, {name}"] = {"printed by the training": then, "from the saved codes": now}, flat
            far = max(far, *np.abs(np.subtract(then, now)))
    if not far <= NEAR:
        W.stop(f"gate 2: the answers are not those of the training: {note}")
    (O / "local/trips").mkdir(exist_ok=True)
    (O / "made.json").write_text(json.dumps({"gate 2": note, "largest distance": float(far), "without the averages": even, "numbers to say": half}, indent=1))
    print(f"CODES, gate 2 holds, {far:.4f} apart", flush=True)


def one(O, what, name, t):
    W.count_one(O, name) if what == "count" else S.trip_one(O, name, t)


def spread(a, what, todo):
    from joblib import Parallel, delayed

    import score503 as me

    Parallel(n_jobs=a.jobs)(delayed(me.one)(a.o, what, *q) for q in todo)
    print(what.upper(), len(todo), flush=True)


# --- stage 420's changed scans -----------------------------------------------------------------------------------------


def style(a):
    """As stage 418's five418.style, for the new network beside the usual one and the autoencoder."""
    import read406 as X
    import read420 as T
    import style420 as Y
    from joblib import Parallel, delayed

    O, A = a.o / "style_run", a.adni
    O.mkdir(exist_ok=True)
    Y.SEEDS, Y.STEP = (42,), STEP
    Y.KINDS = {"s": Y.KINDS["s"], "q": Y.KINDS["q"], "w": ("stage503", "aimblend503_c512_20k_j1p5_aeenc")}
    if not (O / "style_report.json").exists():
        sys.argv = ["style420.py", "--adni", str(A), "--out", str(O), "--limit", "3000"]
        Y.main()
    np.save(O / "ids.npy", np.load(A / "stage384/ids.npy").astype(str))
    X.people(O, A)
    (O / "parts").mkdir(exist_ok=True)
    Parallel(n_jobs=min(3, a.jobs))(delayed(T.style)(O, f"{k}42") for k in "wsq")
    print("STYLE DONE", flush=True)


def style_table(O, A):
    """{change: {network: R2 of the change, every draw}}, the largest distance of the two networks that were read before."""
    keep, far = {"curve": {}, "moved": {}}, 0.0
    for k, n in STYLES.items():
        mine, old = O / f"style_run/parts/style_{k}42.npz", A / f"stage418five/style_run/parts/style_{k}42.npz"
        use = mine if k == "w" else old
        if not use.exists():
            if TRIAL:
                continue
            W.stop(f"no brightness and position for {n}")
        with np.load(use) as d:
            for c in keep:
                keep[c][n] = d[f"{c}|read"].mean(0)
        if k in "sq" and old.exists():
            with np.load(mine) as d, np.load(old) as e:
                far = max(far, *(float(np.abs(d[f"{c}|read"] - e[f"{c}|read"]).max()) for c in keep))
    return keep, far


# --- the words --------------------------------------------------------------------------------------------------------


def heart(error, last, best):
    """error: the new network's in other people, T1's and FLAIR's code; last, best: attempt 24's at its last and its best step."""
    if max(error) <= max(best):
        return "NO LONGER BY HEART"
    return "LESS BY HEART" if all(e <= t - BELOW for e, t in zip(error, last)) else "STILL BY HEART"


def follows(one, more, four):
    if more == "NOT MORE":
        return "IT DOESN'T WORK"
    if more != "READS MORE":
        return "CAN'T TELL"
    return "IT WORKS" if one != "STILL BY HEART" and four in ("BETTER", "NO WORSE") else "HALF WAY"


def table(O, A):
    x = {(n, t): S.load(O, n, t) for n, t in MINE}
    saved = {(n, t): S.load(A / "stage481", n, t) for n in OLD for t in S.TRIPS}
    same = max(float(np.abs(x[n, 0][k] - saved[n, 0][k]).max()) for n in ("detail", "plain") for k in ("agree", "read"))
    return x | {q: v for q, v in saved.items() if q not in x}, same


def answer(a):
    O, A = a.o, a.adni
    x, same = table(O, A)
    looks, far = style_table(O, A)
    gate = {n: max(abs(float(x[n, 0]["read"][0]) - r), abs(float(x[n, 0]["agree"][0]) - g) if g else 0.0) for n, (r, g) in BEFORE.items()}
    gates = {"scored before, against the rules' table (.002)": max(gate.values()), "usual and LD, scored again (.0001)": same, "brightness and position, read again (.001)": far}
    if not TRIAL and not (max(gate.values()) <= .002 and same <= 1e-4 and far <= 1e-3):
        W.stop(f"gate 3: what was scored before comes out differently: {gate}, {gates}")
    counts = {}
    for n in WORDS:
        with np.load((O if n in ("new", "other", "early") else A / "stage481") / f"local/count_{n}.npz") as d:
            counts[n] = float(d["count"][0])
    printed = json.loads((O / "curves/42.json").read_text())
    last = {p: errors_of(printed["second task on unmoved scans"], STEP, p) for p in ("training people", "other people")}
    made = json.loads((O / "made.json").read_text())
    even = made["without the averages"]
    new_, last_, best_ = (even[f"{n}, other people"] for n in ("new", "other", "early"))
    new, usual, keys = x["new", 0], x["plain", 0], ("read", "own", "faint", "agree")
    gaps = {n: {k: S.ends(new[k] - x[n, 0][k]) for k in keys} for n in WORDS if n != "new"}
    goal = usual["agree"]
    level = {n: S.at_level(x, n, goal) for n in ("new", "other", "early", "detail", "shared")}
    there = {n: S.over(level["new"], level[n]) for n in level if n != "new"}
    words = {"1": heart(new_, last_, best_), "2a": S.against(gaps["other"]["read"]), "2b": S.reads_more(gaps["plain"]["read"]), "3": S.kept(gaps["plain"]["agree"]), "4": S.against(there["detail"]["read"]) if there["detail"] else "OUT OF REACH"}
    words["what follows"] = follows(words["1"], words["2b"], words["4"])
    g, two = S.g3, lambda v: f"{v[0]:.3f} (T1's code), {v[1]:.3f} (FLAIR's)"
    lines = [words["what follows"], f"1. error in other people without the averages {two(new_)}; attempt 24 {two(last_)}, at its best step {two(best_)}: {words['1']}",
             f"   in training people {two(even['new, training people'])}; attempt 24 {two(even['other, training people'])}, at its best step {two(even['early, training people'])}; as printed, with the averages: other people {two(last['other people'])}, training people {two(last['training people'])}", f"2a. reading against attempt 24: {words['2a']}, {g(gaps['other']['read'])}", f"2b. reading against the usual network: {words['2b']}, {g(gaps['plain']['read'])}",
             f"3. agreement against the usual network: {words['3']}, {g(gaps['plain']['agree'])}", f"4. reading against LD, both at the usual network's agreement ({goal[0]:.3f}): {words['4']}" + (f", {g(there['detail']['read'])}" if there["detail"] else ""), "", S.HEAD + " | count"]
    lines += [S.line_of(WORDS[n], x[n, 0], f" | {counts[n]:.1f}") for n in WORDS]
    lines += ["", "after the step"] + [S.line_of(f"{WORDS[n]}, {t} trips", x[n, t]) for n in ("new", "other", "early", "detail", "shared") for t in S.TRIPS[1:]]
    lines += ["", f"at the usual network's agreement ({goal[0]:.3f}), where it reads {usual['read'][0]:.3f}"] + [f"{WORDS[n]} reads {q['read'][0]:.3f}, own {q['own'][0]:.3f}, faintest {q['faint'][0]:.3f}" for n, q in level.items() if np.isfinite(q["read"][0])]
    lines += [f"new minus {WORDS[n]}: " + "; ".join(f"{k} {g(v)}" for k, v in d.items()) for n, d in there.items() if d]
    lines += ["", "as they are"] + [f"new minus {WORDS[n]}: " + "; ".join(f"{k} {g(v)}" for k, v in d.items()) for n, d in gaps.items()]
    f3, name = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]", {"curve": "brightness", "moved": "position"}
    lines += [""] + [f"{name[c]} read from the codes: " + "; ".join(f"{n} {f3(S.ends(v))}" for n, v in looks[c].items()) for c in looks]
    lines += [f"{name[c]}, new minus: " + "; ".join(f"{n} {g(S.ends(looks[c]['new'] - v))}" for n, v in looks[c].items() if n != "new") for c in looks]
    lines += ["", "the second question's error on unmoved normal scans over training"] + printed["second task on unmoved scans"]
    lines += ["", "gate 2: " + json.dumps(made["largest distance"]), "gate 3: " + json.dumps(gates)]
    W.write(O, "answer", lines, {"words": words, "error": last, "error without the averages": even, "as they are": gaps, "at the usual agreement": there, "level": {n: {k: float(v[0]) for k, v in q.items()} for n, q in level.items() if np.isfinite(q["read"][0])}, "values": S.values(x), "count": counts,
                                 "changed scans": {c: {n: S.ends(v) for n, v in q.items()} for c, q in looks.items()}, "changed scans, new minus": {c: {n: S.ends(q["new"] - v) for n, v in q.items() if n != "new"} for c, q in looks.items()}, "gate 3": gates})
    print("ANSWER DONE", flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("codes", "trips", "count", "style", "answer"))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=4)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    W.K.free()
    todo = {"count": [(n, 0) for n in ("new", "other", "early")], "trips": sorted(MINE, key=lambda q: -q[1])}
    {"codes": codes, "style": style, "answer": answer}[a.what](a) if a.what not in todo else spread(a, a.what, todo[a.what])
