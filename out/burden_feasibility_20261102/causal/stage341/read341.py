"""Stage 341: the gates of training and rules 1 to 3. Rules: NOTES.md.   python read341.py  -> out/rules.txt, out/rules.json

If a setting is still climbing at 50,000 steps:   python read341.py more   trains it on to 100,000 (once), then reads again.
"""
import json
import sys

import numpy as np

import run341 as R
import rules341 as U
from pilot341 import FACTORS

FAINT, WAYS = ("disc", "stripes"), {"full": "full", "10": "x 0.1", "05": "x 0.05", "02": "x 0.02"}


def load(name):
    d = np.load(R.RUNS / name / "reads.npz")
    return {int(s): r for s, r in zip(d["steps"], d["r2"])}   # step -> run x look x factor


def words():
    out = {}
    for s in R.SETS:
        twins = load(f"labels_{s}")[50000]
        for goal in ("match", "rebuild"):
            got = load(f"{goal}_{s}")
            for j, f in enumerate(FACTORS):
                word, count, length = U.setting({k: r[:, :, j] for k, r in got.items()}, twins[:, :, j])
                out[goal, s, f] = dict(word=word, count=count, length=length, median=U.median(got[length][:, :, j]), twin=float(np.median(twins[:, :, j], 0).min()), last=max(got))
    return out


def gates():
    lines, ok = [], True
    for name, goal, s, seeds in R.calls("test"):
        about, run = json.loads((R.RUNS / name / "run.json").read_text()), np.load(R.RUNS / name / "run.npz")
        fell = run["losses"][:, -10:].mean(1) / run["losses"][:, 0]
        first, last = map(int, seeds.split("-"))
        good = about["steps"] == run["steps"][-1] and about["steps"] >= 50000 and fell.max() <= .60 and about["seeds"] == list(range(first, last + 1)) and about["set"] == s and about["goal"] == goal
        if s != "full" and goal != "labels":
            j = [FACTORS.index(f) for f in FAINT if s.startswith(f)]
            good &= bool(load(name)[0][:, :, j].max() < .40)
        ok &= bool(good)
        lines.append(f"  {name:20s} {'ok  ' if good else 'FAIL'} loss at the end / at first: {fell.min():.3f} to {fell.max():.3f}")
    return ok, lines


if __name__ == "__main__":
    w = words()
    if sys.argv[1:] == ["more"]:
        for (goal, s) in sorted({(g, s) for (g, s, f), x in w.items() if x["word"] == "still climbing" and x["last"] == 50000 and (s == "full" or s.startswith(f))}):
            R.go(f"{goal}_{s}", goal, s, "1-10", 100_000)
            R.read(f"{goal}_{s}")
        w = words()
    trained, lines = gates()
    full = all(w["match", "full", f]["word"] == "held" for f in FACTORS)
    L = [f"Gate, training worked and untrained networks read nothing: {'passes' if trained else 'FAILS'}", *lines, f"Gate, contrastive training holds all eight at full strength: {'passes' if full else 'FAILS'}", ""]
    answer = dict(gates=dict(training=trained, full=full), factors={})
    for f in FAINT:
        sets = {k: "full" if k == "full" else f + k for k in WAYS}
        got = {g: {k: w[g, s, f] for k, s in sets.items()} for g in ("match", "rebuild")}
        for g, label in (("match", "contrastive"), ("rebuild", "autoencoder")):
            L.append(f"{f}, {label}: " + "; ".join(f"{WAYS[k]} {x['word']} ({x['count']} of 10, median {x['median']:.2f}, {x['length']} steps)" for k, x in got[g].items()))
        L.append(f"{f}, twins, median of the lower look: " + "; ".join(f"{WAYS[k]} {x['twin']:.2f}" for k, x in got["match"].items()))
        word, at = U.outside({k: x["word"] for k, x in got["match"].items()})
        both = U.compare(got["rebuild"][at]["word"], got["rebuild"]["full"]["word"]) if at else None
        L += [f"RULE 2, {f}: {word}" + (f", at {WAYS[at]}" if at else ""), *([f"RULE 3, {f}: {both}"] if at else []), ""]
        answer["factors"][f] = dict(rule2=word, at=at, rule3=both, settings=got)
    L.append("The other factors, how many of 10 hold them (contrastive / autoencoder)")
    for s in R.SETS:
        L.append(f"  {s:10s} " + ", ".join(f"{f} {w['match', s, f]['count']}/{w['rebuild', s, f]['count']}" for f in FACTORS))
    (R.HERE / "out").mkdir(exist_ok=True)
    (R.HERE / "out/rules.txt").write_text("\n".join(L) + "\n")
    (R.HERE / "out/rules.json").write_text(json.dumps(answer, indent=1))
    print("\n".join(L))
