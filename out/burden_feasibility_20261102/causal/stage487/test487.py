"""Stage 487: the parts that are new, on made-up numbers and on saved group results.   python test487.py"""
import json
from pathlib import Path

import numpy as np

import recount481 as C
import recount487 as R
import score481 as S
import score486 as M
import score487 as N

rng, ok, HERE = np.random.default_rng(487), [], Path(__file__).resolve().parent


def right(name, good, what=""):
    ok.append(bool(good))
    print(("ok   " if good else "WRONG ") + name, what, flush=True)


# --- copies
x = rng.normal(size=(3, 1001))
a, b = N.over(x), R.three([q for q in x])
right("mean, interval and copies: both programs", max(abs(p - q) for p, q in zip((*a[:3], *a[3]), (*b[:3], *b[3]))) < 1e-12)
wide = N.over(np.array([[0.0] * 1001, [1.0] * 1001, [2.0] * 1001]))
right("copies that differ widen the interval, though no person does", wide[1] < .4 and wide[2] > 1.6)

# --- the answers beside another code after the step
def path(top, n=7, draws=1001):
    agree = np.sort(rng.uniform(.3, top, (n, draws)), axis=0)
    return [{"agree": g, **{k: .33 - .05 * g + rng.normal(0, .001, draws) for k in S.PARTS}} for g in agree]


same = True
for _ in range(20):
    p = path(.8)
    said = {"agree": rng.uniform(.4, .6, 1001), **{k: rng.normal(.31, .01, 1001) for k in S.PARTS}}
    got = N.beside(said, p)
    there = said["read"] - C.reach(said["agree"], p)
    if np.isnan(there[0]) or np.isnan(there).sum() > .01 * 1001:
        same &= got is None
    else:
        there[np.isnan(there)] = np.nanmax(there)
        same &= got is not None and np.abs(got - there).max() < 1e-12
right("the reading at the answers' agreement: both programs", same)
low = path(.45)
right("a code that never gets there: out of reach", N.beside({"agree": np.full(1001, .6), **{k: np.full(1001, .31) for k in S.PARTS}}, low) is None and N.against(None) == "OUT OF REACH")
one = {"agree": np.full(1001, .5), "read": np.full(1001, .30), "own": np.zeros(1001), "faint": np.zeros(1001)}
two = [{"agree": np.full(1001, q), "read": np.full(1001, r), "own": np.zeros(1001), "faint": np.zeros(1001)} for q, r in ((.4, .32), (.6, .28))]
right("halfway between two points", np.allclose(N.beside(one, two), 0))

# --- the words, from both programs
same, seen = True, {}
for _ in range(30000):
    d = {}
    for q, spread in (("1a", .03), ("1b", .02), ("2", .012), ("3", .012)):
        c = rng.normal(rng.normal(.01 if q == "1b" else 0, spread), rng.choice([.001, .01]), 3)
        half = abs(rng.normal(0, spread / 2, 2))
        d[q] = [float(c.mean()), float(c.mean() - half[0]), float(c.mean() + half[1]), c.tolist()]
    for q in "23":
        if rng.random() < .05:
            d[q] = None
    w = {"1a": N.agrees(d["1a"]), "1b": N.more(d["1b"]), "both new copies by themselves": N.alone(d["1a"], d["1b"]), "2": N.against(d["2"]), "3": N.against(d["3"])}
    w["what follows"] = N.follows(w["1a"], w["1b"], w["both new copies by themselves"], w["2"])
    same &= w == R.said_of(d)
    for q, v in w.items():
        seen.setdefault(q, set()).add(str(v))
right("both programs say the same words, 30,000 made-up outcomes", same)
right("every word can be said", [len(seen[q]) for q in ("1a", "1b", "both new copies by themselves", "2", "3", "what follows")] == [3, 3, 2, 5, 5, 4], str({q: len(v) for q, v in seen.items()}))
d = lambda v, lo, hi, *c: [v, lo, hi, list(c)]
for name, got, want in (
    ("one new copy that reads only .010 more: can't tell yet", N.follows("KEPT", "READS MORE", N.alone(d(.04, .02, .06, .04, .04, .04), d(.03, .01, .05, .05, .01, .03)), "NO WORSE"), "CAN'T TELL YET"),
    ("one copy lower than the usual one: not LOWER by the rule", N.agrees(d(-.05, -.08, -.01, -.1, -.06, .01)), "CAN'T TELL"),
    ("three copies lower", N.agrees(d(-.05, -.08, -.01, -.05, -.05, -.05)), "LOWER"),
    ("hand-made task ahead", N.follows("KEPT", "READS MORE", True, "WORSE"), "IT HOLDS, THE HAND-MADE TASK IS NOT REPLACED"),
    ("everything holds", N.follows("KEPT", "READS MORE", True, "NO WORSE"), "IT HOLDS, USE IT IN PLACE OF THE HAND-MADE TASK"),
    ("reads no more", N.follows("KEPT", "NOT MORE", False, "BETTER"), "IT DOES NOT HOLD"),
):
    right(name, got == want)

# --- against saved group results
saved = json.loads((HERE.parent / "stage478/results/answer.json").read_text())
gap = max(max(abs(r - saved[f"{k}|"]["side"][3][c]), abs(g - saved[f"{k}|"]["agreement"][3][c])) for n, k in (("plain", "one"), ("detail", "detail")) for c, s in ((1, 1), (2, 2)) for r, g in [N.BEFORE[n, s]])
right("gate 3's numbers are stage 478's", gap < 1e-4, f"{gap:.1e}")
net, mine = (json.loads((HERE.parent / f).read_text())["protocol"] for f in ("stage481/back/net.json", "stage486/back/answer.json"))
both = N.joined(net, mine)
right("the protocol of seed 42's four codes is found", all(0 < both[f"{h.lower()}_protocol"]["sets"][n][h] < 1 for n in N.WORDS for h in ("T1", "FLAIR")), f"answers {both['t1_protocol']['sets']['said']['T1']:.2f}, code {both['t1_protocol']['sets']['new']['T1']:.2f}")
right("the answers are read at every point of the step", {t for n, t in N.TODO if n == "said"} == set(S.TRIPS) and M.times("said") == S.TRIPS)
print(f"{sum(ok)} of {len(ok)}" + (" ALL PASS" if all(ok) else " SOMETHING IS WRONG"))
