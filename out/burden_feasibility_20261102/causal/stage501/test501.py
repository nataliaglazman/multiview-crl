"""Stage 501: tests on made-up numbers, with planted faults. No scan and no network is read, only the list of the public scans (who was scanned where).   python test501.py"""
import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import recount501 as T
import steady501 as M

rng, ok, HERE = np.random.default_rng(501), [], Path(__file__).resolve().parent
C, K = tuple(M.LINES), 60


def right(name, good):
    ok.append(bool(good))
    print(("ok   " if good else "WRONG ") + name, flush=True)


# --- 1. the words ---------------------------------------------------------------------------------------------------------
pair = lambda v, half, raw=None, cohort=None: {"standard": [v, v - half, v + half], "raw": [v if raw is None else raw], "cohort": [v if cohort is None else cohort]}
own = {"standard": .1, "raw": .1, "cohort": .1}
word = lambda v, half, copies=None, **k: M.word(pair(v, half, **k), own, copies or [v] * 3, .01)
right("clearly less: LOWER; clearly more: HIGHER", (word(-.02, .005), word(.02, .005)) == ("LOWER", "HIGHER"))
right("the whole interval within the line: AS STEADY, also when it lies off 0", (word(.002, .005), word(-.006, .003)) == ("AS STEADY", "AS STEADY"))
right("a wide interval round 0: UNRESOLVED, never a tie", word(0, .02) == "UNRESOLVED")
right("certain, but by less than the line: UNRESOLVED, not LOWER", word(-.008, .004) == "UNRESOLVED")
right("one other scaling disagrees: UNRESOLVED", (word(-.02, .005, raw=.001), word(-.02, .005, cohort=.001), word(.02, .005, raw=-.001)) == ("UNRESOLVED",) * 3)
right("one copy disagrees: UNRESOLVED", (word(-.02, .005, [-.03, -.031, .001]), word(.002, .005, [.013, -.004, -.003])) == ("UNRESOLVED",) * 2)
right("a tie needs both other scalings within a tenth of the network's own", word(.002, .005, raw=.011) == "UNRESOLVED")
W3 = ("LOWER", "AS STEADY", "HIGHER", "UNRESOLVED")
want = {("LOWER", "LOWER"): "THE NETWORK IS STEADIER", ("AS STEADY", "AS STEADY"): "THE FORMULA IS AS STEADY", ("HIGHER", "HIGHER"): "THE FORMULA IS STEADIER", ("LOWER", "HIGHER"): "MIXED",
        ("LOWER", "AS STEADY"): "THE NETWORK IS STEADIER IN PART", ("LOWER", "UNRESOLVED"): "THE NETWORK IS STEADIER IN PART", ("HIGHER", "AS STEADY"): "THE FORMULA IS STEADIER IN PART",
        ("HIGHER", "UNRESOLVED"): "THE FORMULA IS STEADIER IN PART", ("AS STEADY", "UNRESOLVED"): "CAN'T TELL", ("UNRESOLVED", "UNRESOLVED"): "CAN'T TELL"}
right("every pair of words has its outcome, in both programs", all(f(a, b) == want.get((a, b), want.get((b, a))) for f in (M.overall, T.final) for a in W3 for b in W3))
same, seen = True, set()
for _ in range(20000):
    c = C[rng.integers(4)]
    v, half, r, h = rng.normal(0, .015), abs(rng.normal(0, .01)), rng.normal(0, .015), rng.normal(0, .015)
    p, q = pair(v, half, r, h), (v + rng.normal(0, .004, 3)).tolist()
    a, b = M.word(p, own, q, M.LINES[c]), T.say(c, p["standard"], r, h, .1, .1, q)
    same, seen = same and a == b, seen | {a}
right("20,000 random cases: both programs say the same, and every word comes up", same and seen == set(W3))

# --- 2. a made-up world in the design of the real repeat scans, from numbers to words, through both programs ---------------------
public = M.A.scans.scans()[2]
rows = {t: [r for r in public if r["view"] == t] for t in T.TYPES}
groups = {t: T.together([(r["set"], r["subject"], r["condition"], r["repeat"]) for r in q]) for t, q in rows.items()}
theirs = {t: M.A.grouping(public, t) for t in T.TYPES}
right("both programs put the same scans together", all(np.array_equal(theirs[t][c][0], groups[t][c][0]) for t in T.TYPES for c in theirs[t]) and
      [len(groups["t1"][c][0]) for c in C] == [20, 147, 9, 141] and set(groups["flair"]) == {"scanner", "repeat"})
size = np.linspace(2, .3, K)
HOW = {"standard": .02, "headmotion1": .085, "headmotion2": .125}   # movement; between scanners and visits below
noise = {t: np.stack([rng.normal(size=K) * np.sqrt(HOW.get(r["condition"], .1 if r["repeat"] == "1" else .04)) for r in rows[t]]) for t in T.TYPES}
person = {t: {w: rng.normal(size=K) for w in sorted({r["subject"] for r in rows[t]})} for t in T.TYPES}
adni, power = rng.normal(size=(2, 272, K)), np.random.default_rng(484).uniform(-.3, .3, (2, 272))


def numbers(f, own=0.0, faint=False):
    """Numbers of all scans: people + f x what the scan changes + this copy's own scatter; with the study's fixed turn."""
    q = np.linalg.qr(np.random.default_rng(398).standard_normal((K, K)))[0]
    much = np.where(np.arange(K) < K - 10, 0, f * np.sqrt(K / 10)) if faint else f
    held = [(x + own * rng.normal(size=x.shape)) * size @ q for x in adni]
    scans = [(np.stack([person[t][r["subject"]] for r in rows[t]]) + much * noise[t] + own * rng.normal(size=noise[t].shape)) * size @ q for t in T.TYPES]
    return np.stack(held), np.stack([h + .05 * p[:, None] * size @ q for h, p in zip(held, power)]), scans


def both(formula, copies):
    x = {"formula": formula, **{f"answers {s}": c for s, c in zip(M.SEEDS, copies)}, "usual": formula, **{f"code {s}": c for s, c in zip(M.SEEDS, copies)}}
    m = {n: M.R.measure(*q, public, power) for n, q in x.items()}
    pair = M.against([m["formula"]], [m[f"answers {s}"] for s in M.SEEDS])
    old, M.GROUPS = M.GROUPS, {"1 to 10": (0, 10), "11 to 50": (10, 50), "51 to 150": (50, 60), "none": (0, 60)}
    parts = {"answers": M.mean_of([M.by_number(c[0], c[2], public)[0] for c in copies]), "formula": M.by_number(formula[0], formula[2], public)[0]}
    M.GROUPS = old
    own = {n: {c: {k: [float(m[q]["far"][c][k].mean()) for q in m if q.split()[0] == n] for k in M.SCALINGS} for c in C} for n in ("usual", "code", "answers", "formula")}
    first = {"own": own, "answers minus formula": pair, "by number": parts}
    second = T.count({n: {t: (q[0][v], q[2][v]) for v, t in enumerate(T.TYPES)} for n, q in x.items()}, groups)
    return first, second


for name, f, words in (("the network passes on 30% less of the change", .7, "THE NETWORK IS STEADIER"), ("as much", 1, "THE FORMULA IS AS STEADY"), ("30% more", 1.3, "THE FORMULA IS STEADIER")):
    a, b = both(numbers(1), [numbers(f, .02) for _ in M.SEEDS])
    pair = a["answers minus formula"]
    far = max(abs(p - q) for c in C for k in M.SCALINGS for p, q in zip(pair[c][k], b["conditions"][c][k]))
    far = max([far] + [abs(p - q) for n in a["own"] for c in C for k in M.SCALINGS for p, q in zip(a["own"][n][c][k], b["own"][n][c][k])])
    right(f"made-up world, {name}: {pair['overall']}, {pair['scanner']['standard'][0]:+.3f} and {pair['motion']['standard'][0]:+.3f}; both programs {far:.0e} apart",
          pair["overall"] == b["overall"] == words and far < 1e-9 and all(pair[c]["word"] == b["conditions"][c]["word"] for c in C))
    if f == .7:
        lower, again = a, b
x = numbers(1, faint=True)
q = np.linalg.qr(np.random.default_rng(398).standard_normal((K, K)))[0]
second = lambda held, scans: T.how_far({t: (held[v], scans[v]) for v, t in enumerate(T.TYPES)}, groups)["scanner"]["standard"].mean()
first = lambda held, scans: M.R.measure(held, held, scans, public, power)["far"]["scanner"]["standard"].mean()
z = numbers(1)
found = [abs(second(a, b) - first(*c[::2])) for a, b, c in ((x[0], x[2], x), (z[0], z[2], z), (x[0] @ q.T, [y @ q.T for y in x[2]], x), (z[0] * 1.02, z[2], z), (z[0][:, :136], z[2], z))]
right(f"planted faults in one program only are seen: the fixed turn left out ({found[2]:.0e}), people 2% too far apart ({found[3]:.0e}), half of the people ({found[4]:.0e})", max(found[:2]) < 1e-9 and min(found[2:]) > T.CLOSE)

# --- 3. which numbers move -----------------------------------------------------------------------------------------------------
M.GROUPS, old = {"first 50": (0, 50), "last 10": (50, 60)}, M.GROUPS
x = numbers(1, faint=True)
got, each = M.by_number(x[0], x[2], public)
right("only the 10 faintest numbers move: found, before the turn", got["moves"]["scanner"]["first 50"] < 1e-9 < .3 < got["moves"]["scanner"]["last 10"] and abs(got["share of all movement"]["motion"]["last 10"] - 1) < 1e-9)
right("the shares of the variance between people add up to 1", abs(sum(got["share of the variance between people"].values()) - 1) < 1e-9)
two = T.groups_of_numbers({t: (x[0][v], x[2][v]) for v, t in enumerate(T.TYPES)}, groups, "scanner")
right("the second program finds the same", abs(two[0] - each["scanner"][:10].mean()) < 1e-9 and abs(two[2] - each["scanner"][50:].mean()) < 1e-9)
M.GROUPS = old

# --- 4. the formula, two ways, on small made-up scans; planted faults ---------------------------------------------------------------
import pairs476
import torch

shape = (30, 34, 28)
where = np.stack(np.meshgrid(*(np.linspace(-1, 1, n) for n in shape), indexing="ij"))
brain = [np.flatnonzero((where**2).sum(0).ravel() < r) for r in (.75, .7)]
filters = rng.normal(size=(12, 3, 3, 3)).astype(np.float32)
filters -= filters.mean((1, 2, 3), keepdims=True)
folder = Path(tempfile.mkdtemp())
scans = np.array([np.where((where**2).sum(0) < .8, 1 + s * where[0] + np.random.default_rng(i).normal(size=shape), 0) for i, s in enumerate((.5, 1, 2))], np.float32)


def made(name, **change):
    d = {"ids": "made up"}
    for v in range(2):
        one = np.zeros(1, np.float32)
        d |= {f"kind_{v}": "random", f"shape_{v}": np.array(shape), f"brain_{v}": brain[v], f"filters_{v}": filters}
        net = pairs476.Random({"kind": "random", "shape": np.array(shape), "brain": brain[v], "filters": filters, "average": one, "spread": one + 1, "middle": one, "matrix": one[:, None]})
        raw = net.numbers(torch.as_tensor(scans)[:, None]).numpy()
        d |= {f"average_{v}": raw.mean(0), f"spread_{v}": raw.std(0) / 5, f"middle_{v}": raw.mean(0) * 0 + .1, f"matrix_{v}": np.random.default_rng(v).normal(size=(raw.shape[1], 292)).astype(np.float32) / 50}
    np.savez(folder / name, **(d | change))
    return folder / name, d


path, d = made("asked.npz")
first = M.turned([net(torch.as_tensor(scans)[:, None]).numpy() for net in pairs476.load(path)[0]])
apart = lambda file, scans=scans: max(float(np.abs(T.Formula(t, file)(scans) - first[v]).max() / first[v].std()) for v, t in enumerate(T.TYPES))
good = apart(path)
right(f"the formula made in two ways: {good:.0e} of its spread apart", good < 1e-4)
faults = {"the filters turned round": {f"filters_{v}": filters[:, ::-1, ::-1, ::-1] for v in (0, 1)}, "T1's and FLAIR's sums swapped": {"brain_0": brain[1], "brain_1": brain[0]} | {f"{k}_{v}": d[f"{k}_{1 - v}"] for k in ("average", "spread", "middle", "matrix") for v in (0, 1)},
          "a brain one voxel off": {f"brain_{v}": brain[v] for v in (0, 1)}, "another spread": {f"spread_{v}": d[f"spread_{v}"] * 1.05 for v in (0, 1)}}
for name, change in faults.items():
    far = apart(made("fault.npz", **change)[0], np.roll(scans, 1, 1) if "voxel" in name else scans)
    right(f"planted fault, {name}: seen ({far:.0e})", far > 100 * max(good, 1e-6))
raw = T.Formula("t1", path).raw(scans[0])
right("made-up scans reach the cut at five spreads", (np.abs((raw - d["average_0"]) / d["spread_0"]) > 5).mean() > .001)

# --- 5. nothing of the formula on a repeat scan before the freeze; nothing after a change --------------------------------------------
shut = folder / "shut"
shut.mkdir()
for f in ("steady501.py", "recount501.py", "env501.sh"):
    shutil.copy(HERE / f, shut)


def refused(call):
    r = subprocess.run([sys.executable, "-c", call], cwd=shut, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": f"{shut}:" + __import__("os").environ["PYTHONPATH"]})
    return r.returncode != 0 and "REFUSED" in r.stderr + r.stdout


def freeze(rules):
    (shut / "RULES.md").write_text(rules)
    (shut / "frozen.sha256").write_text("".join(f"{hashlib.sha256((shut / f).read_bytes()).hexdigest()}  {f}\n" for f in ("RULES.md", "steady501.py", "recount501.py")))
    (shut / "frozen_at.txt").write_text("now\n")


CALLS = ("import steady501 as m; m.frozen()", "import recount501 as t; t.stop_unless_frozen()")
(shut / "RULES.md").write_text("expected: this\n")
right("not frozen: refused, also when only one part is asked for", all(map(refused, (*CALLS, "import steady501 as m; m.formula('t1', 'repeats', 0)", "import steady501 as m; m.formula('t1', 'changed', 0)"))))
freeze("expected: this\n")
right("frozen: let through", not any(map(refused, CALLS)))
freeze(f"expected: {M.BLANK}\n")
right("frozen without an expectation: refused", all(map(refused, CALLS)))
freeze("expected: this\n")
(shut / "RULES.md").write_text("expected: that\n")
right("the rules changed after the freeze: refused", all(map(refused, CALLS)))

# --- 6. the comparisons see planted faults -------------------------------------------------------------------------------------------
mine = {"own": again["own"], "conditions": again["conditions"], "overall": again["overall"], "groups": {n: {c: [1., 2., 3., 4.] for c in M.MAIN} for n in ("answers", "formula")}}
other = {"own": lower["own"], "answers minus formula": lower["answers minus formula"], "by number": {n: {"moves": {c: dict(zip("abcd", (1., 2., 3., 4.))) for c in M.MAIN}} for n in ("answers", "formula")}}
passes = lambda o: (lambda f, p, w: f <= T.CLOSE and p <= T.CLOSE_GROUPS and w)(*T.compare(mine, o))
right("the second program agrees with itself", passes(other))


def planted(change):
    o = copy.deepcopy(other)
    change(o)
    return not passes(o)


right("planted faults are seen: a value .001 off, a copy .001 off, an interval's end, another word, another outcome, a group of numbers", all(map(planted, (
    lambda o: o["own"]["formula"]["scanner"]["standard"].__setitem__(0, o["own"]["formula"]["scanner"]["standard"][0] + .001), lambda o: o["own"]["answers"]["motion"]["raw"].__setitem__(2, o["own"]["answers"]["motion"]["raw"][2] - .001),
    lambda o: o["answers minus formula"]["motion"]["standard"].__setitem__(2, o["answers minus formula"]["motion"]["standard"][2] + .001), lambda o: o["answers minus formula"]["repeat"].update(word="MIXED"),
    lambda o: o["answers minus formula"].update(overall="CAN'T TELL"), lambda o: o["by number"]["formula"]["moves"]["motion"].update(d=4.01)))))
there = {"a": {"t1": [.1, .2], "flair": [.3, .4]}, "word": "LOWER", "n": 20}
right("the gates' comparison: the same is 0 apart; T1 and FLAIR swapped, another word, a missing entry are seen", M.apart(there, copy.deepcopy(there)) == 0 and abs(M.apart(there, there | {"a": {"t1": [.3, .4], "flair": [.1, .2]}}) - .2) < 1e-12
      and M.apart(there, there | {"word": "HIGHER"}) == np.inf and M.apart(there, {"a": there["a"], "n": 20}) == np.inf and M.apart(there, there | {"n": 19}) == np.inf)
shutil.rmtree(folder)
print(f"{sum(ok)} of {len(ok)}" + (" ALL PASS" if all(ok) else " SOMETHING IS WRONG"))
sys.exit(0 if all(ok) else 1)
