"""Stage 492: the parts that are new, on made-up numbers and on saved group results.   python test492.py   (paths: env492.sh)"""
import json
from pathlib import Path

import numpy as np

import netlist
import other492 as B
import recount492 as R
import score487 as V
import score492 as X

rng, ok, HERE = np.random.default_rng(492), [], Path(__file__).resolve().parent


def right(name, good, what=""):
    ok.append(bool(good))
    print(("ok   " if good else "WRONG ") + name, what, flush=True)


# --- joining
n, people = 200, 300
one, two = [rng.normal(size=(people, 40)) * np.geomspace(9, .1, 40) + 3 for _ in range(2)], [rng.normal(size=(people, 70)) * np.geomspace(500, 5, 70) for _ in range(2)]
a, b = X.block(one, n, True), X.block(two, n, False)
j = X.joined(a, b)
right("a join is its two blocks side by side, turned: products between people are the sum", max(np.abs(x @ x.T - p @ p.T - q @ q.T).max() for x, p, q in zip(j, a, b)) < 1e-12)
right("both blocks weigh the same, whatever their size", max(abs(x[:n].var(0).sum() - 1) for x in (*a, *b)) < 1e-12)
right("the answers keep their own sizes, the others get one spread", np.ptp(a[0][:n].std(0)) > .1 and np.ptp(b[0][:n].std(0)) < 1e-12)
flat = X.block([q * 1000 for q in two], n, False)
right("the scale of a code does not matter", max(np.abs(p - q).max() for p, q in zip(flat, b)) < 1e-9)
own, chance = X.same_people(one, [x @ rng.normal(size=(40, 30)) + .5 * rng.normal(size=(people, 30)) for x in one])
i = rng.permutation(people)
gone, chance2 = X.same_people(one, [x[i] for x in one])
right("rows of the same people are told from exchanged ones", own > max(.05, chance) and not gone > max(.05, chance2), f"{own:.2f} against {chance:.2f}; exchanged {gone:.3f}")

# --- the same agreement
def path(low, top, points=7, draws=1001):
    agree = np.sort(rng.uniform(low, top, (points, draws)), axis=0)
    return [{"agree": g, "read": .33 - .05 * g + rng.normal(0, .001, draws)} for g in agree]


same, none = True, 0
for _ in range(40):
    p, q = path(.3, .8), path(.35, rng.choice([.6, .8]))
    got, mine = X.level(p, q), R.same_agreement(p, q)
    none += got is None
    same &= (got is None) == (mine is None) and (got is None or np.abs(got - mine).max() < 1e-12)
right("the reading at the same agreement: both programs, 40 made-up pairs", same and 0 < none < 40, f"{none} out of reach")
line = lambda agree, read: [{"agree": np.full(1001, a), "read": np.full(1001, r)} for a, r in zip(agree, read)]
low, high = line((.4, .6, .8), (.34, .32, .30)), line((.7, .8, .9), (.29, .28, .27))
right("the code that agrees less gets the step, the other stays as it is", np.allclose(X.level(low, high), .31 - .29) and np.allclose(X.level(high, low), .29 - .31))
right("how much of the step each needs", np.allclose(X.needed([*low, *line((.81, .82, .83, .84), (.3,) * 4)], [*high, *line((.91, .92, .93, .94), (.2,) * 4)]), (.175, 0)))
right("a code that never gets there: out of reach", X.level(line((.4, .5), (.3, .3)), high) is None and X.word(None) == "OUT OF REACH")
few = line((.4, .6, .8), (.34, .32, .30))
few[2]["agree"][[5, 9]] = few[1]["agree"][[5, 9]] = .5
right("one draw in a hundred may be out of reach, and counts against nobody", X.level(few, high) is not None and np.isfinite(X.level(few, high)).all() and np.allclose(X.level(few, high), R.same_agreement(few, high)))

# --- the other scan type's reader
from types import SimpleNamespace

import align474 as M
import bias304 as F

m, half = 150, np.arange(150) >= 70
turns = np.array_split(rng.permutation(m), 5)
p = SimpleNamespace(folds=[(np.sort(np.setdiff1d(np.arange(m), o)), np.sort(o)) for o in turns], held=half)
both, mine = rng.normal(size=(m, 6)), rng.normal(size=(2, m, 6))   # what both scan types show, and what each shows alone
load, draws = rng.normal(size=(12, 60)), F.weights(int(half.sum()), 5)
y = np.hstack([both @ rng.normal(size=(6, 8)), mine[0] @ rng.normal(size=(6, 8)), mine[1] @ rng.normal(size=(6, 8))])
y = (y - y.mean(0)) / y.std(0)
c = [np.hstack([both, mine[v]]) @ load + .3 * rng.normal(size=(m, 60)) for v in range(2)]
got = X.swapped(p, draws, y, [c] * 5, 512)
right("the other scan type's reader is stage 474's", max(np.abs(got[v] - (1 - M.swapped(p, draws, y, [c] * 5, v, 1 - v))).max() for v in range(2)) < 1e-9)
g = np.zeros(y.shape)
for fit, o in p.folds:
    g[o] = R.S.reader(R.S.alike(c[0], fit), R.S.alike(c[1], fit)[o], y, fit)
first = X.swapped(p, draws, y, [c] * 5, 60)[0][0]
second = R.S.explained(y[half], g[half], [np.arange(half.sum())])[0]
right("the second program's own one gives the same", np.abs(first - second).max() < 1e-6, f"{np.abs(first - second).max():.1e}")
k = np.stack([sum(M.gram(x, fit) for x in c) for fit, _ in p.folds])
usual = (1 - M.reading(p, draws, y, k, 120))[0]
right("detail that only one scan type shows: the usual reader reads it, the other scan type's doesn't", first[:8].mean() > .6 and usual[8:].mean() > .5 and first[8:].mean() < .05, f"shared {first[:8].mean():.2f}; own {usual[8:].mean():.2f} and {first[8:].mean():.2f}")

# --- the order of the numbers
mix = rng.normal(size=(20, 64))
old, new = rng.normal(size=(400, 20)) @ mix + rng.normal(size=(400, 64)), 5 * rng.normal(size=64) + 1.3 * rng.normal(size=(300, 20)) @ mix + rng.normal(size=(300, 64))
good, wrong = B.order(old, new), B.order(old, np.roll(new, 8, 1))
right("numbers in another order are told, whatever their means", good[0] > max(B.ALIKE, good[1]) and not wrong[0] > max(B.ALIKE, wrong[1]), f"{good[0]:.2f} against {wrong[0]:.2f}")

# --- the left-out errors inside studies
study = np.repeat([0, 1, 2], (14, 11, 9))
where, m = np.eye(3)[study], len(study)
x, y = rng.normal(size=(m, 60)), rng.normal(size=(m, 4))
x, y = (v - where @ np.linalg.lstsq(where, v, rcond=None)[0] for v in (x, y))
lam = 7.0
k = x @ x.T
h = k @ np.linalg.inv(k + lam * np.eye(m))
quick = (y - h @ y) / (1 - where @ (1 / where.sum(0)) - np.diag(h))[:, None]
slow = np.empty_like(y)
for i in range(m):
    on = np.delete(np.arange(m), i)
    w = where[on]
    mx, my = (np.linalg.lstsq(w, v[on], rcond=None)[0] for v in (x, y))
    zx, zy = x[on] - w @ mx, y[on] - w @ my
    beta = zx.T @ np.linalg.solve(zx @ zx.T + lam * np.eye(m - 1), zy)
    slow[i] = y[i] - where[i] @ my - (x[i] - where[i] @ mx) @ beta
right("the left-out error with a mean for each study is exact", np.abs(quick - slow).max() < 1e-10, f"{np.abs(quick - slow).max():.1e}")
sig = rng.normal(size=(300, 5))
st = np.repeat([0, 1], 150)
wh = np.eye(2)[st]
u, v = (sig @ rng.normal(size=(5, 80)) + .5 * rng.normal(size=(300, 80)) for _ in range(2))
fit, out = np.arange(0, 300, 1)[np.arange(300) % 5 > 0], np.arange(0, 300, 5)
u, v = (z - wh @ np.linalg.lstsq(wh[fit], z[fit], rcond=None)[0] for z in (u, v))
miss, spread = B.crossed(u, v, wh, fit, out)
best = 1 - np.var(.5 * rng.normal(size=9999)) / np.var(sig @ rng.normal(size=(5, 80)) + .5 * rng.normal(size=(300, 80)), 0).mean()
right("agreement inside studies is near what the world allows", .75 * best < 1 - miss.sum() / spread.sum() < best + .02, f"{1 - miss.sum() / spread.sum():.2f} of {best:.2f}")

# --- the words, from both programs
same, seen = True, {}
for _ in range(30000):
    d, shift = {}, rng.normal(0, .015)
    for q in ("2a", "2b", "2c", "3", "3, 2 mm regions", "4"):
        c = rng.normal(rng.normal(shift, .012), rng.choice([.001, .008]), 3)
        half = abs(rng.normal(0, .008, 2))
        d[q] = [float(c.mean()), float(c.mean() - half[0]), float(c.mean() + half[1]), c.tolist()] if q[0] == "3" or rng.random() > .03 else None
    other = {}
    for q in ("2a", "2b", "2c", "4"):
        c = rng.normal(rng.normal(shift, .012), rng.choice([.001, .008]), 3)
        half = abs(rng.normal(0, .008, 2))
        other[q] = None if d[q] is None else [float(c.mean()), float(c.mean() - half[0]), float(c.mean() + half[1]), c.tolist()]
    w = {q: X.both(X.word(v), X.seen(other[q])) if q in other else X.word(v) for q, v in d.items()}
    for q in other:
        seen.setdefault("other", set()).add(X.seen(other[q]))
    w["what follows"], w["where it comes from"] = X.follows(w["2b"], w["3"], w["2a"]), X.whence(w["2b"], w["2a"], w["2c"])
    same &= w == R.said_of(d, other)
    if d["2b"]:
        five = B.holds(d["2b"])
        same &= five == R.holds(d["2b"])
        seen.setdefault("5", set()).add(five)
    for q, v in w.items():
        seen.setdefault(q, set()).add(v)
right("both programs say the same words, 30,000 made-up outcomes", same)
right("every word can be said", [len(seen[q]) for q in ("2b", "3", "5", "other", "what follows", "where it comes from")] == [4, 3, 4, 4, 4, 4], str({q: len(v) for q, v in seen.items()}))
d = lambda v, lo, hi, *c: [v, lo, hi, list(c)]
for name, got, want in (
    ("+.012 [.006, .018] is not nothing", X.word(d(.012, .006, .018, .01, .012, .014)), "CAN'T TELL"),
    ("+.006 [.002, .011] is nothing worth having", X.word(d(.006, .002, .011, .005, .006, .007)), "NOTHING TO ADD"),
    ("one copy below 0", X.word(d(.02, .001, .04, .05, .02, -.01)), "CAN'T TELL"),
    ("a clear loss adds nothing", X.word(d(-.02, -.03, -.01, -.02, -.02, -.02)), "NOTHING TO ADD"),
    ("more at the same agreement, but nothing for the other scan type's reader", X.both("ADDS", X.seen(d(-.09, -.1, -.08, -.09, -.09, -.09))), "NOTHING TO ADD"),
    ("half the line for the other scan type's reader is enough", X.both("ADDS", X.seen(d(.009, .002, .016, .008, .009, .010))), "ADDS"),
    ("less than half the line is not", X.both("ADDS", X.seen(d(.007, .006, .008, .007, .007, .007))), "NOTHING TO ADD"),
    ("the other scan type's reader can't tell", X.both("ADDS", X.seen(d(.01, -.002, .022, .01, .01, .01))), "CAN'T TELL"),
    ("nothing at the same agreement stays nothing", X.both("NOTHING TO ADD", "SEEN"), "NOTHING TO ADD"),
    ("only the 2 mm regions add: can't tell", X.follows("NOTHING TO ADD", "ADDS", "ADDS"), "CAN'T TELL"),
    ("adds as they are, not where the scans agree", X.follows("NOTHING TO ADD", "ADDS", "NOTHING TO ADD"), "PARCELS ADD, BUT NOT WHERE THE SCANS AGREE"),
    ("out of reach decides nothing", X.follows("OUT OF REACH", "ADDS", "ADDS"), "CAN'T TELL"),
    ("only the 1 mm regions add, and more than the 2 mm ones", X.whence("ADDS", "NOTHING TO ADD", "ADDS"), "NOT SEEN AT 2 MM: IT CAN BE THE FINER SCANS"),
    ("only the 1 mm regions add, but not clearly more", X.whence("ADDS", "NOTHING TO ADD", "CAN'T TELL"), "REGIONS OR FINER SCANS: CAN'T TELL"),
):
    right(name, got == want, got)
z = rng.normal(size=(3, 1001))
e, f = V.over(z), R.three(list(z))
right("mean, interval and copies: both programs", max(abs(p - q) for p, q in zip((*e[:3], *e[3]), (*f[:3], *f[3]))) < 1e-12)

# --- what is run, and what was known
right("each code of a join is there, three copies", all(X.of(k) == (42, 1, 2) for k in X.JOINS if k != "NS") and set(X.TODO) >= {f"{k}{s}" for k, s in ((q, c) for q in ("NP", "NN", "NQ", "PP") for c in (42, 1, 2))} and {n for n, _ in R.todo()} <= set(X.TODO))
cols = X.columns()
right("every group of measures weighs 1, in its own place", all(abs(w.sum() - 1) < 1e-12 and len(w) == 516 for w in cols.values()) and all((w[253:506].sum() > .5) == (k in ("own", "faint") or "own parts" in k) for k, w in cols.items()), ", ".join(cols))
inputs = {x.split()[1] for f in ("inputs492.sha256", "inputs492b.sha256") for x in (HERE / f).read_text().splitlines()}
need = {f.format(s) for k, f in X.FILES.items() for s in X.of(k)} | {f"stage{481 if s == 42 else 487}/exports/{V.RUN.format('aimalign481_', s)}_step20000.npz" for s in X.SEEDS} | {f"runs/{V.RUN.format('aimalign481_', s)}/model_20000.pt" for s in X.SEEDS}
need |= {f"{'stage486' if s == 42 else f'stage487/s{s}'}/local/{f}.npz" for s in X.SEEDS for f in ("set_said", "trips/said_0", "trips/plain_0")} | {f"stage421/parts/{k}{s}.npz" for k in "rn" for s in X.SEEDS}
need |= {f"stage425/codes/r{s}.npz" for s in X.SEEDS} | {f"stage460/{q}/p{s}.npz" for q in ("codes", "parts") for s in X.SEEDS} | {"stage425/people.npz", "stage384/ids.npy"}
right("every file that is read has its checksum in the lists", need <= inputs, str(need - inputs))
right("part B runs the three networks of stage 487", [w["run"] for w in netlist.NET.values()] == [V.RUN.format("aimalign481_", s) for s in ("42", "1", "2")] and [w["saved"] for w in netlist.NET.values()] == ["stage481/exports", "stage487/exports", "stage487/exports"])
was, told = json.loads((HERE.parent / "stage487/back/answer.json").read_text())["values"], (HERE / "RULES.md").read_text()
t = lambda k, q: "(" + ", ".join(f"{was[f'{s}|{k}|0'][q]:.3f}".lstrip("0") for s in (42, 1, 2)) + ")"
right("the numbers known before are stage 487's and 421's", all(t(k, q) in told for k in ("said", "plain") for q in ("agree", "read")) and all("(" + ", ".join(f"{c:.3f}".lstrip("0") for c in json.loads((HERE.parent / "stage421/back/result.json").read_text())["arms"][k]["copies"]) + ")" in told for k in ("r_side", "n_side")), f"{t('said', 'agree')} {t('said', 'read')}")
print(f"{sum(ok)} of {len(ok)}" + (" ALL PASS" if all(ok) else " SOMETHING IS WRONG"))
