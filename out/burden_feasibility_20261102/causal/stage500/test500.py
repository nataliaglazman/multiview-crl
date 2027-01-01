"""Unit tests of stage 500 on made-up numbers. No scans.   bash runtest500.sh"""
import itertools
import sys

import numpy as np

import lists500 as N
import recount500 as R
import pairs476 as P

N.W.N = 300
R.TRAIN = 300
ok = []


def right(what, good, more=""):
    ok.append(bool(good))
    print("ok   " if good else "WRONG", what, more, flush=True)


def world(shared, people=420, regions=4, wide=400, seed=0, noise=1.0):
    """Two scan types' raw numbers; every region has its own shared patterns, plus size, which is shared by all."""
    rng = np.random.default_rng(seed)
    size, out = rng.normal(size=(people, 1)), [[], []]
    for _ in range(regions):
        f = rng.normal(size=(people, shared))
        for v in range(2):
            load = rng.normal(size=(shared, wide)) / shared**.5
            out[v].append(np.clip(f @ load + size @ rng.normal(size=(1, wide)) * .5 + noise * rng.normal(size=(people, wide)), -5, 5))
    return out


def chosen(blocks, n=300):
    """lists500.region without its files."""
    out = []
    for one, two in zip(*blocks):
        both = [P.places(np.asarray(x), n) for x in (one, two)]
        got = P.choose(both, n)
        told, _ = P.ask(both, n, got)
        s = got["strength"][: told[0].shape[1]]
        out.append((*[x * np.sqrt((s**2).mean()) for x in told], s, max(got["count"])))
    return out


raw = world(12)
regions = chosen(raw)
both, s = N.one_list([r[:3] for r in regions])
right("a list: the best shared first, equally loud in both scans, mean square 1", np.all(np.diff(s) <= 0) and all(np.allclose(x[:300].std(0), s, atol=1e-9) for x in both) and abs((s**2).mean() - 1) < 1e-12)
right("stage 481's own check takes the list", N.U.strengths(both, 300)[1]["scans apart"] <= 1e-6)
whole = P.choose([P.places(np.hstack(x), 300) for x in raw], 300)
right("region by region the pairs find more of what is shared inside regions than over the whole brain at once", sum(r[3] for r in regions) > 1.1 * max(whole["count"]), f"{sum(r[3] for r in regions):.1f} against {max(whole['count']):.1f}")
mix = np.random.default_rng(3).permutation(300)
one = [P.places(x, 300) for x in (raw[0][0], raw[1][0])]
z = one[1]["z"].copy()
z[:300] = z[:300][mix]
right("mixed-up pairs share almost nothing", max(P.choose([one[0], {**one[1], "z": z}], 300)["count"]) < .1 * regions[0][3])

small, share = N.loudest(both, 300, 40)
c = sum((x[:300] - x[:300].mean(0)).T @ (x[:300] - x[:300].mean(0)) for x in both)
e = np.linalg.eigvalsh(c)[::-1]
right("the loudest mixtures keep the most loudness that 40 numbers can", abs(share - e[:40].sum() / e.sum()) < 1e-9 and small[0].shape[1] == 40, f"{share:.3f}")
rng = np.random.default_rng(1)
many = [rng.normal(size=(420, 900)) * np.exp(-np.arange(900) / 200) for _ in range(2)]   # more numbers than twice the people: the other way round
wide, share = N.loudest(many, 300, 50)
c = sum((x[:300] - x[:300].mean(0)).T @ (x[:300] - x[:300].mean(0)) for x in many)
e, u = np.linalg.eigh(c)
same = [x @ u[:, ::-1][:, :50] for x in many]
right("the same with more numbers than people", abs(share - e[::-1][:50].sum() / e.sum()) < 1e-9 and np.allclose(np.abs(wide[0]), np.abs(same[0]), atol=1e-6))
right("then too both programs give the same columns, signs included", np.allclose(R.strongest(np.stack(many), 50), np.stack(wide), atol=1e-6))
right("few numbers are left as they are", N.loudest(both, 300, 5000)[0] is both)

few = [x[:, :30] for x in both]
j, share = N.join(few, small, 300)
right("a join holds both lists at equal loudness", both[0].shape[1] >= 30 and j[0].shape[1] == 70 and share == 1.0 and all(abs(x[:300, :30].var(0).sum() - 1) < 1e-9 and abs(x[:300, 30:].var(0).sum() - 1) < 1e-9 for x in j))

others = np.arange(300, 420)
goal = float(N.U.agree(N.L.turned(N.U.at(both, s, 1.0)), others)[0]) - 1e-9
now, how = N.turned_down(both, 300, others, goal)
right("turned down by the smallest step that agrees as well as wanted", how["t"] <= 1.0 and how["agreement at each t"][str(how["t"])] >= goal and all(v < goal for t, v in how["agreement at each t"].items() if float(t) < how["t"]), str(how["t"]))
try:
    N.turned_down(both, 300, others, 2.0)
    right("a list that can't agree as well as wanted is refused", False)
except SystemExit:
    right("a list that can't agree as well as wanted is refused", True)

x = np.stack(both)
mine = R.in_order(np.stack([np.hstack([r[v] for r in regions]) for v in range(2)]))
right("both programs put the regions' numbers in one order, equally loud ones too", np.allclose(mine / np.sqrt((mine[0, :300].var(0)).mean()), x, atol=1e-9) and len(np.unique(np.round(s, 9))) < len(s), f"{len(s) - len(np.unique(np.round(s, 9)))} ties")
a, b = R.quieter(x, how["t"]), N.U.at(both, s, how["t"])
right("both programs turn down alike", a.shape[2] == b[0].shape[1] and np.allclose(a, np.stack(b), atol=1e-9))
gram = lambda q: np.stack([(y - y[:300].mean(0)) @ (y - y[:300].mean(0)).T for y in q])
right("both programs keep the same mixtures, column by column, signs included", np.allclose(R.strongest(x, 40), np.stack(small), atol=1e-7 * np.abs(small[0]).max()))
flat = np.stack([rng.normal(size=(420, 60)) @ rng.normal(size=(60, 700)) for _ in range(2)])
flat[1] = flat[0] + .1 * flat[1]
N.W.N = R.TRAIN = 50   # fewer training people than numbers asked for: only as many mixtures as they can tell apart
a, b = R.strongest(flat), np.stack(N.loudest(list(flat), 50)[0])
N.W.N = R.TRAIN = 300
right("with too few people for 512 mixtures both programs stop at the same number", a.shape == b.shape and a.shape[2] == 98 and np.allclose(a, b, atol=1e-6 * np.abs(b).max()), str(a.shape[2]))
right("both programs join alike", np.allclose(gram(np.concatenate([R.even(np.stack(few)), R.even(np.stack(small))], 2)), gram(j), atol=1e-9))

geo = np.full((8, 8, 8), -1, np.int16)
geo[1:7, 1:7, 1:7] = 0
geo[4:7, 1:7, 1:7] = 1


class Net:
    shape, box = (8, 8, 8), (slice(0, 8), slice(2, 8), slice(0, 8))
    keep = __import__("torch").ones(4 * 3 * 4, dtype=__import__("torch").bool)


at, outside = N.where(Net, geo)
want = np.array([[a >= 4 for _ in range(3) for _ in range(4)] for a in range(0, 8, 2)]).ravel()
right("every place gets its region, or the nearest one", np.array_equal(at.astype(bool), want) and outside == 4 * 3 * 4 - 3 * 3 * 3, f"{outside} outside")

rng, same, seen = np.random.default_rng(2), True, {}
for _ in range(30000):
    d = {}
    for q in "123":
        for k, at0, wide in (("read", .010, .012), ("swap", .006, .008)):
            v0, half = rng.normal(at0, wide), np.abs(rng.normal(0, wide / 2, 2))
            d[q, k] = None if rng.random() < .03 else (v0, v0 - half[0], v0 + half[1])
    w = {"1 (i)": N.first_half(d["1", "read"]), "1 (ii)": N.second_half(d["1", "swap"]), "2": N.regions(d["2", "read"]), "3 (i)": N.first_half(d["3", "read"]), "3 (ii)": N.second_half(d["3", "swap"])}
    w["what follows"] = N.follows(w["1 (i)"], w["1 (ii)"], w["2"])
    same &= w == R.said_of(d)
    for k, q in w.items():
        seen.setdefault(k, set()).add(q)
right("both programs say the same words, 30,000 made-up outcomes", same)
right("every word can be said", [len(seen[k]) for k in ("1 (i)", "1 (ii)", "2", "what follows")] == [3, 3, 2, 4], str(seen["what follows"]))
print(f"{sum(ok)} of {len(ok)}" + (" ALL PASS" if all(ok) else " SOMETHING IS WRONG"))
sys.exit(not all(ok))
