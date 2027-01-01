"""Stage 499: the parts that are new, on made-up numbers.   python test499.py   (paths: env499.sh)"""
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

os.environ |= {"S499_SMALL": "1", "S409_TRAIN": "560", "S476_TRIAL": "1"}   # the made-up world's small size
import score425 as S

rng, ok, HERE = np.random.default_rng(499), [], Path(__file__).resolve().parent


def right(name, good, what=""):
    ok.append(bool(good))
    print(("ok   " if good else "WRONG ") + name, what, flush=True)


# people of four made-up studies, for the second program, which opens them when it is loaded
here = Path(tempfile.mkdtemp())
study, names = np.repeat(np.arange(4), (90, 60, 40, 30)), [x for g in S.GROUPS for x in S.LIST[g]]
m = len(study)
both, own = rng.normal(size=(m, 6)), rng.normal(size=(2, m, 6))   # what both scan types show, and what each shows alone
kind = np.arange(len(names)) % 3   # volumes made of the first, of T1's own, of FLAIR's own
y = np.stack([[both, *own][k] @ rng.normal(size=6) + .2 * rng.normal(size=m) for k in kind], 1)
np.savez(here / "people.npz", rows=np.arange(m), study=study, y=y + rng.normal(size=(4, len(names)))[study], head=.1 * rng.normal(size=m), use=np.ones(len(names), bool), more=1 + .01 * rng.normal(size=(m, 2)), who_file="made up")
sys.argv = ["", str(here), str(here), str(here)]

import recount499 as Z
import score499 as F

X, B = F.X, F.B

# --- the step: stage 492's, lines from the training people, penalties from the others
n, more_, wide = 150, 70, 90   # training people, ADNI's others, numbers
X.W.N, on = n, np.arange(n, n + more_)
load = rng.normal(size=(12, wide))
s = rng.normal(size=(n + more_ + m, 8)) @ load[:8]
x = [s + rng.normal(size=(len(s), 4)) @ rng.normal(size=(4, wide)) + .7 * rng.normal(size=(len(s), wide)) + 3 for _ in range(2)]
middle = (x[0][:n] + x[1][:n]) / 2
x = [np.vstack([v[:n] + .5 * (middle - v[:n]), v[n:]]) for v in x]   # the training people known by heart
a = F.learned(x, on)
b = F.learned([np.vstack([v[: n + more_], 50 * rng.normal(size=(m, wide))]) for v in x], on)
right("nothing of the new people goes into the step", a.lam == b.lam and all(np.array_equal(F.after(a, t)[v][: n + more_], F.after(b, t)[v][: n + more_]) for v in range(2) for t in (.1, 1, 4)), f"penalties {a.lam}")
c = F.learned([np.vstack([v[:n], 3 + 9 * rng.normal(size=(more_, wide)), v[n + more_:]]) for v in x], on)
right("ADNI's other people choose the penalties", a.lam != c.lam, f"{a.lam}, with others who agree in nothing {c.lam}")
same = max(np.abs(p - q).max() for t, z in zip(F.TRIPS, Z.walked(x, n, on, F.TRIPS)) for p, q in zip(F.after(a, t), z))
right("both programs take the same step", same < 1e-6, f"{same:.1e} of a number's spread")
one, two = F.after(a, .7), F.after(F.learned([np.vstack([v[:-1], v[n:n + 1] + v[n + 1:n + 2] - v[:n].mean(0)]) for v in x], on), .7)
right("it is one fixed matrix: it changes a sum as it changes its parts", max(np.abs(q[-1] - p[n] - p[n + 1]).max() for p, q in zip(one, two)) < 1e-9)
right("trips to a goal: a straight line between two points, none if it is never reached", np.isclose(F.reached([.4, .5, .6, .7, .8, .85, .9], .55), .175) and F.reached([.4, .5, .6, .7, .8, .85, .9], .95) is None and F.reached([.4, .5, .6, .7, .8, .85, .9], .3) == 0)

# --- the other scan type's reader, against people left out one by one
import score260

grid, N_ = score260.GRIDS["wide"], 60
group = np.repeat(np.arange(3), (28, 20, 12))
W3 = np.eye(3)[group]
free = lambda v, k=slice(None): v - W3 @ np.linalg.lstsq(W3[k], v[k], rcond=None)[0]
s = rng.normal(size=(N_ + 15, 5))
lo = rng.normal(size=(5, 30))
raw = [s @ lo + .8 * rng.normal(size=(N_ + 15, 30)) for _ in range(2)]
goal = np.hstack([s @ rng.normal(size=(5, 4)) + rng.normal(size=(N_ + 15, 4)), np.tanh(2 * s[:, :2]), rng.normal(size=(N_ + 15, 2))])[:N_]   # straight, curved, nothing
learn, ask, goal = free(raw[0][:N_]), free(raw[1][:N_]), free(goal)
new = raw[1][N_:]
dist = lambda u, v: ((u[:, None] - v[None]) ** 2).sum(2)


def slowly(learn, ask, new, y):
    """The definition: every person is really left out, study means and all, and read from the other scan type."""
    keep, sums = [np.delete(np.arange(N_), i) for i in range(N_)], []
    parts = [[free(v, k) for v in (learn, ask, y)] for k in keep]
    for q in grid["ridge"]:
        sums.append(np.stack([p_[2][i] - p_[1][i] @ np.linalg.solve(p_[0][k].T @ p_[0][k] + q * np.eye(30), p_[0][k].T @ p_[2][k]) for i, (k, p_) in enumerate(zip(keep, parts))]))
    line = (np.array(sums) ** 2).sum(1).argmin(0)
    beta = np.stack([np.linalg.solve(learn.T @ learn + grid["ridge"][j] * np.eye(30), learn.T @ y[:, v]) for v, j in enumerate(line)], 1)
    miss, rest, out, best = np.stack([sums[j][:, v] for v, j in enumerate(line)], 1), y - learn @ beta, new @ beta, np.full(y.shape[1], np.inf)
    add = np.zeros_like(out)
    for g in grid["gammas"]:
        k0, k1, k2 = (np.exp(-g / 30 * dist(v, learn)) for v in (learn, ask, new))
        for q in grid["alphas"]:
            e = np.stack([miss[i] - k1[i, k] @ np.linalg.solve(k0[np.ix_(k, k)] + q * np.eye(N_ - 1), rest[k]) for i, k in enumerate(keep)])
            on_ = (e**2).sum(0) < best
            best[on_], add[:, on_] = (e**2).sum(0)[on_], (k2 @ np.linalg.solve(k0 + q * np.eye(N_), rest))[:, on_]
    return out + add


truth, share = slowly(learn, ask, new, goal), W3 @ (1 / W3.sum(0))
quick = F.by_the_other(np.vstack([learn, 0 * new]), np.vstack([ask, new]), goal, np.arange(N_), np.arange(N_, N_ + 15), share, grid)[0]
other = Z.swapped(learn, ask, new, goal, share)
right("the new reader does what its definition says, people really left out one by one, both programs", max(np.abs(quick - truth).max(), np.abs(other - truth).max()) < 1e-6, f"{np.abs(quick - truth).max():.1e}, {np.abs(other - truth).max():.1e}; spread of the guesses {truth.std():.2f}")

# --- what was wrong: after a step from few pairs (216 for 804 numbers) stage 492's settings can read the other scan type wrongly
import read384
import score486 as E
import world499 as W

(k, _), few = (sum(v) for v in W.sizes()), W.sizes()[0][0]
W.SHARED = np.r_[np.linspace(.93, .35, W.A), np.random.default_rng(1).permutation(np.linspace(.7, .45, W.B))]   # a harder world: the volumes need the badly shared patterns too
code_, shared, own_, place = W.networks("same")
g = np.random.default_rng([493, 42])
lay = g.standard_normal((292, 512)) * np.geomspace(1, .1, 292)[:, None] / 512 ** .5, np.zeros(292)
join = X.joined(X.block(X.L.turned(E.answers([E.trainers(c.astype(float), slice(0, few)) for c in code_["N", 42]], *lay)), few, True), X.block([c.astype(float) for c in code_["P", 42]], few, False))
on_ = np.arange(few, k)
join = [v[k:] for v in F.after(F.M.Step([F.M.scaled(v, on_) for v in join], on_, None, naive=True), 2)]
q = SimpleNamespace(where=np.eye(4)[place], study=place)
fit, out = S.folds(place)[0]
apart = lambda v: S.without(q.where, v, fit)
g, unit = np.random.default_rng([499, 7]), lambda v: v / v.std(0)
need = [unit(unit(shared[:, on]) * np.arange(1, on.stop - on.start + 1) ** -.25 @ g.standard_normal((on.stop - on.start, 30))) for on in (slice(0, W.A), slice(W.A, W.A + W.B))]
vol = apart((need[0] + 1.1 * need[1] + .95 * g.standard_normal(need[0].shape))[k:])
vol /= vol[fit].std(0)
z = [apart(v) for v in join]
z = [apart(v / v[fit].std(0)) for v in z]
r2 = lambda g: float((1 - ((vol[out] - g) ** 2).sum(0) / (vol[out] ** 2).sum(0)).mean())
u = z[0].copy()
u[out] = z[1][out]
was = r2(F.R.two_steps(F.R.ready(read384.kernel_of(u @ u.T, u.shape[1], fit, out, grid), q, fit, 0), vol[fit], grid["ridge"])[0])
now = r2(F.by_the_other(z[0], z[1], vol[fit], fit, out, F.R.own_share(q, fit), grid)[0])
right("where stage 492's settings read the other scan type wrongly, the new ones read it", was < -.5 and now > .03, f"stage 492's {was:+.2f}, the new {now:+.2f}")

# --- scoring the new people
p = S.People(here)
mix = rng.normal(size=(12, 70))
code = [np.hstack([both, own[v]]) @ mix + .3 * rng.normal(size=(m, 70)) + rng.normal(size=(4, 70))[study] for v in range(2)]
got = F.scored(p, code)
Z.Q.code_of = lambda name: np.stack(code)
mine = Z.reading("X0_0", None)
right("both programs read and count agreement alike", max(np.abs(got[k] - mine[q]).max() for k, q in (("agree", "agree"), (F.READ, "read"), (F.OTHER, "swap"))) < 1e-5, f"{max(np.abs(got[k] - mine[q]).max() for k, q in (('agree', 'agree'), (F.READ, 'read'), (F.OTHER, 'swap'))):.1e}")
old = B.X.W.numbers, B.S.People
B.X.W.numbers, B.S.People = (lambda O, name: code), (lambda O: p)
(here / "local/parts").mkdir(parents=True)
B.piece(here, "N42")
B.X.W.numbers, B.S.People = old
with np.load(here / "local/parts/N42.npz") as d:
    far = max(np.abs(got["agree"] - d["agree"]).max(), *(np.abs(got[f"read|{k}"] - d["side"] @ w).max() for k, w in S.weights(p).items()))
right("reading and agreement are part B's of stage 492", far < 1e-12, f"{far:.1e}")
i = B.exchanged(study)
gone = F.scored(p, [v[i] for v in code])
right("exchanged people read about nothing, by both readers", all(B.MIXED[0] < gone[k][0] < B.MIXED[1] + .01 for k in (F.READ, F.OTHER)), f"{gone[F.READ][0]:+.3f}, {gone[F.OTHER][0]:+.3f}")
lone, all_ = [], []
for k in (0, 1, 2):   # volumes that both scan types show, that T1 alone shows, that FLAIR alone shows
    q = SimpleNamespace(**vars(p))
    q.y, q.names, q.kind = p.y[:, kind == k], [v for v, w in zip(p.names, kind) if w == k], p.kind[kind == k]
    r = F.scored(q, code)
    all_.append(r[F.READ][0]), lone.append(r[F.OTHER][0])
right("detail that one scan type shows alone: the usual reader reads it, the other scan type's reader doesn't", min(all_) > .6 and lone[0] > .6 and max(lone[1:]) < .1, f"usual {', '.join(f'{v:.2f}' for v in all_)}; the other {', '.join(f'{v:.2f}' for v in lone)}")

# --- the words, from both programs
same, seen = True, {}
for _ in range(30000):
    d = {}
    for q in "123":
        shift = rng.normal(0, .015)
        for what in ("read", "swap"):
            c = rng.normal(rng.normal(shift, .008), rng.choice([.001, .008]), 3)
            half = abs(rng.normal(0, .008, 2))
            d[q, what] = [float(c.mean()), float(c.mean() - half[0]), float(c.mean() + half[1]), c.tolist()]
        if q != "3" and rng.random() < .03:
            d[q, "read"] = d[q, "swap"] = None
    w = {q: X.both(X.word(d[q, "read"]), X.seen(d[q, "swap"])) for q in "123"}
    c = rng.normal(-.015, .01)
    agree = [c, c - abs(rng.normal(0, .006)), c + abs(rng.normal(0, .006)), [c] * 3]
    w["3, agreement"] = F.keeps(agree)
    w["what follows"] = F.follows(w)
    v = {q: Z.word(d[q, "read"], d[q, "swap"]) for q in "123"}
    v["3, agreement"] = Z.keeps(agree)
    v["what follows"] = Z.last(v["1"], v["3"], v["3, agreement"])
    same &= v == w
    for q, x_ in w.items():
        seen.setdefault(q, set()).add(x_)
right("both programs say the same words, 30,000 made-up outcomes", same)
right("every word can be said", [len(seen[q]) for q in ("1", "2", "3", "3, agreement", "what follows")] == [4, 4, 3, 3, 4], str({q: len(v) for q, v in seen.items()}))
for name, got_, want in (("-.005 [-.009, -.001] keeps the agreement", F.keeps([-.005, -.009, -.001, []]), "KEEPS THE AGREEMENT"), ("-.012 [-.017, -.007] can't tell", F.keeps([-.012, -.017, -.007, []]), "CAN'T TELL"), ("-.03 [-.034, -.026] loses it", F.keeps([-.03, -.034, -.026, []]), "LOSES AGREEMENT")):
    right(name, got_ == want, got_)

# --- what is run, what is read, and what the rules quote
right("the second program counts every piece that has a word", set(Z.SETS) == {k for k in F.TODO if "other" not in k and k[0] == "N"})
inputs = {x.split()[1] for x in (HERE / "inputs499.sha256").read_text().splitlines()}
run = X.V.RUN.format("aimalign481_", "{}")
need = {f"stage492/local/set_{k}{s}.npz" for k in ("NP", "NN") for s in X.SEEDS} | {f"stage492b/local/{f}{k}.npz" for f in ("set_", "parts/") for k in [f"NP{s}" for s in X.SEEDS] + F.ASIS} | {"stage425/people.npz", "stage384/ids.npy", "stage492/local/people.npz", "stage492/answer.json"}
need |= {f for s in X.SEEDS for f in (X.FILES["P"].format(s), f"stage{481 if s == 42 else 487}/exports/{run.format(s)}_step20000.npz", f"runs/{run.format(s)}/model_20000.pt", f"stage425/codes/r{s}.npz", f"stage460/codes/p{s}.npz", f"stage492b/codes/k{s}.npz")}
right("every file that is read has its checksum in the list, and no other", need == inputs, str(need ^ inputs))
told, was = (HERE / "RULES.md").read_text() if (HERE / "RULES.md").exists() else "", json.loads((HERE.parent / "stage492/back/b/answer.json").read_text())
near = lambda x: f"{x:.3f}".lstrip("0")
rows = {"U": X.WORDS["U"], "N": X.WORDS["N"], "N+N'": "new network, two copies", "P": X.WORDS["P"], "N+P": "new network + 16 regions, 1 mm", "E": B.WORDS["E"]}
right("the numbers known before are those of stage 492, part B", all(re.search(rf"\| \**{re.escape(k)}\**[^|]*\| {near(was['readings'][v]['agreement'][0])} \| {near(was['readings'][v]['both kinds'][0])} \|", told) for k, v in rows.items()))
print(f"{sum(ok)} of {len(ok)}" + (" ALL PASS" if all(ok) else " SOMETHING IS WRONG"))
