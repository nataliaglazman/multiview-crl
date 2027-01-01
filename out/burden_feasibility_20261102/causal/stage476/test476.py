"""Stage 476: the maths and the card's versions against slow, direct ones, on made-up numbers and scans."""
import numpy as np
import torch

import local418 as D
import look418 as K
import pairs476 as P
import random418 as R

rng, ok = np.random.default_rng(5), []


def right(name, good, what=""):
    ok.append(bool(good))
    print(("ok   " if good else "WRONG ") + name, what, flush=True)


# made-up people: 30 shared directions of falling strength, more numbers than people, noise and unshared directions on top
n, m, p, shared = 400, 200, 3000, 30
s, w = rng.normal(size=(n + m, shared)), np.linspace(1.5, .3, shared)
x = [(s * w @ rng.normal(size=(shared, p)) + rng.normal(size=(n + m, 40)) @ rng.normal(size=(40, p)) + 6 * rng.normal(size=(n + m, p))).astype(np.float32) for _ in range(2)]
x = [((y - y[:n].mean(0)) / y[:n].std(0)).astype(np.float32) for y in x]
both = [P.places(y, n) for y in x]
right("places keep all products", max(np.abs(b["z"] @ b["z"][:n].T - (y - b["middle"]) @ (y[:n] - b["middle"]).T).max() for b, y in zip(both, x)) < 1e-3)

# regularised pairs on the places = on the numbers themselves
rows, alpha = np.arange(0, 320), 1.0
a = P.Pairs(both, rows).at(alpha)
c = [y[rows].astype(np.float64) - y[rows].mean(0) for y in x]
lam = [alpha * b["size"].mean() for b in both]
g = [y @ y.T / len(rows) for y in c]
half = []
for k, l in zip(g, lam):   # (S + l)^-1/2 through products between people
    e, u = np.linalg.eigh(k)
    half.append((np.maximum(e, 0), u, l))
top = [u * np.sqrt(e / (e + l)) for e, u, l in half]
direct = np.linalg.svd(top[0].T @ top[1], compute_uv=False)
z = [b["z"][rows] - b["z"][rows].mean(0) for b in both]
mine = ((z[0] @ a[0]) * (z[1] @ a[1])).mean(0)
right("the pairs are those of the numbers themselves", np.abs(np.sort(mine)[::-1][:50] - direct[:50]).max() < 1e-6, f"largest gap {np.abs(np.sort(mine)[::-1][:50] - direct[:50]).max():.1e}")

right("falling() is the closest falling line", np.allclose(P.falling([.9, .5, .7, .1, .2, -.3]), [.9, .6, .6, .15, .15, 0]))
got = P.choose(both, n)
t, turn = P.ask(both, n, got)
kept, strong = t[0].shape[1], got["strength"]
right("strengths fall to nothing beyond what is shared", strong[0] > .8 and strong[shared + 15:].max() < .1, f"held back {got['alpha']:.2f}, kept {kept}, strengths 1, 15, 30, 60: {strong[0]:.2f} {strong[14]:.2f} {strong[29]:.2f} {strong[59]:.2f}")
right("the penalty is not at the upper end, and flat at the lower one", got["edge"] != "high" and abs(got["count"][0] - got["count"][1]) < .2, f"{got['count'][0]:.2f} {got['count'][1]:.2f}")
right("mean spread 1, and the strengths' order", all(abs((y[:n].var(0)).mean() - 1) < 1e-9 for y in t) and np.all(np.diff(t[0][:n].std(0)) < 1e-9))
r = P.alike(t[0][n:], t[1][n:])
right("the same number means the same in both scans, in new people", r[:10].min() > .6, f"first ten {r[:10].min():.2f} or more")
seen = P.choose(both, n, np.arange(n, n + m))
right("choosing on others gives much the same", abs(np.log10(seen["alpha"] / got["alpha"])) <= .51, f"{seen['alpha']:.2f} and {got['alpha']:.2f}")
q = [P.matrix(y, n, b, w) for y, b, w in zip(x, both, turn)]
right("the matrix gives the same numbers", max(np.abs((y - b["middle"]) @ w - v).max() for y, b, w, v in zip(x, both, q, t)) < 1e-3)
no = [both[0], {**both[1], "z": both[1]["z"][np.r_[rng.permutation(n), n:n + m]]}]
none = P.choose(no, n)
right("pairs mixed up: nothing shared", max(none["count"]) < 3 and none["strength"][5:].max() < .2, f"{max(none['count']):.2f} against {max(got['count']):.1f}")

# the card's random filters against random418.maps (scipy), on made-up scans whose brain touches one side of the box
device = "cuda" if torch.cuda.is_available() else "cpu"
size, people, train = (48, 40, 44), 60, 50
K.N_FIT = train
grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, k) for k in size], indexing="ij"))
brain = (grid[0] ** 2 / 1.1 + (grid[1] / .8) ** 2 + (grid[2] / .85) ** 2 < 1)
from scipy.ndimage import gaussian_filter
scans = np.stack([gaussian_filter(rng.normal(size=size), 1.2) * 4 * brain + brain for _ in range(people)]).astype(np.float32)
(at, flat), = K.flat([scans])
seen, plain = [], D.T.scaled
D.T.scaled = lambda y: (seen.append((y[:train].mean(0, dtype=np.float64), np.maximum(y[:train].std(0, dtype=np.float64), np.percentile(y[:train].std(0, dtype=np.float64), K.LOW)))), plain(y))[1]
y = R.maps(at, flat, size, {"r1": (1, True)})["r1"]
D.T.scaled = plain
d = dict(kind="random", shape=np.array(size), brain=at[K.spreads(flat)[0]], filters=R.filters(1), average=np.concatenate([a for a, _ in seen]), spread=np.concatenate([b for _, b in seen]), middle=np.zeros(y.shape[1]), matrix=np.eye(y.shape[1], dtype=np.float32)[:, ::37])
card = P.Random(d).to(device)(torch.from_numpy(scans)[:, None].to(device)).cpu().numpy()
gap = np.abs(card - y[:, ::37]).max()
right("the card's random filters are scipy's", gap < 2e-2 and np.corrcoef(card.ravel(), y[:, ::37].ravel())[0, 1] > .99999, f"largest gap {gap:.1e} of a spread, {y.shape[1]} numbers")

# the card's inner layer against the saved network's own modules
net = torch.nn.Sequential(torch.nn.Conv3d(1, 6, 4, 2, 1), torch.nn.GELU(), torch.nn.Conv3d(6, 9, 4, 2, 1), torch.nn.GELU())
cube = torch.from_numpy(rng.normal(size=(5, 1, 48, 48, 48)).astype(np.float32))
share = rng.random((7, 12**3)).astype(np.float32)
with torch.no_grad():
    want = (net(cube).flatten(2) @ torch.from_numpy(share).T).transpose(1, 2).flatten(1).numpy()
s = net.state_dict()
d = dict(kind="inner", shape=np.array((48,) * 3), w0=s["0.weight"], b0=s["0.bias"], w1=s["2.weight"], b1=s["2.bias"], share=share, average=np.zeros(63), spread=np.full(63, 1e4), middle=np.zeros(63), matrix=np.eye(63) * 1e4)
right("the card's inner layer is the network's", np.abs(P.Inner(d)(cube).numpy() - want).max() < 1e-2 * np.abs(want).max())
right("nothing of them is trained or saved", not list(P.Inner(d).parameters()) and not P.Inner(d).state_dict())
print(f"{sum(ok)} of {len(ok)} right")
raise SystemExit(not all(ok))
