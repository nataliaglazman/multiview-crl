"""Stage 503: the parts that are new, on made-up numbers. Processor only.   python test503.py"""
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

import aim418
import local415
import recount481 as C
import recount503 as R
import run503 as G
import score503 as N

rng, ok, told = np.random.default_rng(503), [], []
torch.manual_seed(503)


def right(name, good, what=""):
    ok.append(bool(good))
    print(("ok   " if good else "WRONG ") + name, what, flush=True)


# --- the draws
draws = [G.drawn(42, k, 32) for k in range(1, 4001)]
share, partner = np.array([d[0] for d in draws]), np.stack([d[1] for d in draws])
right("nobody is their own partner, and everybody is a partner once", not (partner == np.arange(32)).any() and (np.sort(partner, 1) == np.arange(32)).all())
right("shares are uniform", 0 < share.min() and share.max() < 1 and max(abs(np.quantile(share, q) - q) for q in (.1, .25, .5, .75, .9)) < .03, f"mean {share.mean():.3f}, under .1 or over .9: {((share < .1) | (share > .9)).mean():.3f}")
again, other = G.drawn(42, 77, 32), G.drawn(1, 77, 32)
right("a step draws the same again; another step or seed doesn't", again[0] == draws[76][0] and (again[1] == draws[76][1]).all() and again[0] not in (other[0], draws[77][0]))

# --- the second question itself: small networks, and a detail that isn't a straight line of the scan
EDGE, UNITS, PER, B = 8, 12, 5, 6


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(1, 3, 3, 2, 1), nn.GELU(), nn.Conv3d(3, 4, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(32, UNITS))   # layer 3 is the one that local415 watches

    def forward(self, x):
        return self.net(x)


class Detail(nn.Module):
    kind = "made up"

    def __init__(self):
        super().__init__()
        self.register_buffer("matrix", torch.randn(EDGE**3, PER))

    @torch.no_grad()
    def forward(self, x):
        return (x[:, 0].flatten(1) ** 2) @ self.matrix


plain_class, flies = local415.SmallMatches, [Detail(), Detail()]
local415.WEIGHT = 0.0
aim418.switch_on(0.0, flies, say=lambda *a, **k: None)
Before = local415.SmallMatches
G.blended(local415, 42, say=lambda *a, **k: told.append(a[0]))
After = local415.SmallMatches
right("the log line that the job looks for", len(told) == 1 and told[0].startswith("stage 503: the second question is asked only about blends of two people"))
boxes = np.ones((2, 8), np.float32) / 8


def made(kind, seed=5):
    torch.manual_seed(seed)
    nets = (Net(), Net())
    small = kind(UNITS, 4, boxes)
    for layer in small.say:
        nn.init.normal_(layer.weight, 0, .1), nn.init.normal_(layer.bias, 0, .1)
    small.watch(nets)
    return nets, small


def step(nets, small, x):
    small.on = True
    pair = torch.stack([net(y) for net, y in zip(nets, x)])
    small.on = False
    return pair


x = [torch.randn(B, 1, EDGE, EDGE, EDGE) for _ in range(2)]
nets, small = made(After)
pair = step(nets, small, x)
small.done += 7
loss = small.aims(pair)
lam, who = G.drawn(42, 7, B)
slow = []
for v in range(2):   # one person at a time, from the rules' words
    mixed = [[lam * x[s][i] + (1 - lam) * x[s][who[i]] for i in range(B)] for s in range(2)]
    code = np.stack([nets[v](m[None])[0].detach().double().numpy() for m in mixed[v]])
    code = (code - code.mean(0)) / (code.std(0, ddof=1) + 1e-6)
    say = code @ small.say[v].weight.detach().double().numpy().T + small.say[v].bias.detach().double().numpy()
    want = np.stack([(m[0].flatten().double().numpy() ** 2) @ flies[1 - v].matrix.double().numpy() for m in mixed[1 - v]])
    slow.append(((say - want) ** 2).mean())
right("the error is that of a slow loop over people", max(abs(float(a) / b - 1) for a, b in zip(loss, slow)) < 1e-4, f"{[round(float(a), 4) for a in loss]}")
torch.autograd.backward(sum(loss), inputs=[p for n in nets for p in n.parameters()])
right("both networks learn from it", all(p.grad is not None and float(p.grad.abs().sum()) > 0 for n in nets for p in n.parameters()))
nets, small = made(After)
pair = step(nets, small, x)
pair.retain_grad()
sum(small.aims(pair)).backward()
right("the codes of normal scans get nothing from the second question", pair.grad is None)
right("the scans kept for the match's look are used once", small.shown == [None, None] and small.on is False)
try:
    small.aims(pair)
    right("without this step's scans it stops", False)
except SystemExit:
    right("without this step's scans it stops", True)

# with a share of 1 a blend is the person: then it must be attempt 24
true, G.drawn = G.drawn, lambda seed, k, n: (1.0, np.roll(np.arange(n), 1))
grads = []
for kind in (Before, After):
    nets, small = made(kind)
    pair = step(nets, small, x)
    loss = small.aims(pair)
    sum(loss).backward()
    grads.append([torch.stack(loss).detach(), *(p.grad.clone() for n in nets for p in n.parameters()), *(p.grad.clone() for p in small.say.parameters())])
G.drawn = true
right("with a share of 1 it is attempt 24, error and gradients", all(torch.allclose(a, b, atol=1e-6, rtol=1e-4) for a, b in zip(*grads)))

# the whole term, as the trainer calls it; and a stop in the middle
def run(steps, start=None, seed=9):
    nets, small = made(After)
    if start:
        for n, s in zip(nets, start[0]):
            n.load_state_dict(s)
        small.load_state_dict(start[1])
    out, noise = [], np.random.default_rng(seed)
    first = int(small.done)
    for k in range(1, first + steps + 1):
        y = [torch.from_numpy(noise.normal(size=(B, 1, EDGE, EDGE, EDGE)).astype(np.float32)) for _ in range(2)]
        if k <= first:
            continue
        pair = step(nets, small, y)
        value = small(pair)
        params = [p for n in nets for p in n.parameters()] + list(small.say.parameters())
        for p, g in zip(params, torch.autograd.grad(value, params)):
            p.data -= 1e-3 * g
        out.append(float(value))
    return out, ([copy.deepcopy(n.state_dict()) for n in nets], copy.deepcopy(small.state_dict()))


whole = run(12)[0]
one, state = run(5)
right("a run that is stopped goes on as if it had not been", one + run(7, state)[0] == whole, f"weight 4 x two errors: {whole[0]:.2f} to {whole[-1]:.2f}")
right("the counter is in the saved state", int(state[1]["done"]) == 5)

# --- what the run is called
name = "adni_n4_96_codebatch_predict0_{}_c512_20k_j1p5_aeenc_scanonly_s42"
right("its own name is taken", G.R.named(name.format("aimblend503")) == ("local", 0.0))
bad = 0
for tag in ("aimlocal418_small256w0_itsmove", "aimalign481", "aimblend504"):
    try:
        G.R.named(name.format(tag))
    except SystemExit:
        bad += 1
right("other names are refused", bad == 3)

# --- the errors in the log
line = "second task on unmoved scans, step {}, 128 {}: error T1 {} FLAIR {}"
log = [line.format(17500, "other people", .91, .92), line.format(20000, "training people", .5, .51), line.format(20000, "other people", .8512, .8601), line.format(20000, "training people", .5, .51), line.format(20000, "other people", .8512, .8601)]
file = Path(sys.argv[1]) / "made_up.log"
file.write_text("\n".join(["step 20000 loss 1", *log]) + "\n")
printed = [q.removeprefix("second task on unmoved scans, ") for q in log]
right("a line printed twice is one error, in both programs", N.errors_of(printed, 20000, "other people") == [.8512, .8601] == list(R.told(file, 20000)))
bad = 0
for lines in (printed[:1], [*printed, line.format(20000, "other people", .9, .9).removeprefix("second task on unmoved scans, ")]):
    try:
        N.errors_of(lines, 20000, "other people")
    except SystemExit:
        bad += 1
right("a missing error, or two different ones, stop it", bad == 2)
code, layers, wanted = [rng.normal(size=(50, 9)) for _ in range(2)], [(rng.normal(size=(4, 9)), rng.normal(size=4)) for _ in range(2)], [rng.normal(size=(50, 4)) for _ in range(2)]
slow, best = [], []
for v in range(2):
    y = local415.standard(torch.from_numpy(np.stack(code)))[v]
    w, b = (torch.from_numpy(q) for q in layers[v])
    want = torch.from_numpy(wanted[1 - v])
    slow.append(float(((y @ w.T + b - want) ** 2).mean() / want.var(0).mean()))
    best.append(min(float(((y @ w.T + b + c - want) ** 2).mean() / want.var(0).mean()) for c in [(want - y @ w.T - b).mean(0)]))   # the best constant there is
whole, even = N.missed(code, layers, wanted)
right("the error from saved codes is the trainer's formula", np.allclose(whole, slow, rtol=1e-12))
right("without the averages it is the error with the best constant", np.allclose(even, best, rtol=1e-12) and all(e < w for e, w in zip(even, whole)))
moved = N.missed(code, [(w, b + 3) for w, b in layers], [w - 5 for w in wanted])[1]
right("a shift that everybody shares changes nothing in it", np.allclose(moved, even, rtol=1e-12))
work = Path(sys.argv[1]) / "saved"
steps = {n: s for n, (_, _, s) in R.FILES.items()}
for n in ("new", "other", "early"):   # files as the training leaves them
    folder, tag, s = R.FILES[n]
    (work / f"runs/{R.NAME.format(tag)}").mkdir(parents=True, exist_ok=True), (work / folder / "exports").mkdir(parents=True, exist_ok=True)
    torch.save({"step": s, "small": {f"say.{v}.{k}": torch.as_tensor(q) for v in range(2) for k, q in zip(("weight", "bias"), layers[v])}}, work / f"runs/{R.NAME.format(tag)}/model_{s:05d}.pt")
    np.savez(work / f"{folder}/exports/{R.NAME.format(tag)}_step{s:05d}.npz", code_val=np.stack(code))
np.savez(work / "stage418p/targets_local.npz", rest=np.vstack([np.hstack(wanted), rng.normal(size=(20, 8))]))
right("the second program finds the same from the saved files", np.allclose(R.evened(work, "new"), even, rtol=1e-9))

# --- the words, from both programs
same, seen = True, {}
for _ in range(40000):
    last, best = rng.uniform(.9, 1.1, 2).tolist(), rng.uniform(.75, .9, 2).tolist()
    error = (np.array(last) - rng.choice([0, .09, .11, .2], 2) + rng.normal(0, .01, 2)).tolist()
    d = {}
    for q, spread in (("2a", .012), ("2b", .02), ("3", .05), ("4", .012)):
        v, half = rng.normal(.008 if q == "2b" else 0, spread), abs(rng.normal(0, spread / 2, 2))
        d[q] = [float(v), float(v - half[0]), float(v + half[1])]
    if rng.random() < .05:
        d["4"] = None
    w = {"1": N.heart(error, last, best), "2a": N.S.against(d["2a"]), "2b": N.S.reads_more(d["2b"]), "3": N.S.kept(d["3"]), "4": N.S.against(d["4"]) if d["4"] else "OUT OF REACH"}
    w["what follows"] = N.follows(w["1"], w["2b"], w["4"])
    same &= w == R.said_of(error, last, best, d)
    for q, v in w.items():
        seen.setdefault(q, set()).add(v)
right("both programs say the same words, 40,000 made-up outcomes", same)
right("every word can be said", [len(seen[q]) for q in ("1", "2a", "2b", "3", "4", "what follows")] == [3, 4, 3, 3, 5, 4], str({q: len(v) for q, v in seen.items()}))
for what, got, want in (
    ("errors around the lines", [N.heart(e, (1.05, 1.14), (.84, .86)) for e in ((.86, .85), (.861, .85), (.949, 1.039), (.951, 1.03), (.94, 1.041), (1.05, 1.14))], ["NO LONGER BY HEART", "LESS BY HEART", "LESS BY HEART", "STILL BY HEART", "STILL BY HEART", "STILL BY HEART"]),
    ("reads more, not by heart, as good as LD", N.follows("LESS BY HEART", "READS MORE", "NO WORSE"), "IT WORKS"),
    ("reads more, but by heart", N.follows("STILL BY HEART", "READS MORE", "BETTER"), "HALF WAY"),
    ("reads more, behind LD", N.follows("NO LONGER BY HEART", "READS MORE", "WORSE"), "HALF WAY"),
    ("reads no more", N.follows("NO LONGER BY HEART", "NOT MORE", "BETTER"), "IT DOESN'T WORK"),
):
    right(what, got == want)
print(f"{sum(ok)} of {len(ok)}" + (" ALL PASS" if all(ok) else " SOMETHING IS WRONG"))
sys.exit(not all(ok))
