"""Stage 481: the parts that are new, on made-up numbers (no scan, no person).   python test481.py"""
import copy
import sys

import numpy as np
import torch
from torch import nn

import aim418
import layers409 as L
import local415
import pairs476 as P
import pull481 as U
import recount481 as C
import run481 as R
import score481 as S

rng, ok = np.random.default_rng(481), []


def right(name, good, what=""):
    ok.append(bool(good))
    print(("ok   " if good else "WRONG ") + name, what, flush=True)


# --- the strengths
n, m, k = 400, 150, 60
r = np.linspace(.97, .2, k)
common = rng.normal(size=(n + m, k))
x = [np.sqrt(r) * common + np.sqrt(1 - r) * rng.normal(size=(n + m, k)) for _ in range(2)]
x = [(y - y[:n].mean(0)) / y[:n].std(0) * r / np.sqrt((r**2).mean()) for y in x]   # as pairs476.ask leaves them
back = U.unturned(L.turned(x))
right("the turn is taken back", max(np.abs(a - b).max() for a, b in zip(back, x)) < 1e-9)
s, _ = U.strengths(back, n)
right("the strengths come back", np.allclose(s / s[0], r / r[0]))
for t in (0, .25, 1, 2.5, 4):
    now = U.at(back, s, t)
    sd, kept = now[0][:n].std(0), now[0].shape[1]
    want = r ** (1 + 2 * t)
    share = (want[:kept] ** 2).sum() / (want**2).sum()
    right(f"t = {t}: strength r^(1 + 2t), {kept} numbers kept", np.allclose(sd / sd[0], want[:kept] / want[0]) and abs((sd**2).mean() - 1) < 1e-9 and share >= .99 and (kept == 1 or (want[: kept - 1] ** 2).sum() / (want**2).sum() < .99))
try:
    U.strengths([x[0], x[1] * 1.01], n)
    right("numbers of another strength in one scan are refused", False)
except SystemExit:
    right("numbers of another strength in one scan are refused", True)
people = np.arange(n, n + m)
goal = U.agree(L.turned(U.at(back, s, 1.0)), people)[0]
t, rows = U.choose(back, s, people, goal)
right("the smallest t that is enough is taken", t is not None and rows[t][0] >= goal and all(rows[q][0] < goal for q in rows if 0 < q < t), f"t {t}, agreement rises {rows[0.0][0]:.3f} {rows[1.0][0]:.3f} {rows[2.0][0]:.3f} {rows[4.0][0]:.3f}")
right("not enough: nothing is trained", U.choose(back, s, people, .9999)[0] is None)


# --- one answer layer
class Fly(nn.Module):
    kind = "random"

    def __init__(self, w):
        super().__init__()
        self.register_buffer("matrix", torch.as_tensor(w, dtype=torch.float32), persistent=False)

    def forward(self, scan):
        return scan.flatten(1)[:, : len(self.matrix)] @ self.matrix


units, per, b = 24, 10, 32
plain = local415.SmallMatches
eye = [(np.eye(per, dtype=np.float32), np.zeros(per, np.float32))] * 2
flies = [Fly(rng.normal(size=(40, per))) for _ in range(2)]


def make(one):
    local415.SmallMatches, local415.WEIGHT = plain, None
    aim418.switch_on(0.0, flies, None, eye, None, say=lambda *a, **q: None)
    if one:
        R.one_layer(local415, say=lambda *a, **q: None)
    torch.manual_seed(7)
    net = local415.SmallMatches(units, 4, np.ones((3, 8)) / 8)
    return net, torch.rand(3)


(two, after2), (one, after1) = make(False), make(True)
right("every later random draw is that of stage 476's run", torch.equal(after1, after2) and torch.equal(one.ask[0].weight, two.ask[0].weight) and torch.equal(one.box[1], two.box[1]))
right("the layer is one, and half as many numbers are trained", one.say[0] is one.say[1] and sum(p.numel() for p in two.say.parameters()) == 2 * sum(p.numel() for p in one.say.parameters()) and len(list(one.say.parameters())) == 2)
scans, pair = [torch.randn(b, 1, 5, 4, 4) for _ in range(2)], torch.randn(2, b, units, requires_grad=True)
target = [f(x) for f, x in zip(flies, scans)]
one.shown, one.on = list(scans), True
loss = one(pair)
right("starts at 4 x (T1's + FLAIR's mean square)", abs(float(loss) - 4 * sum(float((q**2).mean()) for q in target)) < 1e-4)
with torch.no_grad():
    for q in (one, two):
        for layer in set(q.say):
            layer.weight.normal_(), layer.bias.normal_()
    two.say[0].load_state_dict(one.say[0].state_dict()), two.say[1].load_state_dict(one.say[0].state_dict())
grads = []
for q in (one, two):
    q.zero_grad(), q.__setattr__("shown", list(scans))
    p2 = pair.detach().clone().requires_grad_()
    value = q(p2)
    value.backward()
    grads.append((float(value), p2.grad, [layer.weight.grad for layer in q.say]))
code = local415.standard(pair.detach())
hand = 4 * sum(float(((code[v] @ one.say[0].weight.T + one.say[0].bias - target[v]) ** 2).mean()) for v in range(2))
right("its loss is each code's own scan through the same line", abs(grads[0][0] - hand) < 1e-3 and abs(grads[0][0] - grads[1][0]) < 1e-3)
right("the one layer learns from both scans", torch.allclose(grads[0][2][0], grads[1][2][0] + grads[1][2][1], atol=1e-5) and torch.allclose(grads[0][1], grads[1][1], atol=1e-5) and float(grads[1][2][0].abs().max()) > 0 and float(grads[1][2][1].abs().max()) > 0)
state = copy.deepcopy(one.state_dict())
again, _ = make(True)
again.load_state_dict(state)
right("saved and loaded again, still one", again.say[0] is again.say[1] and torch.equal(again.say[1].weight, one.say[0].weight))
for good, name in ((True, "adni_n4_96_codebatch_predict0_aimalign481_c512_20k_j1p5_aeenc_scanonly_s42"), (False, "adni_n4_96_codebatch_predict0_aimpairs476F_c512_20k_j1p5_aeenc_scanonly_s42")):
    try:
        got = R.G.named(name) == R.R.named(name) == ("random", 0.0)
    except SystemExit:
        got = False
    right(f"run name {'taken' if good else 'of stage 476 refused'}", got == good)

# --- the reading at the same agreement
agree = np.sort(rng.uniform(.2, .9, (7, 50)), 0)
read = rng.normal(.3, .02, (7, 50))
goal = rng.uniform(.1, .95, 50)
want = np.array([np.nan if g > a[-1] else np.interp(g, a, y) for g, a, y in zip(goal, agree.T, read.T)])
got = S.level(goal, agree, read)
right("the reading at a wanted agreement", np.allclose(got, want, equal_nan=True) and np.isnan(want).any() and (goal < agree[0]).any())
right("the second program finds the same", np.allclose(C.reach(goal, [{"agree": a, "read": y} for a, y in zip(agree, read)]), want, equal_nan=True))

# --- the words
d = lambda v, half=.008: [v, v - half, v + half]
right("words of question 3", [S.against(d(v)) for v in (.02, .012, 0, -.004, -.02)] == ["BETTER", "NO WORSE", "NO WORSE", "NO WORSE", "WORSE"] and [S.against(d(*q)) for q in ((-.004, .012), (-.007,), (.02, .03), (.02, .04))] == ["CAN'T TELL", "CAN'T TELL", "NO WORSE", "CAN'T TELL"])
right("words of question 1a", [S.reads_more(d(v)) for v in (.03, .005, .014)] == ["READS MORE", "NOT MORE", "NOT MORE"] and S.reads_more(d(.02, .03)) == S.reads_more(d(.01, .025)) == "CAN'T TELL")
right("words of question 2a", [S.kept(d(v)) for v in (.05, 0, -.02, -.1)] == ["KEPT", "KEPT", "KEPT", "LOWER"] and S.kept(d(-.028)) == "CAN'T TELL")
right("what follows", [S.follows(*q) for q in (("BETTER", "KEPT", "READS MORE"), ("NO WORSE", "KEPT", "READS MORE"), ("NO WORSE", "LOWER", "READS MORE"), ("BETTER", "KEPT", "CAN'T TELL"), ("WORSE", "KEPT", "READS MORE"), ("NOT ALIGNED", "LOWER", "READS MORE"), ("CAN'T TELL", "KEPT", "READS MORE"), ("OUT OF REACH", "KEPT", "NOT MORE"))]
      == ["BUILD IT IN", "BUILD IT IN", "NOT ENOUGH BY ITSELF", "NOT ENOUGH BY ITSELF", "KEEP THE STEP AFTER TRAINING", "KEEP THE STEP AFTER TRAINING", "NO CHOICE FROM ONE COPY", "NO CHOICE FROM ONE COPY"])
same = True
for _ in range(20000):   # both programs give the same word for every outcome
    v = rng.uniform(-.06, .06) * rng.choice((.1, .5, 1))
    q = [v, v - rng.uniform(.001, .04), v + rng.uniform(.001, .04)]
    same &= S.against(q) == C.beside(*q) and S.reads_more(q) == C.more(*q) and S.kept(q) == C.agrees(*q)
right("both programs give every outcome the same word", same)
flat = lambda a, y: {"agree": np.full(9, a), "read": np.full(9, y)}
path = [flat(a, y) for a, y in ((.23, .322), (.4, .318), (.6, .305), (.8, .28))]
some = lambda y, gone=(): {k: np.where(np.isin(np.arange(9), gone), np.nan, y) for k in S.PARTS}
right("a level that is not reached in every draw gives no number", S.over(some(.32), some(.3, (4,))) is None and S.over(some(.32, (0,)), some(.3)) is None and np.allclose(S.over(some(.32), some(.3))["read"], .02))
right("built in against afterwards", S.compare(flat(.5, .330), path)[0] == "BETTER" and S.compare(flat(.6, .303), path)[0] == "NO WORSE" and S.compare(flat(.6, .29), path)[0] == "WORSE" and S.compare(flat(.2, .33), path)[0] == "NOT ALIGNED" and S.compare(flat(.9, .27), path)[0] == "OUT OF REACH" and abs(S.compare(flat(.5, .330), path)[1][0] - (.330 - .3115)) < 1e-9)
print(f"{sum(ok)} of {len(ok)} right")
sys.exit(not all(ok))
