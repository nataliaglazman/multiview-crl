"""Stage 486: the parts that are new, on made-up numbers (no scan, no person).   python test486.py"""
import numpy as np
import torch
from torch import nn

import aim418
import layers409 as L
import local415
import recount481 as C
import recount486 as R
import run481
import score481 as S
import score486 as M

rng, ok = np.random.default_rng(486), []


def right(name, good, what=""):
    ok.append(bool(good))
    print(("ok   " if good else "WRONG ") + name, what, flush=True)


# --- the answers are the training's own
class Fly(nn.Module):
    kind = "random"

    def __init__(self, w):
        super().__init__()
        self.register_buffer("matrix", torch.as_tensor(w, dtype=torch.float32), persistent=False)

    def forward(self, scan):
        return scan.flatten(1)[:, : len(self.matrix)] @ self.matrix


units, per, b = 40, 12, 96
flies = [Fly(rng.normal(size=(50, per))) for _ in range(2)]
aim418.switch_on(0.0, flies, None, [(np.eye(per, dtype=np.float32), np.zeros(per, np.float32))] * 2, None, say=lambda *a, **q: None)
run481.one_layer(local415, say=lambda *a, **q: None)
net = local415.SmallMatches(units, 4, np.ones((3, 8)) / 8)
with torch.no_grad():
    net.say[0].weight.copy_(torch.randn(per, units)), net.say[0].bias.copy_(torch.randn(per))
state = net.state_dict()
weight, bias = state["say.0.weight"].double().numpy(), state["say.0.bias"].double().numpy()
pair, scans = 5 * torch.randn(2, b, units) + 3, [torch.randn(b, 1, 5, 4, 4) for _ in range(2)]
code = [x.double().numpy() for x in pair]
z = [M.trainers(x, slice(None)) for x in code]
with torch.no_grad():
    theirs = [net.say[v](local415.standard(pair)[v]).numpy() for v in range(2)]
    net.shown = list(scans)
    loss = [float(x) for x in net.aims(pair)]
right("the answers are what the training's layer gives", max(np.abs(a - t).max() for a, t in zip(M.answers(z, weight, bias), theirs)) < 1e-4)
wanted = [f(x).double().numpy() for f, x in zip(flies, scans)]
mine = M.missed(code, weight, bias, wanted, np.arange(b))
right("the error is the training's", max(abs(m * w.var(0, ddof=1).mean() - q) for m, w, q in zip(mine, wanted, loss)) < 1e-4 * max(loss), f"{mine[0]:.4f} {mine[1]:.4f}")
off = M.missed(code, weight * 1.1, bias, wanted, np.arange(b))
right("another layer gives another error", max(abs(p - q) for p, q in zip(off, mine)) > .005)

# --- the sets
n = 70
made, share = M.parts(code, n, weight, bias)
fit = [M.trainers(x, slice(0, n)) for x in code]
right("the turn loses nothing", max(np.abs(x @ x.T - y @ y.T).max() for x, y in zip(made["said"], [L.np.asarray(q) for q in made["flat"]])) < 1e-9)
right("scaled over the training people only", max(abs(x[:n].mean(0)).max() for x in fit) < 1e-9 and max(np.abs(x[:n].std(0, ddof=1) - 1).max() for x in fit) < 1e-5)
k = units - per
right("the remainder has the other directions", all(x.shape == (b, k) for x in made["rest"]) and all(x.shape == (b, per) for q in ("said", "flat", "any") for x in made[q]))
blind = [x + rng.normal(size=(b, k)) @ np.linalg.svd(weight)[2][per:] for x in fit]
right("what is in the remainder doesn't change an answer", max(np.abs(p - q).max() for p, q in zip(M.answers(blind, weight, bias), M.answers(fit, weight, bias))) < 1e-9)
heard = [np.linalg.norm(x) ** 2 for x in fit]
kept = [np.linalg.norm(x @ np.linalg.svd(weight)[2][:per].T) ** 2 for x in fit]
right("answers' directions and remainder are the whole code", all(abs(h - q - np.linalg.norm(r) ** 2) < 1e-6 * h for h, q, r in zip(heard, kept, made["rest"])), f"share {share[0]:.2f}, by numbers {k / units:.2f}")
mix = [np.linalg.lstsq(x, y, rcond=None)[0] for x, y in zip(fit, made["any"])]
right("the mixtures are one random turn of the code, cut", np.abs(mix[0] - mix[1]).max() < 1e-9 and np.abs(mix[0].T @ mix[0] - np.eye(per)).max() < 1e-9)
small = weight.copy()
small[-1] = small[0]
try:
    M.parts(code, n, small, bias)
    right("a layer that ignores more than it has to is refused", False)
except SystemExit:
    right("a layer that ignores more than it has to is refused", True)

# --- the words, from both programs
same, seen = True, {}
for _ in range(20000):
    v = rng.normal(0, .03, 3)
    d = {q: (m, m - abs(rng.normal(0, .02)), m + abs(rng.normal(0, .02))) for q, m in zip(("1", "2a", "2b"), v)}
    m3 = rng.normal(0, .012)
    d3 = (m3, m3 - abs(rng.normal(0, .01)), m3 + abs(rng.normal(0, .01)))
    three = rng.choice(["NOT ALIGNED", "OUT OF REACH", "", "", "", ""])
    a = {"1": M.moves(d["1"]), "2a": S.kept(d["2a"]), "2b": S.reads_more(d["2b"]), "3": three or S.against(d3)}
    a["what follows"] = M.follows(a["1"], a["2a"], a["2b"], a["3"])
    c = {"1": R.shifted(*d["1"]), "2a": C.agrees(*d["2a"]), "2b": C.more(*d["2b"]), "3": three or C.beside(*d3)}
    c["what follows"] = R.last(c)
    same &= a == c
    for q, w in a.items():
        seen.setdefault(q, set()).add(str(w))
right("both programs say the same words, 20,000 made-up intervals", same)
right("every word can be said", [len(seen[q]) for q in ("1", "2a", "2b", "3", "what follows")] == [4, 3, 3, 6, 4], str({q: len(w) for q, w in seen.items()}))
for one, a2, b2, three, want in (("RAISES IT", "KEPT", "READS MORE", "NO WORSE", "USE THE ANSWERS"), ("RAISES IT", "LOWER", "READS MORE", "BETTER", "HELPS, NOT ENOUGH"), ("RAISES IT", "KEPT", "READS MORE", "WORSE", "KEEP THE STEP AFTER TRAINING"),
                                 ("ABOUT THE SAME", "KEPT", "READS MORE", "NO WORSE", "KEEP THE STEP AFTER TRAINING"), ("RAISES IT", "KEPT", "READS MORE", "CAN'T TELL", "NO CHOICE FROM ONE COPY"), ("CAN'T TELL", "KEPT", "READS MORE", "NO WORSE", "NO CHOICE FROM ONE COPY")):
    right(f"{one}, {three}: {want}", M.follows(one, a2, b2, three) == want == R.last({"1": one, "2a": a2, "2b": b2, "3": three}))
print(f"{sum(ok)} of {len(ok)}" + (" ALL PASS" if all(ok) else " SOMETHING IS WRONG"))
