"""Stage 476: the rule's words on made-up outcomes; and the count against stage 474's saved one on the same codes (lab PC)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.argv = ["test"]
import check476 as W

ok = []


def right(name, good, what=""):
    ok.append(bool(good))
    print(("ok   " if good else "WRONG ") + name, what, flush=True)


def d(times, low, read, lo, hi=None):
    return {"times": times, "count": [100 * (times - 1), low, 99], "read": [read, lo, 2 * read - lo if hi is None else hi]}


good, few, bad = d(1.2, 5, .002, -.004), d(1.05, 1, .002, -.004), d(1.3, 9, -.012, -.02)
same = d(1.02, -3, .001, -.005)
case = lambda f, i, a=same, b=same: W.passed({"F": f, "I": i, "I against F": a, "F against I": b})
right("nobody passes", case(few, bad) is None)
right("one passes", case(good, bad) == "F" and case(few, good) == "I")
right("both pass, alike: random filters", case(good, good) == "F")
right("both pass, the inner layer reads better", case(good, good, d(1.0, -4, .015, .006), d(1.0, -4, -.015, -.024)) == "I")
right("both pass, the inner layer shares more", case(good, good, d(1.2, 6, .0, -.006), d(.83, -30, .0, -.006)) == "I")
right("both pass, each better at one: random filters", case(good, good, d(1.2, 6, -.012, -.02), d(.83, -30, .012, .004)) == "F")
right("more shared but the interval holds 0", case(d(1.2, -1, .0, -.004), few) is None)
right("reads as well but far too unsure", case(d(1.2, 5, .0, -.016), few) is None)
v = lambda x: W.verdict(x)
right("words: worth two more", v(good) == ["SHARES MORE", "READS NO WORSE", "WORTH TWO MORE COPIES"])
right("words: better reading alone is enough", v(d(1.0, -3, .02, .01)) == ["DOES NOT SHARE MORE", "READS BETTER", "WORTH TWO MORE COPIES"])
right("words: shares more but reads worse", v(d(1.2, 5, -.012, -.02)) == ["SHARES MORE", "READS WORSE", "NO GAIN: attempt 25 stays"])
right("words: no gain", v(few)[2] == v(same)[2] == "NO GAIN: attempt 25 stays")
right("words: can't tell", v(d(1.2, 5, -.008, -.02, .004)) == ["SHARES MORE", "CAN'T TELL", "NO GAIN: attempt 25 stays"])

import align474 as M
import bias304 as F
import look471 as L7
import torch

M.torch = torch
MINE = Path("/data/natalia/stage476/local")   # a row a person: stays there


def codes(names):
    """align474.codes for a few networks, in this stage's own folder."""
    MINE.mkdir(parents=True, exist_ok=True, mode=0o700)
    if all((MINE / f"{k}_{s}.npz").exists() for k, s in names):
        return
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    _, at = L7.rows_of()
    out = {n: np.empty((2, len(at), 512), np.float32) for n in names}
    for v, view in enumerate(M.VIEWS):
        bank, nets = np.load(L7.L / f"scan_{view}.npy", mmap_mode="r"), {n: M.network(*n, view).cuda() for n in names}
        with torch.no_grad():
            for i in range(0, len(at), 16):
                j = slice(i, min(i + 16, len(at)))
                x = torch.from_numpy(np.asarray(bank[at[j]], np.float32)).cuda()[:, None]
                for n, net in nets.items():
                    out[n][v, j] = net(x).cpu().numpy()
    for (k, s), x in out.items():
        np.savez(MINE / f"{k}_{s}.npz", clean=x)


codes([("shareddetail", 42), ("one", 42), ("one", 1), ("big", 42), ("detail", 42)])
p, was = L7.people(), json.loads((W.HERE.parent / "stage474/results/count.json").read_text())
w, new = F.weights(int(p.held.sum()), p.seed), np.flatnonzero(p.held)
for kind, seed, i in (("shareddetail", 42, 0), ("one", 42, 0), ("one", 1, 1), ("big", 42, 0), ("detail", 42, 0)):
    both = list(np.load(MINE / f"{kind}_{seed}.npz")["clean"].astype(np.float64))
    c, half = W.shared(both, p, w)
    m = W.moved(c)
    right(f"count of {kind} {seed}", abs(c[0] - was[kind]["shared"][i]) < .05 and half == was[kind]["above"]["0.5"][i], f"{c[0]:.2f}, saved {was[kind]['shared'][i]:.2f}; interval [{m[1]:.1f}, {m[2]:.1f}], middle of the resamples {c[1:].mean():.1f}")
    if kind == "shareddetail":
        first = c
    if kind == "one" and seed == 42:
        x = W.moved(first - c)
        print(f"     attempt 25 minus plain: {x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]")
print(f"{sum(ok)} of {len(ok)} right")
raise SystemExit(not all(ok))
