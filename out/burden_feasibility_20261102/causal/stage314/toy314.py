"""Stage 314, before the job: on made-up codes shaped like ours (512 units, 786 people to fit on, a fifth of them new), which of the two explanations in
NOTES.md can make side by side read worse than one scan? python toy314.py CASE SEED"""
import json
import sys

import numpy as np

import ways314 as W

case, seed = sys.argv[1], int(sys.argv[2])
r = np.random.default_rng([31, seed])
OLD, NEW, UNITS, K = 710, 272, 512, 40
n = OLD + NEW
s = r.standard_normal((n, K)) * np.linspace(1, .15, K)  # shared content, strong to weak
own = [r.standard_normal((n, 60)) * .35 for _ in range(2)]  # what only one scan's code holds
mix, extra = r.standard_normal((K, UNITS)), [r.standard_normal((60, UNITS)) for _ in range(2)]
noise = [r.standard_normal((n, UNITS)) for _ in range(2)]
if case == "memorised":  # on trained-on people both scans' codes carry the same personal detail; on new people each has its own
    personal = r.standard_normal((n, UNITS))
    noise = [np.where(np.arange(n)[:, None] < OLD, .9 * personal + .44 * z, z) for z in noise]
    own[1][:OLD] = .9 * own[0][:OLD] + .44 * own[1][:OLD]
    extra[1] = extra[0]
codes = [s @ mix + o @ e + 1.2 * z for o, e, z in zip(own, extra, noise)]
if case == "apart":  # each code holds half of the content, as when nothing makes them match
    half = np.arange(K) % 2 == 0
    codes = [(s * m) @ r.standard_normal((K, UNITS)) + o @ e + 1.2 * z for m, o, e, z in zip((half, ~half), own, extra, noise)]
y = s @ r.standard_normal((K, 24)) + 2.2 * r.standard_normal((n, 24))
x = np.stack(codes)
W.G.codes, W.G.n_train = {"R": {42: ("code", UNITS, None, x[:, :OLD], x[:, OLD:])}}, OLD
W.G.groups = {"fs": (np.arange(n), y, None, 181, {"whole": (np.arange(24),) * 2})}
got = W.read("fs", "R", 42)
print(json.dumps({"case": case, "seed": seed, "new": dict(zip(got["ways"], got["r2"].mean(1).round(3))), "trained": dict(zip(got["ways"], got["trained"].mean(1).round(3))),
                  "match": [round(v, 2) for v in W.match(W.G.codes["R"][42])]}))
