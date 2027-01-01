"""Stage 420, asked for AFTER the first result was known; described only, changes no word. The prediction check on the people that the networks trained on: every one of the 710 with measures is predicted by a
ridge fitted on the other four fifths of them. Beside it the 272 new people, ridge fitted on four fifths too (the mean of five). If the small-matches code comes much nearer to 1 on the training people, learning
by heart is the likelier reason for its low ratio on new ones.   python after420.py O --adni A --jobs J"""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import read384 as Q
import read420 as T

O, A, jobs = Path(sys.argv[1]), Path(sys.argv[sys.argv.index("--adni") + 1]), int(sys.argv[sys.argv.index("--jobs") + 1])
O2 = O / "after"


def one(name):
    p = Q.people_of(O, "all")
    n_train = int(np.load(O / "bias_run/local/people.npz")["n_train"])
    own, new = np.flatnonzero(~p.held), np.flatnonzero(p.held)
    fold = np.random.default_rng(420).permutation(len(own)) % 5
    code = np.load(O / f"{name}.npz")["code"]
    y = [T.directions(code[v], n_train)[p.rows] for v in range(2)]
    r2 = lambda truth, guess: float((1 - ((truth - guess) ** 2).sum(0) / ((truth - truth.mean(0)) ** 2).sum(0)).mean())
    out = {}
    for label, f in T.FEATURES.items():
        with np.load(A / f) as d:
            k = [d[f"all_{v}"][0] for v in range(2)]
        for which in ("other", "same"):
            got = {"training people": [], "new people": []}
            for v in range(2):
                kk, inside, outside = k[1 - v if which == "other" else v], np.zeros_like(y[v][own]), []
                for i in range(5):
                    fit = own[fold != i]
                    g = T.ridge(kk, y[v], fit, np.concatenate([own[fold == i], new]))
                    inside[fold == i] = g[: (fold == i).sum()]
                    outside.append(r2(y[v][new], g[(fold == i).sum():]))
                got["training people"].append(r2(y[v][own], inside)); got["new people"].append(float(np.mean(outside)))
            for who, x in got.items():
                out[f"{label}|{who}|{which}"] = float(np.mean(x))
    return name, out


O2.mkdir(exist_ok=True)
rows = dict(Parallel(n_jobs=jobs)(delayed(one)(f"{k}{s}") for k in "msq" for s in T.SEEDS))
(O2 / "after.json").write_text(json.dumps(rows, indent=1))
for label in T.FEATURES:
    for who in ("training people", "new people"):
        for k in "msq":
            o, s = (np.array([rows[f"{k}{x}"][f"{label}|{who}|{w}"] for x in T.SEEDS]) for w in ("other", "same"))
            print(f"{label:16s} {who:16s} {T.WORDS[k]:32s} ratio {(o / s).mean():.3f} copies " + " ".join(f"{x:.3f}" for x in o / s) + f"; other {o.mean():.3f} same {s.mean():.3f}")
