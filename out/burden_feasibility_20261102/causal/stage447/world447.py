"""Rehearsal of stage 447 on made-up people (stage 384's world384r.py: 430, 300 with measures, 80 new). The faintest third's own part is made of signals E, the others' of signals Z.   python world447.py leads|same
World leads: small matches add E to the contrastive networks, little to the autoencoder. World same: they add the same E to both. The saved rows are made with stage 418's functions; the plain R2 with stage 420's (another path through the products)."""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import all371 as X
import levels_real418 as J
import own447 as T
import read420 as B
import world384r as Z

D = Path("out/burden_feasibility_20261102")
A, H, world = D / "adni", D / "stage447", sys.argv[1]
r = np.random.default_rng([447, world == "leads"])
faint = np.isin(X.NAMES, json.loads((D / "stage418u/groups419.json").read_text())["groups"]["faint"])


def put(path, **x):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or path.exists():
        path.unlink()
    np.savez(path, **x)


people = A / "stage384/local/people.npz"
own = Z.Z @ r.standard_normal((Z.D, 253)) / Z.D**.5
own[:, faint] = Z.E @ r.standard_normal((6, int(faint.sum()))) / 6**.5
own += .5 * r.standard_normal(own.shape)
five = A / "stage418five"
put(five / "local/own.npz", own=own[Z.ROWS], size=r.standard_normal((len(Z.ROWS), 10)), structures=np.array([f"s{i}" for i in range(10)]))
(five / "local/people.npz").write_bytes(people.read_bytes())
(five / "reads").mkdir(exist_ok=True)
some, much = .5, 1.1
e = {"c": some, "e": .3, "t": some, "a": .3, "n": much, "o": much, "b": some if world == "leads" else much, "f": much, "w": much, "x": some, "p": .3, "y": much, "z": some if world == "leads" else much}
code = {}
for k, (_, width, file) in T.KINDS.items():
    x = np.hstack([Z.Z, e[k] * Z.E])
    for s in T.SEEDS:
        z = np.stack([x @ r.standard_normal((x.shape[1], width)) / x.shape[1]**.5 + r.standard_normal((Z.N, width)) for _ in range(2)]).astype(np.float32)
        code[f"{k}{s}"] = z
        f = A / file(s)
        put(f, **{f"code_{a}": z[:, b] for a, b in Z.SPLIT.items()}, **{f"ids_{a}": Z.IDS[b] for a, b in Z.SPLIT.items()}, meta=json.dumps({"run": f.name[:-4] + "_made_up", "step": 20000}))
# the saved numbers, on two paths
one, two = A / "made/one", A / "made/two"
for o in (one, two):
    for d in ("local", "reads", "parts", "bias_run/local"):
        (o / d).mkdir(parents=True, exist_ok=True)
    (o / "local/people.npz").write_bytes(people.read_bytes())
(two / "bias_run/local/people.npz").write_bytes(people.read_bytes())
(one / "local/own.npz").write_bytes((five / "local/own.npz").read_bytes())
p = J.Q.people_of(one, "all")
for n, z in code.items():
    if n[0] in "cetaxp":
        J.save(one, n, list(z), p)
    np.savez(two / f"{n}.npz", code=z)
Parallel(n_jobs=6)([delayed(T.W.read_one)(one, n, h) for n in code if n[0] in "cetaxp" for h in T.HOWS] + [delayed(B.read)(two, [n], T.HOWS, True) for n in code])
for n in code:
    if n[0] in "ce":
        for h in T.HOWS:
            (five / f"reads/{n}_{h}.npy").write_bytes((one / f"reads/{n}_{h}.npy").read_bytes())
w = T.W.measures()


plain = {k: {h: [float(((1 - np.load(two / f"parts/{k}{s}.npz")[h])[0, :253] @ w["all"])) for s in T.SEEDS] for h in T.HOWS} for k in T.KINDS}
mean = lambda k, h, q: float(np.mean([T.W.of(one / "reads", f"{k}{s}", h, w[q])[0] for s in T.SEEDS]))
known = {"plain": {k: v for k, v in plain.items() if k != "z"}, "own": {k: {h: {q: mean(k, h, q) for q in w} for h in (*T.HOWS, "one")} for k in "cetaxp"}}
(H / "known447.json").write_text(json.dumps(known))
(A / "stage427").mkdir(exist_ok=True)
(A / "stage427/result.json").write_text(json.dumps({"arms": {f"b_{h}": {"copies": v} for h, v in plain["z"].items()}}))
(A / "logs").mkdir(exist_ok=True)
(A / "logs/stage427b_compare.log").write_text("now READING DONE\n")
# the made-up files' checksums and the matched pair's numbers go into the copies of the two programs, nothing else
sha = {f"{k}{s}": hashlib.sha256((A / file(s)).read_bytes()).hexdigest()[:12] for k, (_, _, file) in T.KINDS.items() for s in T.SEEDS}
for f in (D / "stage418own/own418.py", H / "own447.py"):
    text = re.sub(r'"([a-z]\d+)": "[0-9a-f]{12}"', lambda m: f'"{m[1]}": "{sha[m[1]]}"', f.read_text())
    if f.name == "own418.py":
        text = re.sub(r"^KNOWN = .*$", "KNOWN = " + repr({(k, q): round(mean(k, "side", q), 3) for k in "ce" for q in w}), text, flags=re.M)
    f.write_text(text)
print("made", world, "plain R2", {k: round(float(np.mean(v["side"])), 3) for k, v in plain.items()}, "own, faint", {k: round(v["side"]["faint"], 3) for k, v in known["own"].items()})
