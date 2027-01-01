"""Replay a frozen, seed-specific local loss weight. Scale only reconstruction."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def history(folder, seed, steps):
    """Invert the original log-weight update. Pin at each saved checkpoint."""
    folder = Path(folder)
    ref = json.loads((folder / f"curves/auto_s{seed}.json").read_text())
    lines = (folder / f"logs/auto_s{seed}.log").read_text().splitlines()
    if ref["seed"] != seed or ref["curve"][-1]["step"] != steps:
        raise ValueError("wrong reference")
    anchor = {r["step"]: float(r["small"]["weight now"]) for r in ref["curve"][1:]}
    ratio = {int(p[1]): float(p[2]) / float(p[3]) for p in map(str.split, lines) if p and p[0] == "ratio462"}
    if sorted(ratio) != [1, *range(50, steps + 1, 50)] or len(anchor) != 10:
        raise ValueError("incomplete log")
    logw = np.zeros(steps + 1)
    for t in range(50, steps + 1, 50):
        logw[t : t + 50] = logw[t - 1] + (0.7 / 0.3) * np.log(ratio[t])
    first = min(anchor)
    logw += np.log(anchor[first]) - logw[first]
    weights = np.exp(logw)
    error = max(abs(weights[k] / v - 1) for k, v in anchor.items())
    if not (error < 1e-4 and np.isfinite(weights).all() and weights.min() > 0):
        raise ValueError(f"replay drift {error}")
    for step, v in anchor.items():
        weights[step:] *= v / weights[step]
    digest = hashlib.sha256(weights.astype("<f4").tobytes()).hexdigest()[:16]
    return weights, error, digest


def settings(eighths, digest):
    return f"own scan, second look, reconstruction {eighths}/8, local replay {digest}"


def objective(main, term, weight, eighths):
    return (eighths / 8) * main + weight * term if eighths else weight * term


def train(fraction, folder, *args):
    import local420 as local
    import whole420 as previous
    import warm
    from gradients475 import geometry

    seed = int(args[args.index("--seed") + 1])
    strength = int(fraction)
    if strength not in (0, 1, 2, 4) or "--recon-only" not in args:
        raise ValueError("unexpected objective")
    weights, error, digest = history(folder, seed, int(args[3]))
    print("coefficient replay", digest, error, flush=True)
    actual_prepare = local.prepare
    network = []

    def prepare(model, units, arguments):
        network.append(model)
        return actual_prepare(model, units, arguments)

    def add(self, main, term, code, step):
        if step == 1 or step % 50 == 0:
            self.now.fill_(float(weights[step]))
            print("weight475", step, float(self.now), strength, flush=True)
        if strength and (step == 1 or step % 200 == 0):
            stats = geometry(network[0], code, term, main, float(self.now), strength / 8)
            print("training475", step, json.dumps(stats, allow_nan=False), flush=True)
        return objective(main, term, self.now, strength)

    nearest = warm.cb.nearest_neighbours

    def track(*a, **kwargs):
        x = nearest(*a, **kwargs)
        print("neighbours475", hashlib.sha256(np.asarray(x).tobytes()).hexdigest(), flush=True)
        return x

    warm.cb.nearest_neighbours = track
    local.prepare, local.OwnMatches.add = prepare, add
    local.settings = lambda: settings(strength, digest)
    return previous.train("share=1", "second", *args)


def check(folder, seed, strength, steps, curve, log):
    steps, seed, strength = int(steps), int(seed), int(strength)
    weights, error, digest = history(folder, seed, steps)
    c = json.loads(Path(curve).read_text())
    a = json.loads((Path(folder) / f"curves/auto_s{seed}.json").read_text())
    text = Path(log).read_text().splitlines()
    if c["settings"] != settings(strength, digest):
        raise ValueError("wrong weight")
    got = {int(p[1]): (float(p[2]), int(p[3])) for p in map(str.split, text) if p and p[0] == "weight475"}
    assert sorted(got) == [1, *range(50, steps + 1, 50)]
    for i, (v, j) in got.items():
        assert np.isclose(v, weights[i], rtol=1e-6, atol=0) and j == strength
    for u, v in zip(c["curve"], a["curve"], strict=True):
        if u["step"]:
            assert np.isclose(u["small"]["weight now"], v["small"]["weight now"], rtol=1e-6, atol=0)
        else:
            for k in ("validation", "training"):
                assert abs(u["small"][k]["loss"] - v["small"][k]["loss"]) < 0.002
            assert abs(u["heldout_recon"] - v["heldout_recon"]) < 0.002

    def first(lines, label):
        return next(line.split()[1] for line in lines if line.startswith(label + " "))

    old = (Path(folder) / f"logs/auto_s{seed}.log").read_text().splitlines()
    assert first(text, "neighbours475") == first(old, "neighbours462")
    online = {int(t.split()[1]) for t in text if t.startswith("training475 ")}
    assert online == ({1, *range(200, steps + 1, 200)} if strength else set())
    print("REPLAY AND INITIALIZATION PASS", seed, strength, error)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "settings":
        print(settings(int(args[0]), history(args[1], int(args[2]), int(args[3]))[-1]))
    else:
        sys.exit(dict(train=train, check=check)[cmd](*args))
