"""Stage 418, attempt B2 (rules: RULES_H.md): untrained networks on the three levels of detail. Processor only.
  python inputs418.py quick|levels|up|again --adni A --out O
  python inputs418.py rule --adni A --out O --first FOLDER_OF_B      group results only"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import layers409 as L
import levels418 as V
import look418 as K

NEW = {"levels": "three levels", "up": "three levels turned up"}
AGAIN = "equal turned up"


def volumes(vox, parts, shape):
    """People x channels x scan from the values at the brain's voxels."""
    out = []
    for (at, x), p in zip(vox, parts):
        brain, _, _ = K.spreads(x)
        full = np.zeros((len(x), len(p), int(np.prod(shape))), np.float32)
        for c, y in enumerate(p):
            full[:, c, at[brain]] = y
        out.append(full.reshape(len(x), len(p), *shape))
    return out


def three(what, vox, shape):
    parts = []
    for at, x in vox:
        p = V.levels(at, x, shape)
        parts.append(np.split(K.turned_up(np.concatenate(p, axis=1)), 3, axis=1) if what == "up" else p)
    return volumes(vox, parts, shape)


def wider(nets, seed):
    """The first layer drawn new for three channels; everything after it stays."""
    for v, net in enumerate(nets):
        with torch.random.fork_rng():
            torch.manual_seed(41800 + 10 * seed + v)
            old = net[0]
            net[0] = nn.Conv3d(3, old.out_channels, 4, stride=2, padding=1).eval()
    return nets


def layers_of(nets, scans):
    out = {k: [None, None] for k in L.LAYERS}
    with torch.no_grad():
        for v, net in enumerate(nets):
            got = {k: [] for k in L.LAYERS}
            for i in range(0, len(scans[v]), 32):
                third = net[:L.LAYERS["c3"]](torch.from_numpy(scans[v][i:i + 32]))
                last = net[L.LAYERS["c3"]:L.LAYERS["last"]](third)
                for k, y in (("c3", third.flatten(1)), ("last", last), ("code", net[L.LAYERS["last"]:](last))):
                    got[k].append(y.numpy())
            for k in got:
                out[k][v] = np.concatenate(got[k])
    return out


def run(a, few=False):
    r = V.begin(a, few)
    scans = L.bank(a.adni, "32", (12, 6) if few else None)
    vox, shape = K.flat(scans), scans[0].shape[1:]
    del scans
    for what in ("levels", "up", "again") if few else (a.what,):
        if what == "again":
            full = volumes(vox, [[K.turned_up(K.equal(x))[:, K.spreads(x)[0]]] for _, x in vox], shape)
        else:
            full = three(what, vox, shape)
        L.say(what, [x.shape for x in full], [round(float(x.std()), 3) for x in full])
        for s in L.SEEDS[:1] if few or what == "again" else L.SEEDS:
            nets = L.load(L.files(a.adni, "start", "32", s)[0], 0, shape[-1], "cpu")
            for layer, got in layers_of(nets if what == "again" else wider(nets, s), full).items():
                r.add(f"{AGAIN if what == 'again' else NEW[what]} start s{s} {layer}", got)
            L.say(what, s, "handed over")
    r.wait(a.what)
    print("PART DONE", flush=True)


def rule(a):
    _, own, _ = L.people(a.adni)
    y, pred, r2, fake = V.table(a.out, own)
    _, _, before, _ = V.table(a.first, own)
    seeds, bad, lines, means = L.SEEDS, [], [], {}
    one = f"{AGAIN} start s{seeds[0]} code"
    gap = max(abs(p - q) for p, q in zip(r2[one], before[one]))
    if not gap <= .005:
        bad.append(f"{one} reads {gap:.4f} away from attempt B")
    for name, t, f in [(i, before, None) for i in K.INPUTS] + [(i, r2, fake) for i in NEW.values()]:
        for k in L.LAYERS:
            names = [f"{name} start s{s} {k}" for s in seeds]
            if f and k == "code" and not max(f[q] for q in names) < .05:
                bad.append(f"{name}: shuffled amounts are read")
            m = float(np.mean([t[q] for q in names]))
            if k == "code":
                means[name] = m
            lines.append(f"{name}, {k}: T1 " + " ".join(f"{t[q][0]:.2f}" for q in names) + " | FLAIR " + " ".join(f"{t[q][1]:.2f}" for q in names) + f" | mean {m:.3f}")
    order = sorted(means, key=means.get, reverse=True)
    lead = means[order[0]] - means[order[1]]
    lines = [f"INPUT FOR G1: {order[0]} (code {means[order[0]]:.3f}); next: {order[1]} ({means[order[1]]:.3f}); {'a clear lead' if lead >= .05 else 'no clear lead'}", f"attempt B again, gap {gap:.5f}"] + lines
    res = {"input": order[0], "means": means, "reads": r2}
    if bad:
        lines, res = [f"CHECK FAILS {b}" for b in bad], {"checks failed": bad}
    V.finish(a.out, "result", res, lines, bad)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("quick", "levels", "up", "again", "rule"))
    for f in ("--adni", "--out", "--first"):
        q.add_argument(f, type=Path)
    a = q.parse_args()
    K.free()
    for x in ("arms", "logs", "parts", "quick/arms"):
        (a.out / x).mkdir(parents=True, exist_ok=True)
    rule(a) if a.what == "rule" else run(a, a.what == "quick")
