#!/usr/bin/env python3
"""A small made-up study in the real file layout, to rehearse new417.py from start to end. No real data.
usage: python mock417.py FOLDER [people], then run new417.py with FOLDER/args.txt and FOLDER on PYTHONPATH"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import new417 as N

out, n = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 320
r, box, old = np.random.default_rng(417), 96, 140
for d in ("extra", "bank", "places"):
    (out / d).mkdir(parents=True, exist_ok=True)
g = np.stack(np.meshgrid(*[np.arange(box) - 47.5] * 3, indexing="ij"))
centre = np.array([[0, -8, 12], [0, 6, -14], [0, 2, 2], [0, 26, -20], [0, 8, 4], [0, -12, 8], [0, -6, 0], [0, -2, -2],
                   [0, 14, -14], [0, 0, -18], [0, 16, -26], [0, 34, -26]], float)[:, :, None, None, None]
side = np.array([5, 24, 0, 0, 10, 12, 22, 16, 22, 20, 0, 0], float)  # half the distance between left and right
radius = np.array([7, 3, 4, 5, 6, 5, 6, 4, 5, 4, 7, 13], float)
bright = np.array([-3, -3, -3, -3, .6, .8, .7, .5, .4, .4, -.4, .3])
spread = np.array([.4, .4, .3, .3, .1, .12, .1, .1, .12, .12, .08, .08])
far = np.stack([np.sqrt(((np.stack([np.abs(g[0]) - side[s], g[1], g[2]]) - centre[s]) ** 2).sum(0)) for s in range(12)])
brain = (g[0] / 34) ** 2 + (g[1] / 42) ** 2 + (g[2] / 36) ** 2 < 1
wave = [np.sin(2 * np.pi * (g * r.normal(size=(3, 1, 1, 1)) / 30).sum(0) + r.uniform(0, 6)) for _ in range(12)]


def person(size):
    """Two scans of one made-up person, scaled like the bank's."""
    inside = 1 / (1 + np.exp(2 * (far - (radius * np.exp(size / 3))[:, None, None, None])))
    cortex, scans = sum(a * w for a, w in zip(r.normal(size=12) * .25, wave)), []
    for tone in (1.0, 0.8):
        x = cortex + tone * (bright[:, None, None, None] * inside).sum(0) + .15 * r.normal(size=brain.shape)
        x = np.where(brain, (x - x[brain].mean()) / x[brain].std(), 0)
        scans.append(x.astype(np.float16))
    return scans


def sizes(k, shift=0.0):
    return r.normal(size=(k, 1)) * np.array([.25, .2, .15, .1, 0, 0, 0, 0, -.05, -.05, 0, 0]) + shift + spread * r.normal(size=(k, 12))


def save(folder, name, ids, size):
    x = [person(s) for s in size]
    np.save(folder / f"{name}_ids.npy", ids)
    for m, k in enumerate(N.SCANS):
        np.save(folder / f"{name}_{k}.npy", np.stack([y[m] for y in x]))


study = np.sort(r.choice(4, n, p=[.45, .27, .2, .08]))
size = sizes(n, .05 * study[:, None])
total = n + 12
order = r.permutation(total)
ids = np.array([f"ADNI_MRI/sub-M{i}/ses-1" for i in range(total)]).astype("<U33")
all_sizes = sizes(total)
for i in range(n):
    ids[order[i]], all_sizes[order[i]] = f"{N.STUDIES[study[i]]}/sub-M{i}/ses-{1 + i % 2}", size[i]
save(out / "extra", "train", ids, all_sizes)
np.save(out / "keep.npy", np.sort(order[: n + 6]).astype(np.int64))
item = "<item><number>{}</number><name>{}</name><tissues>1</tissues><volumeProb>{:.6f}</volumeProb><volumeCat>1</volumeCat><units>ml</units></item>"
for i in range(n):
    head = 1400 * np.exp(.09 * r.normal())
    v = np.exp(size[i] + .04 * r.normal(size=12)) * radius**3 / 100 * head / 1400
    rows = [(q, x / len(labels)) for labels, x in zip(N.PARTS.values(), v) for q in labels]
    rows += [(q, 5.0) for q in N.OUTSIDE] + [("Non-ventricular CSF", .2 * head), ("Left Frontal White Matter", .7 * head)]
    if i == 7:
        rows = [(q, 0.0 if q == "4th Ventricle" else x) for q, x in rows]
    where, who, visit = ids[order[i]].split("/")
    folder = out / "gif" / where / "derivatives" / "GIF" / who / visit / ("" if where == "EPAD" else "anat")
    folder.mkdir(parents=True, exist_ok=True)
    if i != 5:
        (folder / f"{who}_{visit}_run-1_XML.xml").write_text("<document><labels>" + "".join(item.format(k, q, x) for k, (q, x) in enumerate(rows)) + "</labels></document>")
save(out / "bank", "train", np.array([f"M{i}" for i in range(old)], dtype=object), sizes(old))
save(out / "bank", "test", np.array([f"T{i}" for i in range(20)], dtype=object), sizes(20))
place = (1 / (1 + np.exp(2 * (far[:10] - radius[:10, None, None, None])))).astype(np.float32)
for q, k in enumerate((30, 28)):
    np.savez(out / "places" / f"moved_{q:02d}.npz", n=k, maps=place * k)
(out / "warm.py").write_text('''import torch
import torch.nn as nn


def enc():
    return nn.Sequential(nn.Conv3d(1, 8, 4, 4), nn.GELU(), nn.Conv3d(8, 16, 4, 4), nn.GELU(), nn.Flatten(), nn.Linear(16 * 216, 512))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.encoder_v1 = enc(), enc()


def load_ae_run(run, device, trained=True):
    torch.manual_seed(sum(map(ord, run)))
    return {}, Model().to(device).eval(), None, False, 0
''')
sys.path.insert(0, str(out))
plan = [dict(kind=k, seed=s, run=f"{k}{s}") for k in ("contrastive", "autoencoder", "tuned autoencoder", "untrained") for s in (42, 1, 2)]
files = []
for item, (kind, seed, net) in zip(plan, N.networks(plan, "cpu")):
    files.append("" if kind == "untrained" else str(out / f"codes_{item['run'].replace(' ', '_')}.npz"))
    if files[-1]:
        np.savez(files[-1], **{f"code_{s}": np.stack([N.encode(net[m], N.pictures(out / "bank" / f"{s}_{k}.npy", range(old if s == "train" else 20)), "cpu").numpy()
                                                      for m, k in enumerate(N.SCANS)]) for s in ("train", "test")})
(out / "plan.json").write_text(json.dumps(plan))
(out / "exports.json").write_text(json.dumps(files))
args = dict(bank="bank", extra="extra", keep="keep.npy", gif="gif", places="places", plan="plan.json", exports="exports.json", out="out")
(out / "args.txt").write_text(" ".join(f"--{k} {out / v}" for k, v in args.items()) + f" --least {n // 2}\n")
print("made-up study ready:", n, "people")
