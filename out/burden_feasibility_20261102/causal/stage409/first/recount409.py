"""Stage 409, check C6: the three words again, from the saved predictions, by other code.   python recount409.py --adni A --out O      the last line is RECOUNT AGREES or RECOUNT DISAGREES"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--adni", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
n = int(os.environ.get("S409_TRAIN", 1121))
who = [i for s in ("train", "val", "test") for i in np.load(a.adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str)]
truth = np.random.default_rng(355).standard_normal(len(who))          # stage 355's draw, as recount364.py writes it
truth = ((truth - truth[:n].mean()) / truth[:n].std())[n:]
said = json.loads((a.out / "result.json").read_text())["answers"]


def score(t, g):
    return 1.0 - float(np.sum(np.square(t - g))) / float(np.sum(np.square(t - np.mean(t))))


def guess(arm, scan):
    with np.load(a.out / "arms" / f"{arm}_{scan}.npz") as z:
        return z["folds"][n:, 0]


got = {(k, s, v): guess(f"32_{k}_s{s}_c3", v) for k in ("con", "start") for s in (42, 1, 2, 3) for v in ("t1", "flair")}
one = {k: score(truth, g) for k, g in got.items()}
high = {v: [one["con", s, v] >= .4 for s in (42, 1, 2, 3)] for v in ("t1", "flair")}
pairs = sum(x and y for x, y in zip(high["t1"], high["flair"]))
main = "HOLDS" if pairs > 2 else ("IN PART" if sum(high["flair"]) > 2 else "NO")
gains = [np.mean([one["con", s, v] - one["start", s, v] for v in ("t1", "flair")]) for s in (42, 1, 2, 3)]
rng, seeds, drawn = np.random.default_rng(409), (42, 1, 2, 3), []
for _ in range(2000):
    rows = rng.integers(len(truth), size=len(truth))
    pick = rng.integers(4, size=4)
    cache = {i: np.mean([score(truth[rows], got["con", seeds[i], v][rows]) - score(truth[rows], got["start", seeds[i], v][rows]) for v in ("t1", "flair")]) for i in set(pick.tolist())}
    drawn.append(np.mean([cache[i] for i in pick.tolist()]))
low, up = np.quantile(drawn, .025), np.quantile(drawn, .975)
learned = "LEARNED" if np.mean(gains) >= .05 and low > 0 else "NOT SHOWN"
plain = [score(truth, guess("32_patterns512", v)) for v in ("t1", "flair")]
without = "NO" if plain[1] < .4 else "HOLDS" if plain[0] >= .4 else "IN PART"
far = max(np.abs(np.array(said["gain"]) - [np.mean(gains), low, up]).max(), np.abs(np.array(said["patterns512"]) - plain).max(),
          np.abs(np.array(said["main reads"]) - [[one["con", s, v] for v in ("t1", "flair")] for s in seeds]).max())
words = [main, learned, without]
print("again:", words, f"; largest distance {far:.1e}")
print("RECOUNT AGREES" if words == [said["main"], said["learned"], said["without a network"]] and far <= 1e-6 else "RECOUNT DISAGREES")
