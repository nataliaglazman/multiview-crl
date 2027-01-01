"""Stage 382, counted again by a second program (gate 7): the amount from the exported codes with stage 345's second reader (recount345.out_of_fold, plain matrix inverses), the bias from the part files with own loops
and weights, and own words.   python recount382.py AMOUNT.json BIAS.json --adni A [--procs 8]        the last line is RECOUNT AGREES or RECOUNT DISAGREES"""

import argparse
import csv
import json
import os
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from scipy.special import stdtrit

import recount345

STAGE = {"swap": 382, "con": 364, "ae": 364}
RUNS = [(k, s) for k in STAGE for s in (1, 2, 3)]
KIND = {"W": "swap", "C": "con", "R": "ae"}
PAIRS = {"QUESTION 1": ("swap", "con"), "QUESTION 3": ("swap", "ae"), "beside": ("con", "ae")}
NAMES = {("swap", "con"): ("the swap helps", "the swap hurts"), ("swap", "ae"): ("contrastive with swaps leads", "the autoencoder leads"), ("con", "ae"): ("contrastive leads", "the autoencoder leads")}


def one(job):
    adni, k, s = job
    ids = np.concatenate([np.load(adni / "bank_n4_96" / f"{x}_ids.npy", allow_pickle=True).astype(str) for x in ("train", "val", "test")])
    n = len(np.load(adni / "bank_n4_96/train_ids.npy", allow_pickle=True))
    with open(adni / "bank_n4_64/manifest.csv") as f:
        ml = {row["subject"]: float(row["mask_ml_t1"]) for row in csv.DictReader(f)}
    volume, part = np.array([ml[i] for i in ids]), np.random.default_rng(355).standard_normal(len(ids))
    volume, part = ((x - x[:n].mean()) / x[:n].std() for x in (volume, part))
    with np.load(adni / f"stage{STAGE[k]}/exports/{k}_32_s{s}_step20000.npz") as d:
        assert np.array_equal(np.concatenate([d[f"ids_{x}"] for x in ("train", "val", "test")]).astype(str), ids)
        code = np.concatenate([np.hstack([d[c][0], d[c][1]]) for c in ("code_train", "code_val", "code_test")]).astype(float)
    guess = recount345.out_of_fold(np.hstack([code, volume[:, None]]), part)
    return part[n:], guess[n:]


def share(truth, guess, who):
    t, g = truth[who], guess[who]
    return 1 - np.mean((t - g) ** 2) / np.var(t)


def amount(adni, d, procs):
    with Pool(procs) as pool:
        got = dict(zip(RUNS, pool.map(one, [(adni, *r) for r in RUNS], chunksize=1)))
    m = len(got["swap", 1][0])
    draws = np.random.default_rng(355).integers(m, size=(1000, m))
    read = {k: share(*x, np.arange(m)) for k, x in got.items()}
    again = {k: np.array([share(*x, w) for w in draws]) for k, x in got.items()}
    far = max(abs(read[k, s] - d["reads"][f"{k}_32_s{s}"]["side"][-1]) for k, s in RUNS)
    words = {}
    for q, (p, r) in PAIRS.items():
        gaps = [read[p, s] - read[r, s] for s in (1, 2, 3)]
        gap = sum(gaps) / 3
        spread = np.std(sum(again[p, s] - again[r, s] for s in (1, 2, 3)) / 3, ddof=1) ** 2
        luck = sum((g - gap) ** 2 for g in gaps) / 2 / 3
        half = stdtrit((spread + luck) ** 2 / (spread**2 / (m - 1) + luck**2 / 2), 0.975) * (spread + luck) ** 0.5
        words[q] = "cannot tell"
        if abs(gap - half) < 0.10 and abs(gap + half) < 0.10:
            words[q] = "no difference that counts"
        if abs(gap) >= 0.10 and abs(gap) > half and len({g > 0 for g in gaps}) == 1:
            words[q] = NAMES[p, r][int(gap < 0)]
        x = d["answers"][f"{p} - {r}; side"]
        far = max(far, abs(gap - x["gap"]), abs(gap - half - x["low"]), abs(gap + half - x["high"]))
        words[q] = words[q], words[q] == x["word"]
    return far, words


def bias(adni, d):
    listed = json.loads((Path(__file__).resolve().parents[1] / "stage371/measures371.json").read_text())["measures"]
    what, end = {x["name"]: x["what"] for x in listed}, {"SV": "inside", "SA": "area", "CV": "volume", "TA": "thickness"}
    ventricle = lambda x: "Ventricle" in what[x]
    horns = lambda x: "InferiorLateralVentricle" in what[x]
    deep = lambda x: any(q in what[x] for q in ("Thalamus", "Caudate", "Putamen", "Pallidum", "Accumbens")) and x.endswith("SV")
    groups = {"253, families alike": lambda x: end[x[-2:]], "the six ventricles": lambda x: "all" if ventricle(x) else None, "the temporal horns": lambda x: "all" if horns(x) else None,
              "the hippocampus": lambda x: "all" if what[x] in ("LeftHippocampus", "RightHippocampus") else None, "deep grey matter": lambda x: "all" if deep(x) else None,
              "the cortex, families alike": lambda x: end[x[-2:]] if x[-2:] != "SV" else None}
    pick = np.random.default_rng(344).integers(0, 3, (1000, 3))
    cache = {}

    def scores(code, how):
        if (code, how) not in cache:
            got = {}
            for path in (adni / "stage382/parts").glob(f"bias_{code}_{how}_*.npz"):
                with np.load(path) as z:
                    way = list(z["ways"].astype(str)).index("a tenth")
                    for m, x in enumerate(z["names"].astype(str)):
                        assert x not in got
                        got[x] = {"reading": 1 - z["unread"][:, :, m], "bias": z["bias"][:, way, :, m]}
            assert len(got) == 253, (code, how, len(got))
            cache[code, how] = got
        return cache[code, how]

    def middle(code, how, y, group):
        boxes = defaultdict(list)
        for x, v in scores(code, how).items():
            box = groups[group](x)
            if box:
                boxes[box].append(v[y])
        x = sum(sum(b) / len(b) for b in boxes.values()) / len(boxes)
        return np.array([sorted(x[:, 0])[1]] + [sorted(x[r, i + 1] for r in pick[i])[1] for i in range(1000)])

    ask, far, seen = {"QUESTION 2": ("W", "C"), "QUESTION 3": ("W", "R"), "beside": ("C", "R")}, 0.0, 0
    ends = lambda v: [v[0], np.percentile(v[1:], 2.5), np.percentile(v[1:], 97.5)]
    for table in ("codes", "gaps"):
        for key, saved in d[table].items():
            who, how, y, group = key.split("; ")
            if group not in groups:
                continue
            mine = ends(middle(who, how, y, group)) if table == "codes" else ends((1 if y == "reading" else -1) * (middle(ask[who][0], how, y, group) - middle(ask[who][1], how, y, group)))
            far, seen = max(far, *(abs(p - q) for p, q in zip(mine, saved["value"] if table == "codes" else saved))), seen + 1
    words = {}
    for q in ask:
        v, lo, hi = ends(-(middle(ask[q][0], "side", "bias", "253, families alike") - middle(ask[q][1], "side", "bias", "253, families alike")))
        clear, inside = lo > 0 or hi < 0, max(abs(lo), abs(hi)) < 0.02
        said = "REAL DIFFERENCE" if clear and abs(v) >= 0.02 else "NO DIFFERENCE THAT COUNTS" if inside else "CLEAR BUT SMALL" if clear else "CANNOT TELL"
        words[q] = said, d["words"][q].startswith(said) and ("less" in d["words"][q]) == (clear and v > 0 and not said.startswith("NO"))
        if q == "QUESTION 2":
            words["clearly more"] = bool(v <= -0.01 and hi < 0), bool(v <= -0.01 and hi < 0) == d["clearly more bias"]
    return far, seen, words


def main():
    p = argparse.ArgumentParser()
    p.add_argument("amount", type=Path)
    p.add_argument("bias", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--procs", type=int, default=8)
    a = p.parse_args()
    far1, words1 = amount(a.adni, json.loads(a.amount.read_text()), a.procs)
    far2, seen, words2 = bias(a.adni, json.loads(a.bias.read_text()))
    same = all(ok for _, ok in [*words1.values(), *words2.values()])
    print(f"RECOUNT the amount: nine reads and three gaps, largest distance {far1:.1e}; the bias: {seen} numbers, {far2:.1e}; the same words: {same}")
    print("RECOUNT AGREES" if far1 < 1e-6 and far2 < 1e-6 and seen > 100 and same else "RECOUNT DISAGREES")


if __name__ == "__main__":
    main()
