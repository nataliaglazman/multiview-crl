"""Stage 364, counted again: stage 345's second reader (recount345.out_of_fold, plain matrix inverses), stage 355's own people of the second program (recount_pilot355.py's lines), and own words for the gaps and answers.

  python recount364.py RESULT.json --adni A [--procs 8]        the last line is RECOUNT AGREES or RECOUNT DISAGREES
"""

import argparse
import csv
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from scipy.special import stdtrit

import recount345


def one(job):
    adni, file, view = job
    ids = np.concatenate([np.load(adni / "bank_n4_96" / f"{s}_ids.npy", allow_pickle=True).astype(str) for s in ("train", "val", "test")])
    n = len(np.load(adni / "bank_n4_96/train_ids.npy", allow_pickle=True))
    with open(adni / "bank_n4_64/manifest.csv") as f:
        ml = {row["subject"]: float(row["mask_ml_t1"]) for row in csv.DictReader(f)}
    volume, part = np.array([ml[i] for i in ids]), np.random.default_rng(355).standard_normal(len(ids))
    volume, part = ((x - x[:n].mean()) / x[:n].std() for x in (volume, part))
    with np.load(file) as d:
        assert np.array_equal(np.concatenate([d[f"ids_{s}"] for s in ("train", "val", "test")]).astype(str), ids)
        code = np.concatenate([d[k][view] for k in ("code_train", "code_val", "code_test")]).astype(float)
    guess = recount345.out_of_fold(np.hstack([code, volume[:, None]]), part)
    return part[n:], guess[n:]


def share(truth, guess, who):
    t, g = truth[who], guess[who]
    return 1 - np.mean((t - g) ** 2) / np.var(t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--procs", type=int, default=8)
    a = p.parse_args()
    d = json.loads(a.result.read_text())
    at = [(k, c, s, step, v) for k in ("con", "ae") for c in ("32", "32x4") for s in (1, 2, 3) for step in (0, 20000) for v in (0, 1)]
    with Pool(a.procs) as pool:
        got = dict(zip(at, pool.map(one, [(a.adni, a.adni / f"stage364/exports/{k}_{c}_s{s}_step{step:05d}.npz", v) for k, c, s, step, v in at], chunksize=1)))
    m = len(next(iter(got.values()))[0])
    everyone, draws = np.arange(m), np.random.default_rng(355).integers(m, size=(1000, m))
    read = {k: share(*x, everyone) for k, x in got.items()}
    far = max(abs(read[k, c, s, step, v] - d["reads"][f"{k}_{c}_s{s}"][("t1", "flair")[v]][0 if step == 0 else -1]) for k, c, s, step, v in at)
    words, off = {}, 0.0
    for q, c, v in (("A", "32", 1), ("B", "32x4", 0)):
        gaps = [read["con", c, s, 20000, v] - read["ae", c, s, 20000, v] for s in (1, 2, 3)]
        gap = sum(gaps) / 3
        spread = np.std([np.mean([share(*got["con", c, s, 20000, v], w) - share(*got["ae", c, s, 20000, v], w) for s in (1, 2, 3)]) for w in draws], ddof=1) ** 2
        luck = sum((g - gap) ** 2 for g in gaps) / 2 / 3
        df = (spread + luck) ** 2 / (spread**2 / (m - 1) + luck**2 / 2)
        half = stdtrit(df, 0.975) * (spread + luck) ** 0.5
        start = np.mean([read[k, c, s, 0, v] for k in ("con", "ae") for s in (1, 2, 3)])
        above = {k: np.mean([read[k, c, s, 20000, v] for s in (1, 2, 3)]) - start >= 0.10 for k in ("con", "ae")}
        words[q] = "cannot tell"
        if abs(gap - half) < 0.10 and abs(gap + half) < 0.10:
            words[q] = "no difference that counts"
        if min(gaps) > 0 and gap >= 0.10 and gap > half and above["con"]:
            words[q] = "contrastive leads"
        if max(gaps) < 0 and gap <= -0.10 and -gap > half and above["ae"]:
            words[q] = "the autoencoder leads"
        x = d["cells"][f"{c} {('t1', 'flair')[v]}"]
        off = max(off, abs(gap - x["gap"]), abs(gap - half - x["low"]), abs(gap + half - x["high"]))
    ok = far < 1e-6 and off < 1e-6 and words == d["answers"]
    print(f"RECOUNT {len(at)} reads; largest distance {far:.1e}; gaps and intervals {off:.1e}; same answers: {words == d['answers']}")
    print("RECOUNT AGREES" if ok else "RECOUNT DISAGREES")


if __name__ == "__main__":
    main()
