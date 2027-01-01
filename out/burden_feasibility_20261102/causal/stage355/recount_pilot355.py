"""Stage 355, the pilot counted again: the codes at the last step read with stage 345's second program (recount345.py's own reader, plain matrix inverses), own people, own words.

  python recount_pilot355.py RESULT.json --adni A [--procs 8]
"""

import argparse
import csv
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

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
    miss = part[n:] - recount345.out_of_fold(np.hstack([code, volume[:, None]]), part)[n:]
    return 1 - (miss**2).sum() / ((part[n:] - part[n:].mean()) ** 2).sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--procs", type=int, default=8)
    a = p.parse_args()
    d = json.loads(a.result.read_text())
    old = {"S": "stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz", "Q": "stage344/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aerecon_scanonly_s{}_step20000.npz"}
    at = [(t, v) for t in d["reads"] for v in (0, 1)]
    file = lambda t: a.adni / (old[t.split("_")[1]].format(t.split("_s")[1]) if t.startswith("nospot") else f"stage355/exports/{t}_step{d['reads'][t]['steps'][-1]:05d}.npz")
    with Pool(a.procs) as pool:
        mine = dict(zip(at, pool.map(one, [(a.adni, file(t), v) for t, v in at], chunksize=1)))
    far = max(abs(mine[t, v] - d["reads"][t][("t1", "flair")[v]][-1]) for t, v in at)
    worst = {t: min(mine[t, 0], mine[t, 1]) for t in d["reads"] if not t.startswith("nospot")}
    top = max(d["passing"])
    if worst[f"con_{top}"] < 0.30:
        word, asked = None, {f"{m}_{top}{x}" for m in ("con", "ae") for x in ("", "x4")}
    else:
        asked = {f"{m}_{c}" for m in ("con", "ae") for c in d["passing"]}
        gap = sorted((-(worst[f"con_{c}"] - worst[f"ae_{c}"]), c) for c in d["passing"] if worst[f"con_{c}"] >= 0.30)
        word = gap[0][1] if gap and -gap[0][0] >= 0.10 else None
    ok = far < 1e-6 and word == d["pick"] and asked == set(worst)
    print(f"RECOUNT {len(at)} reads; largest distance {far:.1e}; the pick {word}, the program's {d['pick']}")
    print("CLOSE CALLS (a lower read within .02 of .30):", ", ".join(f"{t} {x:.3f}" for t, x in worst.items() if abs(x - 0.30) < 0.02) or "none")
    print("RECOUNT AGREES" if ok else "RECOUNT DISAGREES")


if __name__ == "__main__":
    main()
