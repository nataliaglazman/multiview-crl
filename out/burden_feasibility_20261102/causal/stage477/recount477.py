"""Stage 477, counted again (RULES.md, check 5), without read477.py and words477.py: stage 345's second reader (plain matrix inverses), stage 364's own way to find the people of the second program, and the words written again from the rules.
  python recount477.py RESULT.json O --adni A [--procs 8]        the last line is RECOUNT AGREES or RECOUNT DIFFERS"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
from scipy.special import stdtrit

import recount364

LAST = int(os.environ.get("S477_STEPS", 20000))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--procs", type=int, default=8)
    a = p.parse_args()
    d = json.loads(a.result.read_text())
    new = [t for t in d["runs"]]
    jobs = [(t, v) for t in new + ["U1", "U2", "U3"] for v in (0, 1)]
    file = lambda t: a.adni / (f"stage364/exports/con_32_s{t[1]}_step{LAST:05d}.npz" if t[0] == "U" else f"stage477/exports/{t}_step{LAST:05d}.npz")
    with Pool(a.procs) as pool:
        got = dict(zip(jobs, pool.map(recount364.one, [(a.adni, file(t), v) for t, v in jobs], chunksize=1)))
    m = len(next(iter(got.values()))[0])
    everyone, draws = np.arange(m), np.random.default_rng(355).integers(m, size=(1000, m))
    read = {k: np.array([recount364.share(*x, w) for w in (everyone, *draws)]) for k, x in got.items()}
    far = max([abs(read[t, v][0] - d["runs"][t][("t1", "flair")[v]][-1]) for t in new for v in (0, 1)] + [abs(read[t, v][0] - d["usual"][t]["last"][v]) for t in ("U1", "U2", "U3") for v in (0, 1)])
    same, off = True, 0.0
    for k in "ABC":
        if k not in d["arms"]:
            same &= sum(t[0] == k for t in new) < 3
            continue
        said, words = d["arms"][k], []
        for v, name in enumerate(("T1", "FLAIR")):
            arm, usual = ([np.where(read[f"{x}{s}", v] > 0, read[f"{x}{s}", v], 0) for s in (1, 2, 3)] for x in (k, "U"))   # below 0: nothing found
            each = [x[0] - y[0] for x, y in zip(arm, usual)]
            gain = sum(each) / 3
            people = np.var(sum(x[1:] - y[1:] for x, y in zip(arm, usual)) / 3, ddof=1)
            luck = sum((g - gain) ** 2 for g in each) / 2 / 3
            both = people + luck
            half = stdtrit(both**2 / (people**2 / (431 - 1) + luck**2 / 2), .975) * both**.5 if both > 0 else 0.0
            if min(each) > 0 and gain >= .10 and gain > half:
                word = "BROUGHT BACK" if min(x[0] for x in arm) >= .40 else "PARTLY"
            else:
                word = "NO GAIN THAT COUNTS" if gain + half < .10 else "CAN'T TELL"
            words.append(word)
            off = max(off, abs(gain - said[name]["gain"]), abs(gain - half - said[name]["low"]), abs(gain + half - said[name]["high"]))
            same &= word == said[name]["word"]
        t1, flair = (w == "BROUGHT BACK" for w in words)
        whole = "BRINGS THE FACTOR BACK" if t1 and flair else "FROM ONE SCAN TYPE ONLY (T1)" if t1 else "FROM ONE SCAN TYPE ONLY (FLAIR)" if flair else "IN PART" if "PARTLY" in words else "DOES NOT" if words == ["NO GAIN THAT COUNTS"] * 2 else "CAN'T TELL"
        same &= whole == said["word"]
        print(f"{k}: {whole}; T1 {words[0]}, FLAIR {words[1]}")
    print(f"{len(jobs)} reads again; largest distance {far:.1e}; gains and intervals {off:.1e}; the same words: {same}")
    print("RECOUNT AGREES" if far <= 1e-3 and off <= 1e-3 and same else "RECOUNT DIFFERS")


if __name__ == "__main__":
    main()
