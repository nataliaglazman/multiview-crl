"""Stage 345, a check added AFTER its result (all 20 networks read .00): are the codes sound, and do the spots reach them at all?

  python control345.py list                                      the networks whose clean scans are exported: run, arm, condition
  python control345.py check OUT.json --adni A --clean DIR       the reads; prints and saves group results only

1. Known: brain volume read from each of the 20 networks' codes (its stopping point) by the reader that found nothing of the spots.
2. Moved, seed 42: the same network's codes of the scans WITHOUT the spots (DIR) against its saved codes. How far do the spots move a code, measured against the differences
   between people? Does that movement follow the amount? And, as a rough guide only, from which strength would the amount be read if the movement grew in proportion?
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import score345 as Q

MOVED = [f"{d}_{k}_s42" for d in Q.ARMS for k in Q.KINDS]
TIMES = (1, 2, 4, 8, 16, 32, 64)


def reads(x, y, n):
    """R2 in the people that no network trained on."""
    import code_to_code as T
    import core281
    import score305
    import spot340 as S

    _, p = core281.cross_predict(x, y[:, None], T.fold_list(len(y)), score305.predict_blocks(x.shape[1]))
    return float(S.r2(y[n:], p["kernel"][n:, 0], np.arange(len(y) - n)[None])[0])


def one(job):
    part, adni, clean = job
    import score260

    score260.CURRENT["label"] = part
    n, volume, own, ids = Q.people(adni)
    step = json.loads((adni / f"stage345/curves/{part}.json").read_text())["stop"]
    files, out = Q.files_of(adni, part), {"stop": step}
    code, start = Q.codes(files[step], step, ids), Q.codes(files[0], 0, ids)
    out["volume"] = [reads(x, volume, n) for x in code]
    out["volume_untrained"] = [reads(x, volume, n) for x in start]
    if part in MOVED:
        without = Q.codes(clean / files[step].name, step, ids)
        out["moved"] = {}
        for v, name in enumerate(Q.VIEWS):
            d = code[v] - without[v]
            size = lambda x: float(np.sqrt((x[n:].std(0) ** 2).mean()))
            out["moved"][name] = {"share": size(d) / size(without[v]), "follows": reads(np.column_stack([d, volume]), own, n),
                                  "times": {str(k): reads(np.column_stack([without[v] + k * d, volume]), own, n) for k in TIMES}}
    return part, out


def check(out, adni, clean):
    with Pool(20) as pool:
        got = dict(pool.imap_unordered(one, [(p, adni, clean) for p in Q.RUNS], chunksize=1))
    f = lambda x: f"{x:.2f}"
    print("1. Brain volume read from the codes, the mean of five runs (lowest), T1 and FLAIR; untrained")
    for k in Q.KINDS:
        for d in Q.ARMS:
            x = np.array([got[f"{d}_{k}_s{s}"]["volume"] for s in Q.SEEDS])
            u = np.array([got[f"{d}_{k}_s{s}"]["volume_untrained"] for s in Q.SEEDS]).mean(0)
            print(f"  {k}, {d}: T1 {f(x[:, 0].mean())} ({f(x[:, 0].min())}), FLAIR {f(x[:, 1].mean())} ({f(x[:, 1].min())}); untrained {f(u[0])}, {f(u[1])}")
    print("2. Seed 42, with and without the spots: the movement as a share of the differences between people | read of the amount from the movement alone | "
          f"read of the amount if the movement were {', '.join(map(str, TIMES))} times larger")
    for p in MOVED:
        for v in Q.VIEWS:
            m = got[p]["moved"][v]
            print(f"  {p} {v}: {m['share']:.4f} | {f(m['follows'])} | {' '.join(f(m['times'][str(k)]) for k in TIMES)}")
    Path(out).write_text(json.dumps(got, indent=1) + "\n")
    print("CONTROL READ")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=("list", "check"))
    a.add_argument("out", type=Path, nargs="?")
    a.add_argument("--adni", type=Path)
    a.add_argument("--clean", type=Path)
    a = a.parse_args()
    if a.what == "list":
        for p in MOVED:
            print(Q.run_name(*Q.RUNS[p]), Q.ARMS[Q.RUNS[p][0]], p)
    else:
        check(a.out, a.adni, a.clean)
