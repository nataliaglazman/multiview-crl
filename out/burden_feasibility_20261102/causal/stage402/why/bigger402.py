"""Stage 402 follow-up: do larger patches' answers add to ordinary contrastive's code? Saved files only (BIGGER.md).

  python bigger402.py ADNI --seed 1 --out ADNI/stage402/why/bigger_s1
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import read402 as R
import score402 as s

BESIDE = ("answers", "answers_3_and_6mm", "answers_12mm", "auto", "last_plain", "local_4000", "local")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adni", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    names_of = dict(plain="code_plain_20000", plain_other="code_plain_other", answers="pc_answers", answers_3_and_6mm="pc_answers_3_and_6mm",
                    answers_12mm="pc_answers_12mm", auto="code_auto", last_plain="pc_last_plain_20000", local_4000="code_local_4000", local="code_local_20000")
    with np.load(a.out.parent / f"s{a.seed}/features.npz") as f:
        n, ids, x = int(f["counts"][0]), f["ids"], {k: f[v] for k, v in names_of.items()}
    reps = {k: (k, v.shape[2], None, v[:, :n], v[:, n:]) for k, v in x.items()}
    names, rows, targets, cov, boot = R.table(a.adni, [ids[:n], ids[n:]])
    masks, m, scores = s.groups(names), len(names), {}
    for view in s.VIEWS:
        got, stacked, held = R.read(reps, rows, n, targets, cov, boot, view)
        for q in ("plain_other", *BESIDE):
            got[f"stack of plain and {q}"] = stacked("plain", q)
        for k, z in got.items():
            scores.setdefault(k, []).append(z)
        print(f"[{time.time() - t0:.0f} s] read {view}", flush=True)
    scores = {k: np.stack(z) for k, z in scores.items()}
    assert all(np.isfinite(z).all() for z in scores.values())

    def sizes(z):
        return np.mean([z @ (q / q.sum(1, keepdims=True)).T for q in masks.values()], axis=0).mean(0)

    out = dict(seed=a.seed, held=int(held), read_people=len(rows))
    for key, cut in (("whole", slice(0, m)), ("own", slice(m, None))):
        by = {k: sizes(z[:, :, cut]) for k, z in scores.items()}

        def over(ref):
            return {k: dict(small=R.interval((v - by[ref])[:, 0]), large=R.interval((v - by[ref])[:, 1])) for k, v in by.items() if k.startswith("stack")}

        out[key] = dict(r2={k: v[0].tolist() for k, v in by.items()}, over_second_plain=over("stack of plain and plain_other"), over_plain=over("plain"))
    with (a.out / "by_measure.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "code", "features", "scan", "r2"])
        for k, z in scores.items():
            for v, view in enumerate(s.VIEWS):
                w.writerows(("whole" if j < m else "own", names[j % m], k, view, round(float(r), 6)) for j, r in enumerate(z[v, 0]))
    (a.out / "bigger.json").write_text(json.dumps(out, allow_nan=False, indent=1))
    print(f"[{time.time() - t0:.0f} s] DONE bigger", flush=True)


if __name__ == "__main__":
    main()
