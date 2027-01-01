"""Stage 402 follow-up, third script: is the local task worth another try on aligned scans? Processor only, nothing trained.

At 2 mm there are stored and aligned scans of the same people. The local task's answers are computed on both, as at 1 mm,
and the 253 FreeSurfer measures are read from them, alone and beside ordinary contrastive's 1 mm code. If even the answers
themselves add nothing to that code, a network trained to predict them has nothing to gain on these measures.

  python aligned402.py ADNI --seed 1 --out ADNI/stage402/why/aligned_s1
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

import collect402 as K
import read402 as R
import score402 as s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adni", type=Path)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    adni, t0, device = a.adni, time.time(), "cuda" if torch.cuda.is_available() else "cpu"
    stored, n_old, ids_old = K.load(adni / "bank_n4_96")
    lined, n_new, ids = K.load(adni / "bank_n4_96_coreg")
    where = {x: i for i, x in enumerate(ids_old)}
    same, n = np.array([where[x] for x in ids]), n_new[0]
    with np.load(a.out.parent / f"s{a.seed}/features.npz") as f:
        assert np.array_equal(f["ids"], ids_old)
        last = max(int(k.split("_")[-1]) for k in f.files if k.startswith("code_plain_") and k != "code_plain_other")
        x = dict(plain=f[f"code_plain_{last}"][:, same], plain_other=f["code_plain_other"][:, same], local=f[f"code_local_{last}"][:, same])
    out = dict(seed=a.seed, people=[int(n), int(len(ids) - n)], agreement={})
    with torch.no_grad():
        for name, banks, rows in (("stored", stored, same), ("aligned", lined, np.arange(len(ids)))):
            for key, scales, block in (("2mm", (1,), 3), ("2_4mm", (1, 2), 6)):
                p, own, (new,), _, _ = K.fit_and_read(banks, rows[:n], [rows[n:]], scales, block, device)
                both, w = torch.cat([own.flatten(2), new.flatten(2)], 1), (p / len(p)).flatten()
                label = f"{name}_{key}"
                out["agreement"][label] = K.r_squared(new, p)
                out.setdefault("held512", {})[label] = [K.A.held(own[v].flatten(1), new[v].flatten(1), 512, p)[0] for v in range(2)]
                x[label] = np.stack([K.components(both[v], n, device, a.seed, w).numpy() for v in range(2)])
                x[label + "_512"] = np.stack([K.components(both[v], n, device, a.seed, w, 512).numpy() for v in range(2)])
                K.say(label, out["agreement"][label], out["held512"][label])
    del stored, lined
    answers = [k for k in x if k.startswith(("stored", "aligned"))]
    reps = {k: (k, v.shape[2], None, v[:, :n], v[:, n:]) for k, v in x.items()}
    names, rows, targets, cov, boot = R.table(adni, [ids[:n], ids[n:]])
    masks, m, scores = s.groups(names), len(names), {}
    for view in s.VIEWS:
        got, stacked, held = R.read(reps, rows, n, targets, cov, boot, view)
        for q in ("plain_other", "local", *answers):
            got[f"stack of plain and {q}"] = stacked("plain", q)
        for k, z in got.items():
            scores.setdefault(k, []).append(z)
        K.say("read", view, len(reps), "sets of features,", held, "people held out")
    scores = {k: np.stack(z) for k, z in scores.items()}
    assert all(np.isfinite(z).all() for z in scores.values())

    def sizes(z):
        return np.mean([z @ (q / q.sum(1, keepdims=True)).T for q in masks.values()], axis=0).mean(0)

    out.update(held=int(held), read_people=len(rows))
    for key, cut in (("whole", slice(0, m)), ("own", slice(m, None))):
        by = {k: sizes(z[:, :, cut]) for k, z in scores.items()}
        ref = by["stack of plain and plain_other"]
        out[key] = dict(r2={k: v[0].tolist() for k, v in by.items()},
                        over_second_plain={k: dict(small=R.interval((v - ref)[:, 0]), large=R.interval((v - ref)[:, 1])) for k, v in by.items() if k.startswith("stack")},
                        aligned_minus_stored={k: dict(small=R.interval((by[f"aligned_{k}"] - by[f"stored_{k}"])[:, 0]), large=R.interval((by[f"aligned_{k}"] - by[f"stored_{k}"])[:, 1]))
                                              for k in ("2mm", "2_4mm")})
    with (a.out / "by_measure.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "code", "features", "scan", "r2"])
        for k, z in scores.items():
            for v, view in enumerate(s.VIEWS):
                w.writerows(("whole" if j < m else "own", names[j % m], k, view, round(float(r), 6)) for j, r in enumerate(z[v, 0]))
    (a.out / "aligned.json").write_text(json.dumps(out, allow_nan=False, indent=1))
    print(f"[{time.time() - t0:.0f} s] DONE aligned", flush=True)


if __name__ == "__main__":
    main()
