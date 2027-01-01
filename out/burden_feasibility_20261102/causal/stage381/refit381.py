"""Stage 381: ten of the 100 diffusion measures of outside381.py fitted again with stage 380's second program (refit380.predictions: its own reader, studies and bias, none of ways323, bias304 or rest380).
Exit 1 if it disagrees with the saved numbers. No training. Group results only.   python refit381.py SAVED.json OUT.json INPUT_FLAGS"""
import argparse
import json
import sys
import time
import zlib
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import refit380 as Q

G = {}


def one(name):
    m = G["y"][:, G["names"].index(name)]
    m = (m - m.mean()) / m.std()
    r = np.random.default_rng([304, zlib.crc32(name.encode())])
    treat = 1.0 * (r.random((len(m), Q.STUDIES)) < 0.1 + 0.8 / (1 + np.exp(-m))[:, None])
    outcome = m[:, None] + treat + r.standard_normal((len(m), Q.STUDIES))
    out = {}
    for arm, blocks in {"list": [[G["list"]]], "code": [[c] for c in G["codes"]], "list + code": [[G["list"], c] for c in G["codes"]]}.items():
        got = []
        for xs in blocks:
            a, b = treat.copy(), outcome.copy()
            for h in G["folds"]:
                fit = np.ones(len(m), bool)
                fit[h] = False
                p = Q.predictions([(x[fit], x[h]) for x in xs], treat[fit], outcome[fit])
                a[h], b[h] = treat[h] - p[0], outcome[h] - p[1]
            a, b = a[G["new"]], b[G["new"]]
            got.append(float(((a * b).sum(0) / (a * a).sum(0) - 1).mean()))
        out[arm] = float(np.median(got))
    return name, out


def main():
    import both304
    import code_to_code
    import score281

    p = argparse.ArgumentParser()
    p.add_argument("saved")
    p.add_argument("out")
    for flag in Q.FLAGS:
        p.add_argument(flag, required=True)
    a = p.parse_args()
    t0 = time.time()
    codes = [Q.code_of(Path(a.adni) / f) for f in Q.CODES]
    ids = codes[0][1]
    names, rows, y, _, _ = both304.table("whole", [ids[0], np.concatenate(ids[1:])], a)
    every = np.concatenate(ids).astype(str)
    values, family, _, _ = score281.clinical_labels(a, every, list(ids[0]))
    dti = sorted(x for x, f in family.items() if f == "white matter" and x != "wmh_ucd")
    at = np.array([i for i, r in enumerate(rows) if all(x in values[every[r]] for x in dti)])
    single = [list(names).index(m["name"]) for m in Q.ONE]
    G.update(names=dti, y=np.array([[values[every[rows[i]]][x] for x in dti] for i in at], dtype=float), list=y[at][:, single], codes=[c[rows][at] for c, _ in codes], new=(rows >= len(ids[0]))[at],
             folds=code_to_code.fold_list(len(at)))
    saved, far, out = json.loads(Path(a.saved).read_text())["each"]["DTI"], 0.0, {}
    with get_context("fork").Pool(10) as pool:
        for name, got in pool.imap_unordered(one, dti[4::10]):
            j = saved["names"].index(name)
            gaps = {k: abs(v - saved[k]["bias"][j]) for k, v in got.items()}
            far, out[name] = max(far, *gaps.values()), got
            print(name, {k: round(v, 4) for k, v in got.items()}, f"largest gap to the saved numbers {max(gaps.values()):.1e}, {time.time() - t0:.0f} s", flush=True)
    Path(a.out).write_text(json.dumps({"measures": out, "people": [len(at), int(G["new"].sum())], "largest gap": far}))
    print(f"AGREES to {far:.1e}" if far < 1e-6 else f"DISAGREES by {far:.1e}", flush=True)
    return far < 1e-6


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
