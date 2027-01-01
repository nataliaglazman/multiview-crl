"""Stage 381, Natalia, 28 Dec, 02:58 their time: "how much does information from the diffusion scan overlaps with falir?" How much of the 100 diffusion measures can be read, in new people, from the FLAIR
half of our best code, from the T1 half, from both, from lesion volume (UC Davis, measured on FLAIR) and from FreeSurfer's list. No training. Group results only.   python overlap381.py OUT.json INPUT_FLAGS"""
import argparse
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import bias304 as F
import both304 as B
import fair344 as O
import left381 as L
import rest380 as R

G = {}


def task(t):
    x, new = G["inputs"][t[0]][t[1]], G["new"]
    p = L.cross(x, G["y"])
    each = 1 - (G["w"] @ ((G["y"] - p) ** 2)[new]) / G["total"]
    return t, each


def main():
    import score281

    p = argparse.ArgumentParser()
    p.add_argument("out")
    for flag in B.FLAGS:
        p.add_argument(flag, required=True)
    a = p.parse_args()
    t0 = time.time()
    codes, ids = R.load(a.adni, "F16", "side")
    names, rows, y, held, seed = R.X.table(ids, a)
    every = np.concatenate(ids).astype(str)
    values, family, _, _ = score281.clinical_labels(a, every, list(np.asarray(ids[0]).astype(str)))
    who = every[rows]
    dti = sorted(x for x, f in family.items() if f == "white matter" and x != "wmh_ucd")
    for tag, need in (("all 800", dti), ("people with lesion volume", [*dti, "wmh_ucd"])):
        at = np.array([i for i, s in enumerate(who) if all(x in values[s] for x in need)])
        new, z = held[at], np.array([[values[who[i]][x] for x in dti] for i in at], dtype=float)
        z = (z - z.mean(0)) / z.std(0)
        w = F.weights(int(new.sum()), seed)
        both = [codes[f"F16_{i}"][rows][at] for i in range(3)]
        G.update(new=new, y=z, w=w, total=w @ z[new] ** 2 - (w @ z[new]) ** 2 / w.sum(1)[:, None],
                 inputs={"FLAIR half": [c[:, 512:] for c in both], "T1 half": [c[:, :512] for c in both], "both": both, "FreeSurfer's list": [y[at][:, [names.index(x) for x in R.NAMES]]]})
        if "wmh_ucd" in need:
            lesions = np.array([[values[who[i]]["wmh_ucd"]] for i in at])
            G["inputs"] |= {"lesion volume": [np.hstack([lesions, np.log1p(np.maximum(lesions, 0))])]}
        got = {}
        with get_context("fork").Pool(11) as pool:
            for (k, i), v in pool.imap_unordered(task, [(k, i) for k, xs in G["inputs"].items() for i in range(len(xs))]):
                got.setdefault(k, {})[i] = v
        runs = {k: np.array([v[i].mean(1) for i in sorted(v)]) for k, v in got.items()}
        r = {k: R.runs_of(v) for k, v in runs.items()}
        middle = {k: np.median([v[i][0] for i in sorted(v)], 0) for k, v in got.items()}
        out = {"people": [len(at), int(new.sum())], "R2": {k: O.ends(v) for k, v in r.items()}, "median measure": {k: float(np.median(v)) for k, v in middle.items()},
               "differences": {f"{p} minus {q}": O.ends(r[p] - r[q]) for p, q in (("both", "T1 half"), ("both", "FLAIR half"), ("FLAIR half", "T1 half"), ("FLAIR half", "FreeSurfer's list"), ("T1 half", "FreeSurfer's list"))},
               "alike": float(np.corrcoef(middle["FLAIR half"], middle["T1 half"])[0, 1])}
        G["done"] = G.get("done", {}) | {tag: out}
        f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
        print(f"{tag}: {len(dti)} DTI measures, {len(at)} people, {int(new.sum())} new, {time.time() - t0:.0f} s\n   R2, mean: " + "; ".join(f"{k} {f(v)} (median measure {out['median measure'][k]:.3f})" for k, v in out["R2"].items())
              + "\n   " + "; ".join(f"{k} {f(v)}" for k, v in out["differences"].items()), flush=True)
    Path(a.out).write_text(json.dumps(G["done"]))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
