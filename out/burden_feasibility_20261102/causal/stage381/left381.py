"""Stage 381, a quick look asked for by Natalia (28 Dec, 01:23 their time): is there information left in our codes after taking out what FreeSurfer's 253 measures and the scanner explain?
No training. Group results only.   python left381.py OUT.json INPUT_FLAGS"""
import argparse
import csv
import json
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import all371 as X
import both304 as B
import pairs328 as P

KINDS = {"F16": "16 regions, contrastive, 1 mm", "Se": "whole brain, contrastive, 2 mm", "T40": "whole brain, tuned autoencoder, 2 mm"}
SKIP = ("age", "male", "amyloid_positive", "centiloid")  # taken out, or needs the tracer
G = {}


def cross(x, y):
    """Every person's y predicted from x by people of the other four folds (the project's reader: ridge, then a Gaussian kernel, settings by leave-one-out)."""
    import code_to_code as T
    import panel_check
    import score260

    g, out = score260.GRIDS["wide"], np.zeros(y.shape)
    for h in T.fold_list(len(y)):
        fit = np.setdiff1d(np.arange(len(y)), h)
        sd = x[fit].std(0) > 1e-9
        kern = panel_check.LooKernel(x[fit][:, sd], x[h][:, sd], gammas=g["gammas"], alphas=g["alphas"])
        out[h] = score260.kprime_columns(kern, y[fit], g["ridge"])[0]
    return out


def share(num, den, new):
    """sum(num) / sum(den) over the new people, with an interval from 1,000 draws of them. num, den: one number a person."""
    num, den = num[new], den[new]
    w = np.vstack([np.ones(len(num)), [np.bincount(d, minlength=len(num)) for d in np.random.default_rng(381).integers(0, len(num), (1000, len(num)))]])
    v = (w @ num) / (w @ den)
    return [float(v[0]), float(np.percentile(v[1:], 2.5)), float(np.percentile(v[1:], 97.5))]


def square(y, new):
    return ((y - y[new].mean(0)) ** 2).sum(1)


def shuffled(new, seed):
    r, order = np.random.default_rng([381, seed]), np.arange(len(new))
    for group in (np.flatnonzero(~new), np.flatnonzero(new)):
        order[group] = r.permutation(group)
    return order


def code_task(key):
    t0, new, out = time.time(), G["new"], {}
    y, d = G["codes"][key], 512
    base = square(y, new)
    keep = {"nothing": y - y[~new].mean(0)}
    for c, x in G["take"].items():
        keep[c] = y - cross(x, y)
        out[f"left after {c}"] = share((keep[c] ** 2).sum(1), base, new)
    for c in ("nothing", "FreeSurfer + scanner", "FreeSurfer + scanner + age, sex"):
        e = keep[c]
        for name, order in (("", None), ("; other people", shuffled(new, 0))):
            if name and c == "nothing":
                continue
            got = np.zeros(len(e))
            for a, b in ((slice(0, d), slice(d, None)), (slice(d, None), slice(0, d))):  # one scan's part from the other scan's
                got += square(e[:, b], new) - ((e[:, b] - cross(e[:, a] if order is None else e[order][:, a], e[:, b])) ** 2).sum(1)
            out[f"in both scans after {c}{name}"] = share(got, base, new)  # as a share of the whole code
            out[f"of what is left, in both scans, after {c}{name}"] = share(got, square(e[:, :d], new) + square(e[:, d:], new), new)
    return key, out, {c: keep[c] for c in ("FreeSurfer + scanner + age, sex",)} if key[1] == 0 else None, time.time() - t0


def label_task(i):
    rows, labels, y = G["groups"][i]
    new = G["new"][rows]
    c = G["take"]["FreeSurfer + scanner + age, sex"][rows]
    c = c[:, (np.abs(c - np.median(c, 0)) > 1e-9).sum(0) >= 10]
    y = (y - y.mean(0)) / y.std(0)
    known = cross(c, y)
    e, out = y - known, {}
    for j, x in enumerate(labels):
        out[x] = {"new people": int(new.sum()), "FreeSurfer + scanner + age, sex": share(square(y[:, [j]], new) - (e[:, [j]] ** 2).sum(1), square(y[:, [j]], new), new)}
    for kind, left in G["left"].items():
        for name, order in ((kind, None), (f"{kind}; other people", shuffled(new, 1))):
            p = cross(left[rows] if order is None else left[rows][order], e)
            for j, x in enumerate(labels):
                out[x][name] = share(square(e[:, [j]], new) - (e[:, [j]] - p[:, [j]]).ravel() ** 2, square(y[:, [j]], new), new)  # as a share of the whole label
    return out


def main():
    import adni_anchors as A
    import score281 as S
    import shared_measures as SM
    import swap_tests as SW

    p = argparse.ArgumentParser()
    p.add_argument("out")
    for flag in B.FLAGS:
        p.add_argument(flag, required=True)
    a = p.parse_args()
    t0 = time.time()
    codes, ids = {}, None
    for k in KINDS:
        reps, mine = A.representations({f"{k}_{i}": str(Path(a.adni) / f) for i, (f, _) in enumerate(X.FILES[k])}, {}, [], None)
        ids = ids or mine
        at = {s: j for j, s in enumerate(np.concatenate(mine).astype(str))}
        order = [at[s] for s in np.concatenate(ids).astype(str)]
        codes |= {(k, int(n.rsplit("_", 1)[1])): np.hstack([P.columns(r, "T1"), P.columns(r, "FLAIR")])[order] for n, r in reps.items()}
    names, rows, y, held, _ = X.table(ids, a)
    every = np.concatenate(ids).astype(str)
    acq = SW.acquisition_table(a.manifest, a.anchors, every)
    values, family, _, _ = S.clinical_labels(a, every, list(ids[0].astype(str)))
    raw, _, _ = SM.raw_measures(a.anchors, a.freesurfer)
    mask = {}
    for r in csv.DictReader(open(a.manifest)):
        try:
            mask[r["subject"]] = [float(r[k]) for k in ("mask_ml_t1", "mask_ml_flair", "mask_dice", "cut_ml_t1", "cut_ml_flair")]
        except ValueError:
            pass
    who = every[rows]
    ok = np.array([s in acq and s in mask and s in raw and "age" in values[s] and "male" in values[s] for s in who])
    who, y, new = who[ok], y[ok], held[ok]
    fs = np.hstack([y, [[np.log(raw[s][0])] for s in who]])
    one = np.array([acq[s] for s in who], dtype=float)
    one = one[:, (one.sum(0) >= 10) & (one.sum(0) <= len(one) - 10)]
    scan = np.hstack([one, [mask[s] for s in who]])
    person = np.array([[values[s]["age"], values[s]["male"]] for s in who])
    G.update(new=new, take={"FreeSurfer": fs, "scanner": scan, "FreeSurfer + scanner": np.hstack([fs, scan]), "FreeSurfer + scanner + age, sex": np.hstack([fs, scan, person])},
             codes={k: x[rows][ok] for k, x in codes.items()})
    print(f"{len(who)} people, {int(new.sum())} new; {fs.shape[1]} FreeSurfer columns, {one.shape[1]} scanner and site columns, 5 about the brain mask; loaded in {time.time() - t0:.0f} s", flush=True)
    out, left = {"people": [len(who), int(new.sum())], "codes": {}}, {}
    with get_context("fork").Pool(9) as pool:
        for key, got, kept, sec in pool.imap_unordered(code_task, sorted(G["codes"], key=lambda k: k[1])):
            out["codes"][f"{key[0]} run {key[1]}"] = got
            if kept:
                left[key[0]] = kept["FreeSurfer + scanner + age, sex"]
            print(f"CODE {KINDS[key[0]]}, run {key[1]} ({sec:.0f} s)\n" + "\n".join(f"   {k:75s} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for k, v in got.items()), flush=True)
            Path(a.out).write_text(json.dumps(out))
    by = {}
    for x in sorted({k for s in who for k in values[s]} - set(SKIP)):
        r = tuple(i for i, s in enumerate(who) if x in values[s])
        if len(r) >= 250 and new[list(r)].sum() >= 50 and np.std([values[who[i]][x] for i in r]) > 0:
            by.setdefault(r, []).append(x)
    G.update(left=left, groups=[(np.array(r), xs, np.array([[values[who[i]][x] for x in xs] for i in r], dtype=float)) for r, xs in by.items()])
    out["labels"] = {}
    with get_context("fork").Pool(14) as pool:
        for got in pool.imap_unordered(label_task, range(len(G["groups"]))):
            out["labels"].update(got)
    out["family"] = {x: family.get(x, "") for x in out["labels"]}
    Path(a.out).write_text(json.dumps(out))
    for kind in left:
        print(f"LABELS, {KINDS[kind]}: what the left-over part adds to FreeSurfer + scanner + age and sex (R2 of the label)")
        for f in sorted(set(out["family"].values())):
            xs = [x for x in out["labels"] if out["family"][x] == f]
            v, n = [out["labels"][x][kind] for x in xs], [out["labels"][x][f"{kind}; other people"] for x in xs]
            top = sorted(zip(xs, v), key=lambda t: -t[1][0])[:4]
            print(f"   {f}: {len(xs)} labels, median {np.median([q[0] for q in v]):.3f}, above 0 with its interval {sum(q[1] > 0 for q in v)} (other people's code: median {np.median([q[0] for q in n]):.3f}, {sum(q[1] > 0 for q in n)}); best "
                  + ", ".join(f"{x} {q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}] beside {out['labels'][x]['FreeSurfer + scanner + age, sex'][0]:.2f}" for x, q in top))
    print(f"DONE in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
