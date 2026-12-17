"""Positive control for a raw-component width check: on synthetic banks with a known shared width (|C| = 7 fixed bank,
10 drawn bank), the paper's width rule (adni_width.unseen_variates) on the T1 and FLAIR images' top-k principal
components, at ADNI's sizes (1,121 training subjects, 431 held out). Whole image and 8 octant boxes."""
import sys
import time

import numpy as np

D = "/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102"
sys.path.insert(0, D)
sys.path.insert(1, "/home/ng24/projects/multiview-crl")
import adni_width as W  # noqa: E402


def pcs(train, rows, k):
    xt = np.asarray(train, np.float32)
    mean = xt.mean(0)
    xt = xt - mean
    vals, vecs = np.linalg.eigh((xt @ xt.T).astype(np.float64))
    order = np.argsort(vals)[::-1][:k]
    basis = (xt.T @ vecs[:, order]) / np.sqrt(np.maximum(vals[order], 1e-12))
    return [((np.asarray(r, np.float32) - mean) @ basis).astype(np.float64) for r in rows]


def count(t1_tr, fl_tr, t1_ho, fl_ho, k):
    a_tr, a_ho = pcs(t1_tr, (t1_tr, t1_ho), k)
    b_tr, b_ho = pcs(fl_tr, (fl_tr, fl_ho), k)
    W.set_held(len(a_tr))
    _, _, _, _, info = W.unseen_variates(np.stack([a_tr, b_tr]), np.stack([a_ho, b_ho]), np.random.default_rng(0))
    return info["kept"], [round(x, 2) for x in info["unseen_agreement"][:16]]


for bank, true in (("bank_causal_nofield_fixedpos", 7), ("bank_causal_nofield", 10)):
    rng = np.random.default_rng(238)
    tr = np.sort(rng.choice(2000, 1121, replace=False))
    ho = np.sort(rng.choice(1000, 431, replace=False))
    load = lambda split, key, idx: np.asarray(np.load(f"{D}/{bank}/{split}_{key}.npy", mmap_mode="r")[idx], np.float32).reshape(len(idx), -1)
    t1_tr, fl_tr = load("train", "t1_04", tr), load("train", "flair", tr)
    t1_ho, fl_ho = load("test", "t1_04", ho), load("test", "flair", ho)
    for k in (16, 32, 64, 128):
        t0 = time.time()
        kept, agree = count(t1_tr, fl_tr, t1_ho, fl_ho, k)
        print(f"{bank} (|C| = {true}) whole image, {k} components: {kept} shared; agreement {agree} ({time.time() - t0:.0f} s)", flush=True)
    side = 64
    vol = lambda x: x.reshape(len(x), side, side, side)
    oct_counts = []
    for i in range(2):
        for j in range(2):
            for l in range(2):
                sl = (slice(None), slice(32 * i, 32 * i + 32), slice(32 * j, 32 * j + 32), slice(32 * l, 32 * l + 32))
                parts = [vol(x)[sl].reshape(len(x), -1) for x in (t1_tr, fl_tr, t1_ho, fl_ho)]
                oct_counts.append(count(*parts, 64)[0])
    print(f"{bank} octants, 64 components: {oct_counts}", flush=True)
