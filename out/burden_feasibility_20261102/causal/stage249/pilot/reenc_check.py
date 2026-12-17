"""Audit check of Codex's claim 1 (not a stage; scratchpad only, simulated data only, no ADNI data).

Question: if three seeds hold EXACTLY the same information, each through its own smooth invertible nonlinear map,
does stage 240's own statistic (core240.anatomy, stage 219's agreement via noise240.agreement_sw) read a_new near C's
.658 and Delta_J above rule J's .01 margin?

Generator: noise240's latents, measures and image unchanged. Every seed carries the SAME 20 latent directions (8
leading + all 12 anatomy-free ones; N0 carries 8 + 6 drawn per seed), standardized, through its own random additive
coupling flow (rotation, then b += gamma * tanh(a W1 + b1) W2, `layers` times; invertible for any gamma), then
embedded in 20 units by stage 188's mixing. No fingerprint, no unit noise: nothing differs between seeds but the map.
gamma = 0 is a linear re-encoding.

Also a "self-join" control per seed: the seed's own code W next to two random invertible flows of W itself (60
columns, no information beyond W by construction), read through the same scorer.

  python reenc_check.py agree --gammas 0,1,2,3 [--layers 3]        # a_new, s, w only (fast)
  python reenc_check.py full OUT.json --gamma G --draws 4 --workers 4
"""

import argparse
import json
import multiprocessing as mp
import sys
import time

import numpy as np

import core240 as C
import memorisation as MEM
import noise240 as N

DEF = dict(N.DEFAULTS)


def make_flow(rng, d, gamma, layers, hidden=16):
    half = d // 2
    params = []
    for _ in range(layers):
        q, _ = np.linalg.qr(rng.standard_normal((d, d)))
        w1 = rng.standard_normal((half, hidden)) / np.sqrt(half)
        b1 = rng.standard_normal(hidden) * 0.5
        w2 = rng.standard_normal((hidden, d - half)) / np.sqrt(hidden)
        params.append((q, w1, b1, w2))

    def flow(x):
        for q, w1, b1, w2 in params:
            x = x @ q
            a, b = x[:, :half], x[:, half:]
            x = np.hstack([a, b + gamma * np.tanh(a @ w1 + b1) @ w2])
        return x

    return flow


def generate(rng, prm, gamma, layers):
    n = N.N_TRAIN + N.N_NEW
    lead = rng.standard_normal((n, N.D_LEAD)) * prm["decay"] ** np.arange(N.D_LEAD)
    fine = rng.standard_normal((n, N.D_FINE)) * prm["extra"]
    other = rng.standard_normal((n, N.D_OTHER)) * prm["extra"]
    mid = rng.standard_normal((n, N.D_MID)) * prm["mid"]
    latents = np.hstack([lead, fine, other, mid])
    seen = [latents + prm["view_noise"] * rng.standard_normal(latents.shape) for _ in range(2)]
    # 20 directions (8 leading + all 12 anatomy-free ones) so each code has full rank 20 with no unit noise; stage
    # 219's a whitens every direction of the target, and a rank-14 code would whiten 6 empty directions
    carried = np.concatenate([np.arange(N.D_LEAD), N.D_LEAD + N.D_FINE + np.arange(N.D_OTHER)])
    sd = latents[:N.N_TRAIN, carried].std(0)
    codes = {}
    for s in N.SEEDS:
        flow = make_flow(rng, len(carried), gamma, layers)
        emb = MEM.mixing(rng, len(carried), N.UNITS)
        z = np.stack([flow(seen[v][:, carried] / sd) @ emb for v in range(2)])
        codes[s] = (z[:, :N.N_TRAIN], z[:, N.N_TRAIN:])
    # measures and image exactly as noise240.generate builds them
    loads_fine = np.zeros((N.D_FINE, N.MEASURES))
    for m in range(N.MEASURES):
        k = int(rng.integers(1, 3))
        loads_fine[rng.choice(N.D_FINE, k, replace=False), m] = rng.standard_normal(k) * prm["m_fine"]
    msd = np.exp(rng.uniform(np.log(prm["m_noise_lo"]), np.log(prm["m_noise_hi"]), N.MEASURES))
    x = (lead @ (rng.standard_normal((N.D_LEAD, N.MEASURES)) * prm["m_lead"]) + fine @ loads_fine
         + MEM.harmonics(lead) @ (rng.standard_normal((len(MEM.PAIRS), N.MEASURES)) * prm["m_curve"])
         + mid @ (rng.standard_normal((N.D_MID, N.MEASURES)) * prm["m_mid"]) + msd * rng.standard_normal((n, N.MEASURES)))
    mix = rng.standard_normal((latents.shape[1], N.IMAGE)) / np.sqrt(latents.shape[1])
    img = np.stack([seen[v] @ mix + prm["img_noise"] * rng.standard_normal((n, N.IMAGE)) for v in range(2)])
    return codes, x, img


def self_join(rng, code_tr, code_new, gamma, layers):
    """W next to two random invertible flows of W (per view the same flows)."""
    both = np.concatenate([code_tr, code_new], axis=1)  # (2, n, 20)
    mu, sd = code_tr.reshape(-1, code_tr.shape[2]).mean(0), code_tr.reshape(-1, code_tr.shape[2]).std(0) + 1e-12
    cols = [both]
    for _ in range(2):
        f = make_flow(rng, both.shape[2], gamma, layers)
        cols.append(np.stack([f((both[v] - mu) / sd) for v in range(2)]))
    j = np.concatenate(cols, axis=2)
    return j[:, :code_tr.shape[1]], j[:, code_tr.shape[1]:]


def one(job):
    i, gamma, layers, mode, sj_gamma = job
    t = time.time()
    rng = np.random.default_rng([2401, i, int(round(gamma * 100)), layers])
    codes, x, img = generate(rng, DEF, gamma, layers)
    out = {"draw": i, "gamma": gamma, "layers": layers, "agree": N.agreement_sw(codes)}
    if mode == "full":
        parts, info = C.split(codes, MEM.fold_labels(N.N_TRAIN))
        out["realism"] = N.realism(parts, info)
        reps = {f"W_s{s}": ("whole", N.UNITS, None, *codes[s]) for s in N.SEEDS}
        j_tr = np.concatenate([codes[s][0] for s in N.SEEDS], axis=2)
        j_new = np.concatenate([codes[s][1] for s in N.SEEDS], axis=2)
        reps["J"] = ("joined", j_tr.shape[2], None, j_tr, j_new)
        srng = np.random.default_rng([2402, i])
        for s in N.SEEDS:
            reps[f"X_s{s}"] = ("selfjoin", 60, None, *self_join(srng, *codes[s], sj_gamma, layers))
        reps["image"] = ("image", N.IMAGE, None, img[:, :N.N_TRAIN], img[:, N.N_TRAIN:])
        rows_tr = np.sort(rng.choice(N.N_TRAIN, N.R_TRAIN, replace=False))
        rows_he = np.sort(rng.choice(N.N_NEW, N.R_HELD, replace=False))
        groups = {"W": [f"W_s{s}" for s in N.SEEDS], "J": ["J"], "X": [f"X_s{s}" for s in N.SEEDS]}
        contrasts = {"J": ("J", "W"), "X": ("X", "W"), "J_vs_X": ("J", "X")}
        out["anatomy"] = C.anatomy(reps, rows_tr, rows_he, x[:N.N_TRAIN][rows_tr], x[N.N_TRAIN:][rows_he], groups,
                                   contrasts, log=lambda *_: None, sets=("heldout", "all"))
    out["seconds"] = round(time.time() - t, 1)
    return out


def brief(r):
    a = r["agree"]
    s = f"gamma {r['gamma']:.2f} L{r['layers']} draw {r['draw']}: a_new {a['a_new']:.3f} s {a['s']:.3f} w {a['w']:.3f}"
    if "realism" in r:
        s += f" | whole_new {r['realism']['whole_new']:.3f} cross_seed {r['realism']['cross_seed']:.3f}"
    if "anatomy" in r:
        for t in ("whole", "own"):
            d = r["anatomy"][t]["delta"]
            m = r["anatomy"][t]["M"]
            s += (f" | {t}: M(W) {m['W']['heldout']['point']:.3f} dJ {d['J']['heldout']['point']:+.4f}"
                  f" [{d['J']['heldout']['lo']:+.4f},{d['J']['heldout']['hi']:+.4f}]"
                  f" dX {d['X']['heldout']['point']:+.4f} J-X {d['J_vs_X']['heldout']['point']:+.4f}")
    return s + f" ({r['seconds']}s)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("agree", "full"))
    p.add_argument("out", nargs="?")
    p.add_argument("--gammas", default="0,1,2,3")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--sj-gamma", type=float, default=None)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--draws", type=int, default=1)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    gammas = [float(g) for g in a.gammas.split(",")] if a.mode == "agree" else [a.gamma]
    sj = a.gamma if a.sj_gamma is None else a.sj_gamma
    jobs = [(a.start + i, g, a.layers, a.mode, sj) for g in gammas for i in range(a.draws)]
    res = []
    with mp.get_context("fork").Pool(a.workers) as pool:
        for r in pool.imap_unordered(one, jobs):
            res.append(r)
            print(brief(r), flush=True)
            if a.out:
                json.dump({"args": vars(a), "draws": res}, open(a.out, "w"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
