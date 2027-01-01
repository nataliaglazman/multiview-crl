"""Before the rules of the loss-only check: what does stage 287's gap read when two models hold the SAME content but one model's training runs agree less (E512 .917 against P512 .957)? Made-up data only, stage 287's own functions.
python mismatch.py PROCS   -> per draw: the gap for the noisier model (E) and for the steadier one (P)."""
import os, sys, time, warnings; os.environ["PYTHONWARNINGS"] = "ignore"; warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ[v] = "1"
import json
import numpy as np
from joblib import Parallel, delayed
import core287 as C, seed_stability as S, sim287 as Q


def world(seed, noise, plant):
    rng = np.random.default_rng(seed); z = rng.standard_normal((Q.N, Q.LATENT)) * np.geomspace(Q.SCALE_HI, Q.SCALE_LO, Q.LATENT); own = [rng.standard_normal((Q.N, Q.OWN)) for _ in C.VIEWS]
    extra = rng.standard_normal((Q.N, Q.PLANT)) * Q.PLANT_SCALE if plant else None; codes = {}
    for arm, labels in Q.ARMS.items():
        for lab in labels:
            views = []
            for v in range(2):
                h = np.column_stack([z, own[v]] + ([extra] if plant and arm == "R" else [])); w = rng.standard_normal((h.shape[1], Q.UNITS)) / np.sqrt(h.shape[1]); b = rng.standard_normal(Q.UNITS)
                views.append(np.tanh(h @ w * Q.GAIN + b) + noise[arm] * rng.standard_normal((Q.N, Q.UNITS)))
            codes[lab] = np.stack(views)
    return codes


def draw(seed, nE, nP, plant):
    t0 = time.time(); codes = world(seed, {"R": nE, "A": nP}, plant); folds = S.fold_list(Q.N); counts = S.counts_of(Q.N - Q.N_TRAIN, 300, 287); train, new, rows = np.arange(Q.N_TRAIN), np.arange(Q.N_TRAIN, Q.N), np.arange(Q.N)
    tg = C.targets(codes, train, C.K); labels = Q.ARMS["R"] + Q.ARMS["A"]; ys, preds = C.cross_fits(codes, {p: [t for t in labels if t != p] for p in labels}, tg, folds, ("kernel",) if "kernel" in S.READOUTS else S.READOUTS)
    a_all, a_new = (C.view_mean(C.pair_a(ys, preds, r, C.K)) for r in (rows, new)); out = {"seed": seed, "nE": nE, "nP": nP, "plant": plant}
    for name, arm, other in (("E", "R", "A"), ("P", "A", "R")):
        g, _, _ = C.g_point(a_new, Q.ARMS[arm], Q.ARMS[other]); b = C.g_boot(ys, preds, new, counts, Q.ARMS[arm], Q.ARMS[other], C.K); out["G_" + name] = [g, *np.percentile(b, [2.5, 97.5])]
        out["a_" + name] = float(np.median([x for (p, t), x in a_all.items() if t in Q.ARMS[arm] and p in Q.ARMS[arm]]))
    out["s"] = round(time.time() - t0); return out


if __name__ == "__main__":
    jobs = [(309000 + i, .32, .17, False) for i in range(5)] + [(309100 + i, .32, .17, True) for i in range(3)]
    for r in Parallel(n_jobs=int(sys.argv[1]), return_as="generator_unordered")(delayed(draw)(*j) for j in jobs):
        print(f"{'planted in E' if r['plant'] else 'same content'} | own agreement E {r['a_E']:.3f} P {r['a_P']:.3f} | gap E {r['G_E'][0]:+.4f} [{r['G_E'][1]:+.4f}, {r['G_E'][2]:+.4f}] | gap P {r['G_P'][0]:+.4f} [{r['G_P'][1]:+.4f}, {r['G_P'][2]:+.4f}] | {r['s']} s", flush=True)
