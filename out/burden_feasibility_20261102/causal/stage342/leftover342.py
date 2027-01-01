"""Stage 342, a look after its result (26 Dec 2026, evening; described only, no rule): on stage 326's made-up scans, what is left of
region g01's (or g09's) scan once the whole-brain code's prediction is taken out? No training: a saved network and saved scans, CPU only.

The prediction: from each scan's own 128-number whole-brain code (stage 326, look-alike batches, step 50,000), kernel ridge fitted on the
2,000 training people; a training person's prediction never uses their own scan (leave-one-out). Two readings, on the 1,000 test people:
  labels   stage 326's labelled reader (stage 279's readable.read) on the region's voxels: is the spot still there, and are the rest gone?
  shared   no labels to find it: the region's voxels in K principal components a scan, then the Q pairs of directions that agree most between
           T1 and FLAIR (CCA, both fitted on the training people); only then a ridge on those Q numbers (500 test people) reads each own part
           in the other 500. Would a method that looks for what the two scans share come across the spot early?

    python leftover342.py OUT.json REGION SEED [SEED ...]
"""
import json, os, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                                                    # the study's folder
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path[:0] = [str(HERE.parent / p) for p in ("stage267", "stage277", "stage302", "stage296", "stage279")]
import numpy as np  # noqa: E402
import torch  # noqa: E402
import warm  # noqa: E402
import bundle277 as B  # noqa: E402
import size296 as Z  # noqa: E402
import spot302 as S2  # noqa: E402

torch.set_num_threads(4)
BANK = ROOT / "bank_causal_nofield_fixedpos_s326a40"
RUN = "/data/natalia/synthetic_banks/stage326/runs/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s326a40_codebatch_predict0_c128_50k_s{}"
VIEWS = (("T1", "t1_04"), ("FLAIR", "flair"))


def codes(seed):
    run = Path(RUN.format(seed))
    with tempfile.TemporaryDirectory() as d:
        os.symlink((run / "report.json").resolve(), Path(d) / "report.json")
        os.symlink((run / "model_50000.pt").resolve(strict=True), Path(d) / "model.pt")
        report, model, pool, residual, step = B.load(d, "cpu")
    assert step == 50000 and not residual, (step, residual)
    out = []
    with torch.no_grad():
        for split, n in (("train", 2000), ("test", 1000)):
            out.append(warm.features(model, warm.Bank(str(BANK), split, "t1_04", n, False), "cpu", pool=pool)["code"])
    return out                                                               # [train, test][view] -> [people, 128]


def leftover(train, test, w, w_new):
    """The voxels minus their kernel-ridge prediction from the code; width: the median distance; strength: leave-one-out."""
    m, s = w.mean(0), w.std(0) + 1e-6
    a, b = (w - m) / s, (w_new - m) / s
    d = lambda p, q: np.maximum((p ** 2).sum(1)[:, None] + (q ** 2).sum(1)[None] - 2 * p @ q.T, 0)
    da = d(a, a)
    width, mean = 2 * np.median(da[np.triu_indices(len(a), 1)]), train.mean(0)
    e, V = np.linalg.eigh(np.exp(-da / width))
    y = (train - mean).astype(np.float32)
    V = V.astype(np.float32)
    Vy = V.T @ y
    some = np.random.default_rng(0).choice(y.shape[1], 250, replace=False)      # the strength is chosen on 250 voxels, to save time
    def fit(lam, cols=slice(None)):
        g = (1 / (np.maximum(e, 0) + lam * len(a) / 10)).astype(np.float32)
        al = V @ (g[:, None] * Vy[:, cols])
        return al, al / ((V ** 2) @ g)[:, None]
    strengths = np.logspace(-6, 0, 13)
    lam = strengths[np.argmin([(fit(q, some)[1] ** 2).sum() for q in strengths])]
    al, loo = fit(lam)
    share = 1 - float((loo ** 2).sum() / (y ** 2).sum())
    return loo.astype(np.float64), test - mean - np.exp(-d(b, a) / width).astype(np.float32) @ al, float(lam), share


def label_reader(train, test, y_train, y_test):
    """Ridge on the voxels as in readable.read, with the strength chosen by leaving one person out instead of five folds (much faster)."""
    mean = train.mean(0)
    a, b = (train - mean).astype(np.float32), (test - mean).astype(np.float32)
    k, m = (a @ a.T).astype(np.float64), y_train.mean(0)
    flat = np.trace(k) / len(k)                     # a constant beside the voxels: without it, leaving one out leaks through the mean
    k += flat
    e, V = np.linalg.eigh(k)
    Vy, best = V.T @ (y_train - m), None
    for alpha in Z.readable.ALPHAS:
        g = 1 / (np.maximum(e, 0) + alpha * flat)
        al = V @ (g[:, None] * Vy)
        sse = ((al / ((V ** 2) @ g)[:, None]) ** 2).sum(0)
        best = (sse, al) if best is None else (np.minimum(sse, best[0]), np.where(sse < best[0], al, best[1]))
    p = b @ (a.T @ best[1].astype(np.float32)) + flat * best[1].sum(0) + m
    return 1 - ((y_test - p) ** 2).sum(0) / ((y_test - y_test.mean(0)) ** 2).sum(0)


def ridge_half(f, y):
    h = len(f) // 2
    a, b = (f - f[:h].mean(0)) / (f[:h].std(0) + 1e-9), y[:h].mean(0)
    u, s, vt = np.linalg.svd(a[:h], full_matrices=False)
    uy, best, pick = u.T @ (y[:h] - b), None, None
    for lam in np.logspace(-3, 3, 13):
        k = s ** 2 / (s ** 2 + lam)
        sse = (((y[:h] - b - u @ (k[:, None] * uy)) / (1 - 1 / h - u ** 2 @ k)[:, None]) ** 2).sum(0)
        w = vt.T @ ((s / (s ** 2 + lam))[:, None] * uy)
        best, pick = (sse, w) if best is None else (np.minimum(sse, best), np.where(sse < best, w, pick))
    return 1 - ((y[h:] - a[h:] @ pick - b) ** 2).sum(0) / ((y[h:] - y[h:].mean(0)) ** 2).sum(0)


def shared(train, test, y_test, ks=(100, 300), qs=(8, 16, 32)):
    """train, test: [T1, FLAIR]. {K: {Q: each own part's R2, the lower of T1 and FLAIR}}"""
    parts = []
    for tr, te in zip(train, test):
        m = tr.mean(0)
        a, b = (tr - m).astype(np.float32), (te - m).astype(np.float32)
        e, u = np.linalg.eigh((a @ a.T).astype(np.float64))
        e, u = e[::-1][: max(ks)], u[:, ::-1][:, : max(ks)]
        parts.append((u * np.sqrt(len(tr)), (b @ (a.T @ u.astype(np.float32))) / e * np.sqrt(len(tr))))   # whitened, on the training people
    out = {}
    for k in ks:
        (a, a_new), (b, b_new) = [(p[:, :k], q[:, :k]) for p, q in parts]
        U, c, Vt = np.linalg.svd(a.T @ b / len(a))
        out[k] = {"agree": [round(float(np.corrcoef(a_new @ U[:, j], b_new @ Vt[j])[0, 1]), 2) for j in range(max(qs))]}
        for q in qs:
            r = [ridge_half(a_new @ U[:, :q], y_test), ridge_half(b_new @ Vt[:q].T, y_test)]
            out[k][q] = np.minimum(*r).round(3).tolist()
    return out


def main():
    out, region, seeds = Path(sys.argv[1]), sys.argv[2], [int(s) for s in sys.argv[3:]]
    S2.B.CAUSAL_FACTORS = dict(S2.FACTORS8)
    y_train, names = Z.readable.own_parts(BANK, "train")
    y_test, _ = Z.readable.own_parts(BANK, "test")
    inside = np.flatnonzero(Z.region_mask(region).ravel())
    scans = [[np.load(BANK / f"{split}_{key}.npy", mmap_mode="r").reshape(-1, 64 ** 3)[:, inside].astype(np.float64) for split in ("train", "test")] for _, key in VIEWS]
    report = {"region": region, "voxels": len(inside), "names": names, "seeds": {}}
    say = lambda what, r: print(f"{what:34s}" + " ".join(f"{n[:9]} {v:+.2f}" for n, v in zip(names, r)), flush=True)
    t = time.time()
    low = np.minimum(*[label_reader(*scans[v], y_train, y_test) for v in range(2)])
    if region == "g01":                             # stage 326's own reading of this region (sizing/regions.txt, s326a40)
        assert np.abs(low - [.96, .10, -.03, .75, .52, .13, .88, .49]).max() < .04, low
    report["ordinary"] = {"labels": low.round(3).tolist(), "shared": shared([s[0] for s in scans], [s[1] for s in scans], y_test)}
    say("ordinary, labels", low)
    for k, d in report["ordinary"]["shared"].items():
        for q in (8, 32): say(f"ordinary, shared {q} of {k}", d[q])
    for seed in seeds:
        w = codes(seed)
        left = [leftover(*scans[v], w[0][v].astype(np.float64), w[1][v].astype(np.float64)) for v in range(2)]
        low = np.minimum(*[label_reader(l[0], l[1], y_train, y_test) for l in left])
        row = {"labels": low.round(3).tolist(), "strength": [l[2] for l in left], "predicted_share_of_the_scan": [round(l[3], 3) for l in left],
               "shared": shared([l[0] for l in left], [l[1] for l in left], y_test)}
        report["seeds"][seed] = row
        print(f"seed {seed}: the code predicts {row['predicted_share_of_the_scan']} of the region's variation (T1, FLAIR); {time.time() - t:.0f} s")
        say("  leftover, labels", low)
        for k, d in row["shared"].items():
            for q in (8, 32): say(f"  leftover, shared {q} of {k}", d[q])
        out.write_text(json.dumps(report, indent=1) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
