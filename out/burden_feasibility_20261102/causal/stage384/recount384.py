"""Stage 384, gate G6: the five main gains counted again by separate code. It takes only the table of measures, the five folds and the resamples of people from the earlier stages; the sets of
numbers are put side by side as they are (no saved products between people), and the reader, the averages and the intervals are written again, with none of read384's reader, score260,
panel_check, bias304 or all371.

  python recount384.py fit O ADNI ARM RUN OUT.npy        # both scans: R2 of the four families, (1 + 1,000 resamples, 4)
  python recount384.py compare O                         # again.json; exit 1 if it disagrees
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LISTED = json.loads((HERE.parent / "stage371/measures371.json").read_text())["measures"]
FAMILY = np.array([{"SV": 0, "SA": 1, "CV": 2, "TA": 3}[m["name"][-2:]] for m in LISTED])
WIDTHS, ALPHAS, RIDGES = [2.0**k for k in range(-4, 3)], [10.0**k for k in range(-3, 3)], 10.0 ** np.linspace(-3, 5, 17)
SAVED = {"R0": "stage330/joined/F16_s42", "R1": "stage330/joined/F16_s1", "R2": "stage330/joined/F16_s2", "A": "stage352/joined/Ap_s42"}
ARMS = {"RS": ["R0 S", "R1 S", "R2 S"], "RV": ["R0 V", "R1 V", "R2 V"], "RR": ["R0 R1", "R0 R2", "R1 R2"], "R": ["R0", "R1", "R2"], "L": ["Wc_s42", "Wc_s1", "Wc_s2"], "AM": ["A M"], "AD": ["A D"], "S": ["S"], "V": ["V"], "M": ["M"], "D": ["D"]}
ASKED = {"S raises": ("RS", "RR", 95), "V raises": ("RV", "RR", 98.75), "EDGE": ("RS RV", "AM AD", 98.75), "PUBLIC ALONE": ("S V", "M D", 98.75), "LAYER": ("L", "R", 98.75)}


def columns(o, adni, block, rows):
    """The block's numbers, both scans, in pieces of (982, columns)."""
    if block in SAVED:
        with np.load(adni / f"{SAVED[block]}.npz") as d:
            x = np.concatenate([d["code_train"], d["code_val"], d["code_test"]], axis=1)
        for v in x:
            yield v[rows].astype(np.float64)
    elif block.startswith("W"):
        for region in range(16):
            with np.load(o / f"layers/{block}_g{region:02d}.npz") as d:
                x = d["x"]
            for v in x:
                yield v[rows].astype(np.float64)
    else:
        for v in np.load(o / f"local/{block}.npy"):
            yield v[rows].astype(np.float64)


def errors(y, basis, eig, penalties, share):
    """Squared leave-one-out errors, (penalties, measures)."""
    turned, sq = basis.T @ y, basis * basis
    rest = y - basis @ turned
    room = 1 - sq.sum(1) - share
    return np.array([(((basis @ ((a / (eig + a))[:, None] * turned) + rest) / (sq @ (a / (eig + a)) + room)[:, None]) ** 2).sum(0) for a in penalties])


def guess(gram, cross, size, new_size, d, y):
    n, mean = len(gram), y.mean(0)
    y = y - mean
    eig, basis = np.linalg.eigh(gram)
    eig = np.clip(eig, 0, None)
    ridge = RIDGES[errors(y, basis, eig, RIDGES, 1 / n).argmin(0)]
    dual = basis @ ((basis.T @ y) / (eig[:, None] + ridge))
    out, rest = mean + cross @ dual, y - gram @ dual
    near, away = np.maximum(size[:, None] + size[None] - 2 * gram, 0), np.maximum(new_size[:, None] + size[None] - 2 * cross, 0)
    best, score = np.zeros(y.shape[1], int), np.full(y.shape[1], np.inf)
    keep = []
    for i, w in enumerate(WIDTHS):
        lam, vec = np.linalg.eigh(np.exp(-w / d * near))
        keep.append((np.clip(lam, 0, None), vec, np.exp(-w / d * away)))
        for j, e in enumerate(errors(rest, vec, keep[-1][0], ALPHAS, 0.0)):
            better = e < score
            best[better], score[better] = i * len(ALPHAS) + j, e[better]
    for s in np.unique(best):
        at, (lam, vec, k) = best == s, keep[s // len(ALPHAS)]
        out[:, at] += k @ (vec @ ((vec.T @ rest[:, at]) / (lam + ALPHAS[s % len(ALPHAS)])[:, None]))
    return out


def fit(o, adni, arm, run, out):
    import adni_anchors
    import code_to_code

    with np.load(o / "local/people.npz") as d:
        rows, y, held, seed = d["rows"], d["y"], d["held"], int(d["seed"])
    y = (y - y.mean(0)) / y.std(0)
    folds = [(np.setdiff1d(np.arange(len(rows)), h), h) for h in code_to_code.fold_list(len(rows))]
    kept = [[0.0, 0.0, 0.0, 0.0, 0] for _ in folds]
    for block in ARMS[arm][run].split():
        part, long = [[0.0, 0.0, 0.0, 0.0, 0] for _ in folds], block.startswith("W")
        half = [[[0.0, 0.0, 0.0, 0.0, 0] for _ in folds] for _ in range(2)]
        for i, x in enumerate(columns(o, adni, block, rows)):
            for f, (a, b) in enumerate(folds):
                sd = x[a].std(0)
                z = x[:, sd > 1e-6]
                z = (z - z[a].mean(0)) / z[a].std(0)
                if long:  # held within 20, scaled again, held again
                    z = np.minimum(np.maximum(z, -20), 20)
                    z = (z - z[a].mean(0)) / z[a].std(0)
                    z = np.minimum(np.maximum(z, -20), 20)
                h = half[i % 2][f]
                for j, v in enumerate((z[a] @ z[a].T, z[b] @ z[a].T, (z[a] ** 2).sum(1), (z[b] ** 2).sum(1), z.shape[1])):
                    h[j] = h[j] + v
        for scan in half:
            for f, h in enumerate(scan):
                c = 512 / h[4] if h[4] > 2048 else 1
                part[f] = [p + q for p, q in zip(part[f], [*(c * v for v in h[:4]), 512 if c != 1 else h[4]])]
        kept = [[p + q for p, q in zip(k, part[f])] for f, k in enumerate(kept)]
    pred = np.empty(y.shape)
    for (a, b), k in zip(folds, kept):
        pred[b] = guess(k[0], k[1], k[2], k[3], k[4], y[a])
    y, miss = y[held], (y[held] - pred[held]) ** 2
    res = []
    for draw in [np.arange(len(y)), *adni_anchors.boot_indices(len(y), seed=seed)]:
        t = np.bincount(draw, minlength=len(y)).astype(float)
        mean = t @ y / t.sum()
        r2 = 1 - (t @ miss) / (t @ y**2 - t.sum() * mean**2)
        res.append([r2[FAMILY == k].mean() for k in range(4)])
    np.save(out, np.array(res))
    print(f"FIT {arm} {run}: {np.mean(res[0]):.4f}", flush=True)


def compare(o):
    pick = np.random.default_rng(344).integers(0, 3, (1000, 3))
    x = {k: np.array([np.load(o / f"fits/{k}_{r}.npy").mean(1) for r in range(len(v))]) for k, v in ARMS.items()}
    middle = lambda v: np.array([sorted(v[:, 0])[1], *(sorted(v[r, i + 1] for r in p)[1] for i, p in enumerate(pick))])
    main, out, far, ok = json.loads((o / "result.json").read_text())["questions"], {}, 0.0, True
    for q, (new, old, level) in ASKED.items():
        line = (lambda k: x[k][0]) if " " in new else (lambda k: middle(x[k]))
        gap = sum(line(k) for k in new.split()) / len(new.split()) - sum(line(k) for k in old.split()) / len(old.split())
        v = [float(gap[0]), *(float(p) for p in np.percentile(gap[1:], [(100 - level) / 2, 50 + level / 2]))]
        there, least = main[q]["gain"], main[q]["line"]
        said = "PASSES" if v[0] >= least and v[1] > 0 else "no gain worth having" if v[2] < least else "can't tell"
        far = max(far, max(abs(p - r) for p, r in zip(v, there)))
        ok &= said == main[q]["word"]
        out[q] = {"gain": v, "word": said}
    ok = bool(ok and far <= 1e-3)
    (o / "again.json").write_text(json.dumps({"agrees": ok, "largest distance": far, "gains": out}, indent=1))
    print("COUNTED AGAIN", ok, f"{far:.1e}", out, flush=True)
    return ok


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6])
    else:
        raise SystemExit(0 if compare(Path(sys.argv[2])) else 1)
