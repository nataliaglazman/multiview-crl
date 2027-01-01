"""Stage 376, check 5: both main numbers again, by separate code. It takes only the table of measures, the five folds and the resamples of people from the earlier stages; the studies, the
reader, the bias, the averages, the intervals and the words are written again here, with none of all371, ways323, bias304, score260 or panel_check.

  python refit376.py fit OUT.npz --kind FF|FS --run 0|1|2 --how T1|FLAIR|side INPUT_FLAGS     # fitted again from the codes; writes four family means per draw
  python refit376.py compare OUT.json --fits DIR --parts DIR --result RESULT.json              # exit 1 if it disagrees
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LISTED = json.loads((HERE.parent / "stage371/measures371.json").read_text())["measures"]
CODES = json.loads((HERE / "codes376.json").read_text())
FAMILY = {"SV": 0, "SA": 1, "CV": 2, "TA": 3}  # by the ending of the measure's name
STUDIES, LIGHTER = 100, 0.1
WIDTHS, ALPHAS, RIDGES = [2.0**k for k in range(-4, 3)], [10.0**k for k in range(-3, 3)], 10.0 ** np.linspace(-3, 5, 17)
HOWS = {"one scan": ("T1", "FLAIR"), "both scans": ("side",)}
FLAGS = ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma", "--mmse", "--tables146", "--tables173", "--ashs")


def code_of(adni, kind, run, how):
    """(all people, numbers) in the order train, val, test, and their IDs."""
    with np.load(Path(adni) / CODES["files"][kind][run][0]) as d:
        x = [d[f"code_{s}"] for s in ("train", "val", "test")]
        ids = [d[f"ids_{s}"].astype(str) for s in ("train", "val", "test")]
    axis = [i for i, k in enumerate(x[0].shape) if k == 2]
    assert len(axis) == 1 and x[0].ndim == 3
    x = np.concatenate([np.moveaxis(v, axis[0], 0) for v in x], axis=1).astype(np.float64)
    return {"T1": x[0], "FLAIR": x[1], "side": np.concatenate([x[0], x[1]], axis=1)}[how], ids


def loo(target, basis, eig, penalties, share):
    """Squared leave-one-out error, (penalties, columns), of kernel ridge with this eigenbasis."""
    turned, sq, out = basis.T @ target, basis * basis, []
    for a in penalties:
        keep = a / (eig + a)  # the residual maker's eigenvalues
        rest = basis @ (keep[:, None] * turned)
        out.append((((rest + (target - basis @ turned)) / (sq @ keep + (1 - sq.sum(1)) - share)[:, None]) ** 2).sum(0))
    return np.array(out)


def predictions(x_fit, x_new, treat, outcome):
    mu, sd = x_fit.mean(0), x_fit.std(0) + 1e-12
    x_fit, x_new = (x_fit - mu) / sd, (x_new - mu) / sd
    n, d = x_fit.shape
    gram, cross = x_fit @ x_fit.T, x_new @ x_fit.T
    eig, basis = np.linalg.eigh(gram)
    eig = np.clip(eig, 0, None)
    far = np.maximum(np.diag(gram)[:, None] + np.diag(gram)[None] - 2 * gram, 0)
    away = np.maximum((x_new**2).sum(1)[:, None] + np.diag(gram)[None] - 2 * cross, 0)
    kernels = []
    for w in WIDTHS:
        lam, vec = np.linalg.eigh(np.exp(-w / d * far))
        kernels.append((np.clip(lam, 0, None), vec, np.exp(-w / d * away)))
    out = np.empty((2, len(x_new), treat.shape[1]))
    for lo in range(0, treat.shape[1], 4000):
        c = slice(lo, lo + 4000)
        y = outcome[:, c] - outcome[:, c].mean(0)
        ridge = RIDGES[loo(y, basis, eig, RIDGES, 1 / n).argmin(0)]
        turned = basis.T @ y
        rest = y - basis @ (eig[:, None] / (eig[:, None] + ridge) * turned)
        best = np.concatenate([loo(rest, v, lam, ALPHAS, 0.0) for lam, v, _ in kernels]).argmin(0)
        for i, t in enumerate((treat[:, c], outcome[:, c])):
            centre = t.mean(0)
            coef = basis @ ((basis.T @ (t - centre)) / (eig[:, None] + LIGHTER * ridge))
            guess, rest = centre + cross @ coef, t - centre - gram @ coef
            for s in np.unique(best):
                j, (lam, v, k_new) = np.flatnonzero(best == s), kernels[s // len(ALPHAS)]
                guess[:, j] += k_new @ (v @ ((v.T @ rest[:, j]) / (lam + LIGHTER * ALPHAS[s % len(ALPHAS)])[:, None]))
            out[i][:, c] = guess
    return out


def fit_cmd(a):
    import adni_anchors
    import both304
    import code_to_code

    t0 = time.time()
    x, ids = code_of(a.adni, a.kind, int(a.run), a.how)
    people = [ids[0], np.concatenate(ids[1:])]
    names, rows, y, _, seed = both304.table("whole", people, a)
    assert sorted(names) == sorted(m["name"] for m in LISTED)
    x, new = x[rows], rows >= len(ids[0])
    treat, outcome = [], []
    for j, name in enumerate(names):
        m = (y[:, j] - y[:, j].mean()) / y[:, j].std()
        r = np.random.default_rng([304, zlib.crc32(name.encode())])
        t = 1.0 * (r.random((len(m), STUDIES)) < 0.1 + 0.8 / (1 + np.exp(-m))[:, None])
        treat.append(t)
        outcome.append(m[:, None] + t + r.standard_normal((len(m), STUDIES)))
    treat, outcome = np.concatenate(treat, 1), np.concatenate(outcome, 1)
    left = np.empty((2, len(x), treat.shape[1]))
    for h in code_to_code.fold_list(len(x)):
        fit = np.ones(len(x), bool)
        fit[h] = False
        p = predictions(x[fit], x[h], treat[fit], outcome[fit])
        left[0][h], left[1][h] = treat[h] - p[0], outcome[h] - p[1]
    left = left[:, new]
    top, bottom = left[0] * left[1], left[0] ** 2
    slopes = [top.sum(0) / bottom.sum(0) - 1]
    for draw in adni_anchors.boot_indices(int(new.sum()), seed=seed):
        times = np.bincount(draw, minlength=len(top)).astype(float)
        slopes.append((times @ top) / (times @ bottom) - 1)
    each = np.array(slopes).reshape(len(slopes), len(names), STUDIES).mean(2)
    family = np.array([FAMILY[n[-2:]] for n in names])
    np.savez(a.out, bias=np.stack([each[:, family == f].mean(1) for f in range(4)], 1))
    print(f"FIT {a.kind} {a.run} {a.how}: {time.time() - t0:.0f} s", flush=True)


def interval(runs_ff, runs_fs):
    """(3 runs, 1001) twice -> gain, low, high: the middle run; people and runs drawn again."""
    pick = np.random.default_rng(344).integers(0, 3, (1000, 3))
    line = lambda x: [sorted(x[:, 0])[1]] + [sorted(x[r, d + 1] for r in pick[d])[1] for d in range(1000)]
    gap = np.array(line(runs_ff)) - np.array(line(runs_fs))
    return [float(gap[0]), float(np.percentile(gap[1:], 2.5)), float(np.percentile(gap[1:], 97.5))]


def called(v):
    if v[0] >= 0.02 and v[1] > 0:
        return "less bias"
    return "no gain worth having" if v[2] < 0.02 else "can't tell"


def compare_cmd(a):
    def fitted(kind, how):
        return np.array([np.load(Path(a.fits) / f"fit_{kind}_{r}_{how}.npz")["bias"].mean(1) for r in range(3)])

    def kept(kind, how):
        boxes, seen = [[], [], [], []], 0
        for i in range(18):
            with np.load(Path(a.parts) / f"bias_{kind}_{how}_{i}.npz") as d:
                at = d["ways"].astype(str).tolist().index("a tenth")
                for j, n in enumerate(d["names"].astype(str)):
                    boxes[FAMILY[n[-2:]]].append(d["bias"][:, at, :, j])
                    seen += 1
        assert seen == 253
        return sum(sum(b) / len(b) for b in boxes) / 4

    result, out, ok = json.loads(Path(a.result).read_text())["answers"], {}, True
    for scans, hows in HOWS.items():
        main = result[f"FF - FS; {scans}; bias; 253, families alike"]
        for what, get, room in (("from the parts", kept, 1e-9), ("fitted again", fitted, 1e-3)):
            v = interval(*(sum(get(k, h) for h in hows) / len(hows) for k in ("FF", "FS")))
            far = max(abs(p - q) for p, q in zip(v, main))
            ok &= bool(far <= room and called(v) == called(main))
            out[f"{scans}, {what}"] = {"gain": v, "word": called(v), "largest distance": far}
    out["agrees"] = ok
    Path(a.out).write_text(json.dumps(out))
    print("COMPARED", out, flush=True)
    return ok


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("out")
    for flag in ("--kind", "--run", "--how", *FLAGS):
        f.add_argument(flag, required=True)
    c = sub.add_parser("compare")
    c.add_argument("out")
    for flag in ("--fits", "--parts", "--result"):
        c.add_argument(flag, required=True)
    a = p.parse_args()
    if a.cmd == "fit":
        fit_cmd(a)
        return 0
    return 0 if compare_cmd(a) else 1


if __name__ == "__main__":
    raise SystemExit(main())
