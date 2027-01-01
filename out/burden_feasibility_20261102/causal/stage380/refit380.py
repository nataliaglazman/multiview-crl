"""Stage 380, check 8: the main numbers again, by a second program. From the earlier stages it takes only the table of measures, the five folds and the resamples of people. Which measures a
list leaves out, the studies, the reader, the bias, the averages, the intervals and the words are written again here, with none of rest380, all371, ways323, bias304, score260 or panel_check.

  python refit380.py fit OUT.npz --chunk 0..34 --way A|B INPUT_FLAGS       # one measure in seven (35), fitted again: the list alone, the list with each of our three codes
  python refit380.py compare OUT.json --fits DIR --parts DIR --saved DIR --result RESULT.json     # exit 1 if it disagrees
"""
import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LISTED = json.loads((HERE.parent / "stage371/measures371.json").read_text())["measures"]
SUMS = "ST147SV ST148SV ST149SV ST152SV ST153SV ST154SV ST155SV ST28SA".split()
ONE = [m for m in LISTED if m["name"] not in SUMS]
CODES = [f"stage330/joined/F16_s{s}.npz" for s in (42, 1, 2)]
FAMILY = {"SV": 0, "SA": 1, "CV": 2, "TA": 3}  # by the ending of the measure's name
STUDIES, LIGHTER, SHARES = 100, 0.1, (0.0, 0.1, 0.3, 0.6, 0.9)
WIDTHS, ALPHAS, RIDGES = [2.0**k for k in range(-4, 3)], [10.0**k for k in range(-3, 3)], 10.0 ** np.linspace(-3, 5, 17)
FLAGS = ("--adni", "--bank2", "--anchors", "--freesurfer", "--manifest", "--demographics", "--apoe", "--plasma", "--mmse", "--tables146", "--tables173", "--ashs")


def place(m):
    """(region number, the place's name without its side and kind; the five parts of the corpus callosum are one place)"""
    what = m["what"].removeprefix("Left").removeprefix("Right")
    what = what.rsplit(" ", 1)[0] if m["name"][-2:] != "SV" else what
    return m["name"][:-2], "callosum" if "Callosum" in what else what


def others(name, way):
    """The measures on this one's list."""
    number, where = place(next(m for m in ONE if m["name"] == name))
    return [m["name"] for m in ONE if (place(m)[1] != where if way == "B" else place(m)[0] != number)]


def code_of(path):
    """(all people, 1,024 numbers): both scans' codes side by side, in the order train, val, test; and the IDs."""
    with np.load(path) as d:
        x, ids = [d[f"code_{s}"] for s in ("train", "val", "test")], [d[f"ids_{s}"].astype(str) for s in ("train", "val", "test")]
    axis = [i for i, k in enumerate(x[0].shape) if k == 2]
    assert len(axis) == 1 and x[0].ndim == 3
    x = np.concatenate([np.moveaxis(v, axis[0], 0) for v in x], axis=1).astype(np.float64)
    return np.concatenate([x[0], x[1]], axis=1), ids


def left_out(target, basis, eig, penalties, share):
    """Squared leave-one-out error, (penalties, columns), of kernel ridge with this eigenbasis."""
    turned, sq, out = basis.T @ target, basis * basis, []
    for a in penalties:
        keep = a / (eig + a)
        rest = basis @ (keep[:, None] * turned)
        out.append((((rest + (target - basis @ turned)) / (sq @ keep + (1 - sq.sum(1)) - share)[:, None]) ** 2).sum(0))
    return np.array(out)


def like(fit, new):
    mu, sd = fit.mean(0), fit.std(0) + 1e-12
    fit, new = (fit - mu) / sd, (new - mu) / sd
    return fit @ fit.T, new @ fit.T, (new**2).sum(1)


def predictions(blocks, treat, outcome):
    """blocks: (list, code) as (fitting people, new people), or the list alone. The gentler adjustment: both read with the share and settings chosen for the outcome, penalties a tenth."""
    size, parts = blocks[0][0].shape[1], [like(*b) for b in blocks]
    n, y, t = len(outcome), outcome - outcome.mean(0), treat - treat.mean(0)
    grams = []
    for s in SHARES if len(blocks) == 2 else (0.0,):
        mix = [1 - s, s * size / blocks[1][0].shape[1]] if len(blocks) == 2 else [1.0]
        grams.append([sum(w * p[i] for w, p in zip(mix, parts)) for i in range(3)])
    eigen = [np.linalg.eigh(g[0]) for g in grams]
    errs = np.array([left_out(y, u, np.clip(e, 0, None), RIDGES, 1 / n) for e, u in eigen])  # shares, penalties, studies
    share = errs.min(1).argmin(0)
    out = np.empty((2, len(parts[0][2]), y.shape[1]))
    for i in np.unique(share):
        c, (gram, cross, sq), (eig, basis) = np.flatnonzero(share == i), grams[i], eigen[i]
        eig, ridge = np.clip(eig, 0, None), RIDGES[errs[i][:, c].argmin(0)]
        rest = y[:, c] - gram @ (basis @ ((basis.T @ y[:, c]) / (eig[:, None] + ridge)))
        far, away = np.diag(gram)[:, None] + np.diag(gram)[None] - 2 * gram, sq[:, None] + np.diag(gram)[None] - 2 * cross
        kernels = []
        for w in WIDTHS:
            lam, vec = np.linalg.eigh(np.exp(-w / size * np.maximum(far, 0)))
            kernels.append((np.clip(lam, 0, None), vec, np.exp(-w / size * np.maximum(away, 0))))
        best = np.concatenate([left_out(rest, v, lam, ALPHAS, 0.0) for lam, v, _ in kernels]).argmin(0)
        for k, (v, mean) in enumerate(((t[:, c], treat[:, c].mean(0)), (y[:, c], outcome[:, c].mean(0)))):
            coef = basis @ ((basis.T @ v) / (eig[:, None] + LIGHTER * ridge))
            guess, rest = mean + cross @ coef, v - gram @ coef
            for s in np.unique(best):
                j, (lam, vec, new) = np.flatnonzero(best == s), kernels[s // len(ALPHAS)]
                guess[:, j] += new @ (vec @ ((vec.T @ rest[:, j]) / (lam + LIGHTER * ALPHAS[s % len(ALPHAS)])[:, None]))
            out[k][:, c] = guess
    return out


def fit_cmd(a):
    import adni_anchors
    import both304
    import code_to_code

    t0 = time.time()
    codes = [code_of(Path(a.adni) / f) for f in CODES]
    ids = codes[0][1]
    names, rows, y, _, seed = both304.table("whole", [ids[0], np.concatenate(ids[1:])], a)
    names, new = list(names), rows >= len(ids[0])
    name = sorted(m["name"] for m in ONE)[7 * int(a.chunk) + 3]
    pick = others(name, a.way)
    listed = y[:, [names.index(x) for x in pick]]
    m = y[:, names.index(name)]
    m = (m - m.mean()) / m.std()
    r = np.random.default_rng([304, zlib.crc32(name.encode())])
    treat = 1.0 * (r.random((len(m), STUDIES)) < 0.1 + 0.8 / (1 + np.exp(-m))[:, None])
    outcome = m[:, None] + treat + r.standard_normal((len(m), STUDIES))
    draws = [np.ones(int(new.sum()))] + [np.bincount(d, minlength=int(new.sum())).astype(float) for d in adni_anchors.boot_indices(int(new.sum()), seed=seed)]
    out = []
    for code in [None] + [c[rows] for c, _ in codes]:
        left = np.empty((2, len(m), STUDIES))
        for h in code_to_code.fold_list(len(m)):
            fit = np.ones(len(m), bool)
            fit[h] = False
            p = predictions([(x[fit], x[h]) for x in ((listed,) if code is None else (listed, code))], treat[fit], outcome[fit])
            left[0][h], left[1][h] = treat[h] - p[0], outcome[h] - p[1]
        top, bottom = (left[0] * left[1])[new], (left[0] ** 2)[new]
        out.append([float(((w @ top) / (w @ bottom) - 1).mean()) for w in draws])
    np.savez(a.out, name=name, listed=pick, bias=np.array(out))
    print(f"FIT {a.chunk} {a.way}: {time.time() - t0:.0f} s", flush=True)


PICK = np.random.default_rng(344).integers(0, 3, (1000, 3))


def line(x):
    """(runs, 1001): the middle run; with three runs, the runs are drawn again beside the people."""
    if len(x) == 1:
        return np.array(x[0])
    return np.array([sorted(x[:, 0])[1]] + [sorted(x[r, d + 1] for r in PICK[d])[1] for d in range(1000)])


def called(v, limit=0.02):
    better = "first named better" if v[0] > 0 else "first named worse"
    apart = v[1] > 0 or v[2] < 0
    if apart and abs(v[0]) >= limit:
        return "REAL DIFFERENCE, " + better
    if v[1] > -limit and v[2] < limit:
        return "NO DIFFERENCE THAT COUNTS"
    return "CLEAR BUT SMALL, " + better if apart else "CANNOT TELL"


def compare_cmd(a):
    parts, out, ok = Path(a.parts), {}, True

    def each(files):
        got = {}
        for f in files:
            with np.load(f) as d:
                at = d["ways"].astype(str).tolist().index("a tenth")
                got |= {n: d["bias"][:, at, :, j] for j, n in enumerate(d["names"].astype(str))}
        return got

    def mean(got, names):
        boxes = [[got[n] for n in names if FAMILY[n[-2:]] == f] for f in range(4)]
        return line(sum(sum(b) / len(b) for b in boxes) / 4)

    def interval(first, second):
        v = second - first
        return [float(v[0]), float(np.percentile(v[1:], 2.5)), float(np.percentile(v[1:], 97.5))]

    saved = lambda kind, how: each(Path(a.saved) / f"bias_{kind}_{how}_{i}.npz" for i in range(18))
    mine = {f"{k} {w}": each(parts / f"{k}_{w}_{i}.npz" for i in range(35)) for k in ("list", "code") for w in "AB"}
    code, single, every = saved("F16", "side"), [m["name"] for m in ONE], [m["name"] for m in LISTED]
    assert all(set(v) == set(single) for v in mine.values()) and set(code) == set(every)
    again = {}
    for w in "AB":
        again[f"list {w} against our code; bias; families alike"] = interval(mean(mine[f"list {w}"], single), mean(code, single))
        again[f"list {w} + our code against list {w}; bias; families alike"] = interval(mean(mine[f"code {w}"], single), mean(mine[f"list {w}"], single))
    result = json.loads(Path(a.result).read_text())
    for scans, hows in (("one scan", ("T1", "FLAIR")), ("both scans", ("side",))):
        se, pattern = ([get(h) for h in hows] for get in (lambda h: saved("Se", h), lambda h: each(parts / f"alone_{h}_{i}.npz" for i in range(18))))
        se, pattern = ({n: sum(x[n] for x in v) / len(v) for n in every} for v in (se, pattern))
        again[scans] = interval(mean(se, every), mean(pattern, every))
    for k, v in again.items():
        main = result["patterns"][f"{k}; bias; 253, families alike"]["gap"] if k.endswith(" scan") or k.endswith("scans") else result["answers"][k]
        far = max(abs(p - q) for p, q in zip(v, main))
        ok &= bool(far <= 1e-9)
        out[k] = {"gap": v, "word": called(v), "largest distance": far}
    agree = result["words"] == {k: v["word"] for k, v in out.items()}
    out["words"] = "the same" if agree else "DIFFERENT"
    lists = json.loads((HERE / "lists380.json").read_text())["measures"]
    same = len(lists) == len(ONE) and all(set(others(m["name"], w)) == {x["name"] for x in lists} - set(m[f"out {w}"]) for m in lists for w in "AB")
    out["who is on each list"] = "the same" if same else "DIFFERENT"
    far = 0.0
    for w in "AB":
        for i in range(35):
            with np.load(Path(a.fits) / f"fit_{i}_{w}.npz") as d:
                name = str(d["name"])
                assert d["listed"].astype(str).tolist() == others(name, w)
                kept = np.concatenate([mine[f"list {w}"][name], mine[f"code {w}"][name]])
                far = max(far, float(np.abs(d["bias"][:, 0] - kept[:, 0]).max()))
    out["fitted again, 35 measures, both ways"] = {"largest distance of one measure": far}
    ok = bool(ok and agree and same and far <= 0.0005)
    out["agrees"] = ok
    Path(a.out).write_text(json.dumps(out))
    print("COMPARED", out, flush=True)
    return ok


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("out")
    for flag in ("--chunk", "--way", *FLAGS):
        f.add_argument(flag, required=True)
    c = sub.add_parser("compare")
    c.add_argument("out")
    for flag in ("--fits", "--parts", "--saved", "--result"):
        c.add_argument(flag, required=True)
    a = p.parse_args()
    if a.cmd == "fit":
        fit_cmd(a)
        return 0
    return 0 if compare_cmd(a) else 1


if __name__ == "__main__":
    raise SystemExit(main())
