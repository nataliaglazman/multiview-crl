"""Stage 479 (RULES.md): the made-up changes, read from the new people's codes, with stage 463's reader, folds, draws and study means.
  python change479.py read O --adni A --jobs J       -> O/changes/{name}.npz: brightness and position from one scan's own code (R2, 1 + 1,000 draws, mean of T1 and FLAIR); described: the volumes read from changed scans by the reader
                                                        fitted on scans as they are, and how well the study is told from one scan's code"""
import argparse
import time
import warnings
from pathlib import Path

import numpy as np

import netlist as N
import score425 as S
import score431 as M
import score463 as C

NAMES = [f"{k}{s}" for k in N.NAME for s in N.COPIES[k]]
TELL = [f"{k}{s}" for k in "nlpwca" for s in N.THREE]   # whose code is asked for the study


def codes(O, p, name):
    with np.load(O / f"changed/{name}.npz") as d:
        if not np.array_equal(d["rows"], p.rows) or not np.array_equal(d["study"], p.study) or str(d["who_file"]) != p.who_file:
            raise SystemExit(f"C0 FAILS: {name} is of other people than the volumes")
        x = {h: d[h] for h in ("clean", "curve", "moved")}
    if any(v.shape != (2, len(p.study), 512) or not np.isfinite(v).all() for v in x.values()):
        raise SystemExit(f"C0 FAILS: {name} is not finite or has another shape")
    return x


def change_read(p, x, target):
    """1 + 1,000 draws: R2 of what was done to each scan, from that scan's own code; several targets: their mean."""
    import score260

    y, pred = np.zeros(target.shape), np.zeros(target.shape)
    for fit, out, kern in C.kernels(p, np.stack([x, x]), (0,)):
        t = S.without(p.where, target, fit)
        t = t / t[fit].std(0)
        y[out], pred[out] = t[out], M.two_steps(kern, t[fit], score260.GRIDS["wide"]["ridge"])[0][:]
    return (1 - S.share(p, y, pred)).mean(1)


def from_changed(p, clean, changed):
    """R2 of the volumes read from changed scans, the reader fitted on the fitting people's scans as they are; study means and spreads from those too."""
    import read384 as Q
    import score260

    n, y, pred = len(p.study), np.zeros(p.y.shape), np.zeros(p.y.shape)
    for fit, out in p.folds:
        k = 0
        for v in (0, 1):
            a, b = clean[v].astype(np.float64), changed[v].astype(np.float64)
            for _ in range(2):   # as score463.product: study means, spreads, study means
                line = np.linalg.lstsq(p.where[fit], a[fit], rcond=None)[0]
                a, b = a - p.where @ line, b - p.where @ line
                sd = a[fit].std(0) + 1e-12
                a, b = a / sd, b / sd
            z = np.vstack([a, b])
            k = k + z @ z.T
        kern = M.ready(Q.kernel_of(k, 1024, fit, n + out, score260.GRIDS["wide"]), p, fit, 0.0)
        t = S.without(p.base, p.y, fit)
        t = t / t[fit].std(0)
        y[out], pred[out] = t[out], M.two_steps(kern, t[fit], score260.GRIDS["wide"]["ridge"])[0]
    return 1 - S.share(p, y, pred)


def told(x, y, folds):
    """Balanced accuracy of the study from one scan's code; the penalty chosen inside each fitting part (stage 418's reader of labels)."""
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.model_selection import StratifiedKFold

    warnings.simplefilter("ignore")
    pred = np.zeros(len(y), int)
    for fit, out in folds:
        z = (x - x[fit].mean(0)) / (x[fit].std(0) + 1e-12) / x.shape[1] ** .5
        m = LogisticRegressionCV(Cs=np.logspace(-2, 4, 7), cv=StratifiedKFold(3, shuffle=True, random_state=0), scoring="balanced_accuracy", max_iter=2000, class_weight="balanced").fit(z[fit], y[fit])
        pred[out] = m.predict(z[out])
    return float(np.mean([(pred[y == k] == k).mean() for k in np.unique(y)]))


def read(O, name):
    path = O / f"changes/{name}.npz"
    if path.exists():
        return
    t0, p, x = time.time(), S.People(O), codes(O, S.People(O), name)
    with np.load(O / "changed/truth.npz") as d:
        curve, moved = d["curve"], d["moved"]
    keep = {"brightness": np.mean([change_read(p, x["curve"][v], curve[v][:, None]) for v in (0, 1)], 0), "position": np.mean([change_read(p, x["moved"][v], moved[v]) for v in (0, 1)], 0)}
    keep |= {f"volumes, {h}": from_changed(p, x["clean"], x[h]) for h in ("clean", "curve", "moved")}
    S.put(path, **keep)
    print(f"READ {name}: {time.time() - t0:.0f} s", flush=True)


def tell(O, name):
    path = O / f"changes/study_{name}.npz"
    if path.exists():
        return
    p = S.People(O)
    x = codes(O, p, name)["clean"].astype(np.float64)
    S.put(path, study=np.array([told(x[v], p.study, p.folds) for v in (0, 1)]))
    print(f"STUDY {name}", flush=True)


def main():
    import change479 as me  # so that workers load these functions by name
    from joblib import Parallel, delayed

    q = argparse.ArgumentParser()
    q.add_argument("cmd", choices=("read",))
    q.add_argument("o", type=Path)
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--jobs", type=int, default=8)
    a = q.parse_args()
    (a.o / "changes").mkdir(exist_ok=True)
    Parallel(n_jobs=a.jobs)([delayed(me.read)(a.o, n) for n in NAMES] + [delayed(me.tell)(a.o, n) for n in TELL])
    print("CHANGES READ", flush=True)


if __name__ == "__main__":
    main()
