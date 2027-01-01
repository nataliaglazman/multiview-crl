"""Stage 300, seed stability (plan: NOTES.md, 22 Dec, written before running; described, no rule, no training).
Do two seeds learn the same code? Stage 184's agreement a(j | i), its functions unchanged: seed i's code predicts seed j's in
the same view on subjects the readout was not fitted on (K' and its ridge stage; five folds over the 1,000 test subjects), every
whitened direction of the target counted once. Each target is first turned to its principal components, all of them kept, by
stage 184's reduce(): on raw units that nearly repeat each other the measure reads too low (NOTES.md, the change before results).
    python seeds300.py OUT.json OUT.txt [--workers N]
    python seeds300.py --test
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0, str(D / "causal" / "stage184"))
import seed_stability as S184  # noqa: E402

SEEDS = (166, 167, 168, 169, 170)
PARCELS = tuple(f"g{p:02d}" for p in range(16))
TOP = 20
CODES = {}


def load():
    partners = json.loads((D / "causal/stage286/run/reads_1532.json").read_text())
    paths = {}
    for s in SEEDS:
        paths[("ER", s)] = HERE / "codes" / f"er_s{s}.npz"
        paths[("untrained", s)] = HERE / "codes" / f"fer_s{s}.npz"

    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get("path"), str):
                yield o["path"]
            for v in o.values():
                yield from walk(v)

    for p in walk(partners):
        name, s = Path(p).name, int(Path(p).stem.rsplit("_s", 1)[1]) if Path(p).stem.rsplit("_s", 1)[-1].isdigit() else None
        if name.startswith("r275_s"):
            paths[("R", s)] = Path(p)
        elif "_c128_20k_s" in name and s is not None:
            paths[("G128", s)] = Path(p)
        elif "_predict0_c10_20k_s" in name and s in range(66, 76):
            paths[("E10", s)] = Path(p)
    rows = None
    for key, p in paths.items():
        p = p if p.is_absolute() else next(q for q in (D.parents[1] / p, D / p) if q.exists())
        z = np.load(p, allow_pickle=True)
        CODES[key] = (z["code_test"] if "code_test" in z.files else np.stack([z["emb_view1"], z["emb_view2"]])).astype(np.float64)
        if "zc_test" in z.files:
            rows = z["zc_test"] if rows is None else rows
            if not np.array_equal(rows, z["zc_test"]):
                raise SystemExit(f"{p}: other test subjects")
        elif "z_content" in z.files and rows is not None:
            col = [0, 1, 2, 5, 6, 7, 8]
            if not np.allclose(rows[:, col], z["z_content"], atol=1e-5):
                raise SystemExit(f"{p}: other test subjects")
    return paths


def turned(code, k=None):
    """The code's principal components (all, or the first k), by stage 184's reduce()."""
    return S184.reduce(code[None], np.arange(len(code)), k or code.shape[1])[0]


def task(job):
    kind, arm, seed, view, parcel = job
    cut = slice(None) if parcel is None else slice(8 * parcel, 8 * parcel + 8)
    others = [s for (a, s) in CODES if a == arm and s != seed]
    x = CODES[(arm, seed)][view][:, cut]
    targets = [(("seed", s), turned(CODES[(arm, s)][view][:, cut])) for s in others]
    targets += [(("view", seed), turned(CODES[(arm, seed)][1 - view][:, cut]))]
    if parcel is None and x.shape[1] > TOP:
        targets += [(("top", s), turned(CODES[(arm, s)][view], TOP)) for s in others]
    fits = S184.cross_fit(x, [t for _, t in targets], S184.fold_list(len(x)))
    return [(kind, arm, parcel, view, seed, what, other, {ro: S184.scores(y, p[ro])["a"] for ro in S184.READOUTS})
            for ((what, other), _), (y, p) in zip(targets, fits)]


def collect(rows):
    """{(kind, arm, parcel, what): {(i, j): {readout: a, views averaged}}}"""
    out = {}
    for kind, arm, parcel, view, i, what, j, a in rows:
        cell = out.setdefault((kind, arm, parcel, what), {}).setdefault((i, j), {ro: [] for ro in a})
        for ro in a:
            cell[ro].append(a[ro])
    return {k: {ij: {ro: float(np.mean(v)) for ro, v in c.items()} for ij, c in cells.items()} for k, cells in out.items()}


def med(cells, ro="kernel"):
    v = [c[ro] for c in cells.values()]
    return float(np.median(v)), float(np.min(v)), float(np.max(v))


def report(got):
    lines = ["stage 300, seed stability: stage 184's a, median over 20 ordered pairs (lowest-highest), views averaged; no rule",
             f"  {'parcel':8s}{'E':>20s}{'C':>20s}{'E untrained':>20s}{'E, other view':>15s}{'C, other view':>15s}{'E ridge':>9s}{'C ridge':>9s}"]
    for p, name in enumerate(PARCELS):
        cells = [got[("block", a, p, "seed")] for a in ("ER", "R", "untrained")]
        lines.append(f"  {name:8s}" + "".join("{:8.3f} ({:.2f}-{:.2f})".format(*med(c)).rjust(20) for c in cells)
                     + "".join(f"{med(got[('block', a, p, 'view')])[0]:15.3f}" for a in ("ER", "R"))
                     + "".join(f"{med(got[('block', a, p, 'seed')], 'linear')[0]:9.3f}" for a in ("ER", "R")))
    for a in ("ER", "R", "untrained"):
        v = [med(got[("block", a, p, "seed")])[0] for p in range(16)]
        lines.append(f"  the 16 blocks, {a}: median {np.median(v):.3f}, lowest {min(v):.3f} ({PARCELS[int(np.argmin(v))]}), "
                     f"highest {max(v):.3f} ({PARCELS[int(np.argmax(v))]})")
    lines.append("  whole codes (one kernel):")
    for a in ("ER", "R", "G128", "E10"):
        for what, tag in (("seed", "all directions"), ("top", f"top {TOP}"), ("view", "same seed, other view")):
            if ("whole", a, None, what) in got:
                m, lo, hi = med(got[("whole", a, None, what)])
                lines.append(f"    {a:6s}{tag:24s} {m:.3f} ({lo:.3f}-{hi:.3f}); ridge {med(got[('whole', a, None, what)], 'linear')[0]:.3f}")
    return lines


def test():
    rng = np.random.default_rng(0)
    n, k = 1000, 8
    shared = rng.normal(size=(n, k))
    CODES.clear()
    CODES[("t", 0)] = np.stack([shared @ rng.normal(size=(k, k)) for _ in range(2)])
    CODES[("t", 1)] = np.stack([shared @ rng.normal(size=(k, k)) for _ in range(2)])
    own = rng.normal(size=(n, k))
    half = np.hstack([shared[:, :4], own[:, :4]])
    CODES[("t", 2)] = np.stack([half @ rng.normal(size=(k, k)) for _ in range(2)])
    CODES[("t", 3)] = rng.normal(size=(2, n, k))
    got = {(i, j): a["kernel"] for _, _, _, _, i, what, j, a in task(("block", "t", 0, 0, 0)) if what == "seed"}
    print("remixed copy %.3f (want 1), half its own %.3f (want .5), noise %.3f (want 0)" % (got[(0, 1)], got[(0, 2)], got[(0, 3)]))
    assert got[(0, 1)] > .99 and abs(got[(0, 2)] - .5) < .03 and abs(got[(0, 3)]) < .03


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="*", type=Path)
    ap.add_argument("--workers", type=int, default=13)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test:
        return test()
    paths = load()
    count = {arm: sum(1 for x, _ in paths if x == arm) for arm in ("ER", "R", "untrained", "G128", "E10")}
    if count != {"ER": 5, "R": 5, "untrained": 5, "G128": 5, "E10": 10}:
        raise SystemExit(f"codes found: {count}")
    jobs = [("whole", arm, s, v, None) for arm, s in CODES if arm != "untrained" for v in range(2)]
    jobs += [("block", arm, s, v, p) for arm in ("ER", "R", "untrained") for s in SEEDS for v in range(2) for p in range(16)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for part in ex.map(task, jobs) for r in part]
    got = collect(rows)
    lines = report(got)
    print("\n".join(lines))
    a.out[1].write_text("\n".join(lines) + "\n")
    a.out[0].write_text(json.dumps({"/".join(str(x) for x in k): {f"{i}->{j}": c for (i, j), c in v.items()} for k, v in got.items()}))


if __name__ == "__main__":
    main()
