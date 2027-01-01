"""Stage 387: the bias left, the rule and the table, from run.npz and reads.npz of the six settings.

    python score387.py time            seconds per estimate, on made-up codes
    python score387.py score N         N workers -> out/result.json, out/result.txt
"""
import itertools
import json
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage303")]
import cost303 as C  # noqa: E402  (one thread a process, before numpy loads)
import numpy as np  # noqa: E402

RUNS = Path("/data/natalia/synthetic_banks/stage387")
FACTORS = ("hill", "sun", "house", "tree", "cloud", "boat", "disc", "stripes")
STUDIES, STEPS, KEEP = 100, (20000, 50000), .40


def study(m, k):
    """Treatment and outcome driven by m alone; true effect 1."""
    m, r = (m - m.mean()) / m.std(), np.random.default_rng([387, k])
    a = (r.random(len(m)) < .1 + .8 / (1 + np.exp(-m))).astype(int)
    return dict(a=a, y=m + a + r.standard_normal(len(m)))


def bias(what):
    """The mean error over the studies of one code (None: nothing adjusted)."""
    warnings.simplefilter("ignore")
    key, m, x, studies = what
    folds = C.folds_for(len(m))
    return key, float(np.mean([C.fit(study(m, k), x, folds, 0)[0] for k in range(studies)]))


def first_kept(kept, steps):
    """kept: steps x runs. The first saved step from which on a run keeps it; infinity for never."""
    return [next((s for i, s in enumerate(steps) if kept[i:, r].all()), np.inf) for r in range(kept.shape[1])]


def mann_whitney(a, b):
    """Exact two-sided p over all splits, ties included; and whether a comes earlier."""
    x = np.r_[a, b]
    rank = (x[:, None] > x).sum(1) + ((x[:, None] == x).sum(1) + 1) / 2
    middle, got = rank.sum() * len(a) / len(x), rank[:len(a)].sum()
    sums = np.array([sum(c) for c in itertools.combinations(rank, len(a))])
    return float((abs(sums - middle) >= abs(got - middle) - 1e-9).mean()), bool(got < middle)


def score(workers):
    import scenes387 as N
    out, lines, jobs = {}, [], []
    keys = [f"{a}_{f}" for f in ("disc", "stripes") for a in ("ALL-11", "FOUR-11", "FOUR-7")]
    for key in keys:
        arm, f = key.split("_")
        j, name = FACTORS.index(f), f"{f}05"
        got, reads = np.load(RUNS / key / "run.npz"), np.load(RUNS / key / "reads.npz")
        steps, r2 = reads["steps"].tolist(), reads["r2"]
        held = N.held_out(name, N.FACTORS if arm == "ALL-11" else N.FOUR[name])
        own = held["own"][:, j], held["own2"][:, j]
        low = r2[:, :, :, j].min(2)
        assert r2.shape[1] == 10 and len(steps) == 9
        out[key] = dict(first=first_kept(low >= KEEP, steps), kept={s: int((low[i] >= KEEP).sum()) for i, s in enumerate(steps)}, median={s: float(np.median(low[i])) for i, s in enumerate(steps)},
                        right={s: float(np.median(reads["right"][i])) for i, s in enumerate(steps)}, loss={s: float(np.median(reads["loss"][i])) for i, s in enumerate(steps)},
                        others={s: {g: [float(np.median(r2[steps.index(s), :, :, k].min(1))), int((r2[steps.index(s), :, :, k].min(1) >= KEEP).sum())] for k, g in enumerate(FACTORS)} for s in (0, *STEPS)})
        for l in range(2):
            jobs.append(((key, 0, l, -1), own[l], None, STUDIES))
            jobs += [((key, s, l, r), own[l], got["codes"][steps.index(s), r, l].astype(float), STUDIES) for s in STEPS for r in range(10)]
    with mp.get_context("spawn").Pool(workers) as p:
        b = dict(p.imap_unordered(bias, jobs))
    for key in keys:
        out[key]["bias"] = {"nothing": [b[key, 0, l, -1] for l in range(2)], **{s: [float(np.median([b[key, s, l, r] for r in range(10)])) for l in range(2)] for s in STEPS}}
        out[key]["bias_runs"] = {s: [[b[key, s, l, r] for r in range(10)] for l in range(2)] for s in STEPS}
    tests = {f"{f} {a}": mann_whitney(out[f"{a}_{f}"]["first"], out[f"ALL-11_{f}"]["first"]) for f in ("disc", "stripes") for a in ("FOUR-11", "FOUR-7")}
    good = {k: p < .01 and early for k, (p, early) in tests.items()}
    check1 = all(out[f"ALL-11_{f}"]["kept"][20000] <= 2 for f in ("disc", "stripes"))
    both = [f for f in ("disc", "stripes") if good[f"{f} FOUR-11"] and good[f"{f} FOUR-7"]]
    spare = [f for f in ("disc", "stripes") if good[f"{f} FOUR-11"] and not good[f"{f} FOUR-7"]]
    word = "the test says nothing (check 1)" if not check1 else "shown" if len(both) == 2 else ("spare room may be the reason: " + ", ".join(spare)) if spare else f"for one of two factors: {both[0]}" if both else "not shown"
    for key in keys:
        x = out[key]
        lines.append(f"{key:15s} kept at 20,000: {x['kept'][20000]:2d}/10, at 50,000: {x['kept'][50000]:2d}/10; median R2 {x['median'][20000]:.2f} / {x['median'][50000]:.2f}; right of 32 {x['right'][20000]:.3f} / {x['right'][50000]:.3f}; loss {x['loss'][20000]:.2f} / {x['loss'][50000]:.2f}; "
                     f"bias (two looks) nothing {x['bias']['nothing'][0]:.2f} {x['bias']['nothing'][1]:.2f}, 20,000 {x['bias'][20000][0]:.2f} {x['bias'][20000][1]:.2f}, 50,000 {x['bias'][50000][0]:.2f} {x['bias'][50000][1]:.2f}; first kept {x['first']}")
    lines += [f"{k} against ALL-11: p {p:.2g}, {'earlier' if e else 'not earlier'}" for k, (p, e) in tests.items()] + [f"check 1 {'passes' if check1 else 'FAILS'}", f"VERDICT: {word}"]
    print("\n".join(lines))
    (HERE / "out/result.json").write_text(json.dumps(dict(settings=out, tests=tests, verdict=word), indent=1))
    (HERE / "out/result.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "time":
        r = np.random.default_rng(0)
        m = r.uniform(-1.7, 1.7, 1000)
        t = time.time()
        for what, x in (("lacks", r.standard_normal((1000, 11))), ("holds", np.c_[m + .2 * r.standard_normal(1000), r.standard_normal((1000, 10))]), ("nothing", None)):
            print(what, bias((0, m, x, 5))[1], f"{(time.time() - t) / 5:.2f} s a study"); t = time.time()
        print("tests", mann_whitney([1] * 10, [np.inf] * 10), mann_whitney([1, 2, 3], [4, 5, 6]), mann_whitney([1] * 5, [1] * 5))
    else:
        score(int(sys.argv[2]))
