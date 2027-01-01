"""Attempts 33 and 34 (RULES_attempt33.md, RULES_attempt34.md).   py26.sh score34.py codes | read"""
import inspect
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
C, D = S.parent, S.parents[1]
sys.path.insert(0, str(C / "stage267"))
if sys.argv[1] == "codes":
    import warm

    assert Path(warm.__file__).parent.name == "stage267"
sys.path[:0] = [str(C / f"stage{k}") for k in (277, 413, 398, 302, 296, 414, 326)]
import wide413 as W  # noqa: E402

SCANS, STEPS, SEEDS, DRAWS = ("T1", "FLAIR"), range(2000, 20001, 2000), (6, 7, 8), 2000
HEAD = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a{}_{}_nb{}_codebatch_predict0_c{}_20k_s{}"
KINDS = {"contrastive 512": ("_quiet398", "alike413", 31, 512), "contrastive 128": ("_quiet398", "alike413", 31, 128), "autoencoder 512, turned up, look-alikes": ("_quiet398", "rebuild413", 31, 512),
         "autoencoder 512, turned up, random": ("_quiet398", "rebuild413", 1999, 512), "autoencoder 512, as drawn, look-alikes": ("", "rebuild413", 31, 512),
         "autoencoder 128, turned up, look-alikes": ("_quiet398", "rebuild413", 31, 128), "autoencoder 128, turned up, random": ("_quiet398", "rebuild413", 1999, 128)}
name = lambda k, s: HEAD.format(*KINDS[k], s)
log = lambda k, s: D / "logs" / f"{name(k, s)}.log"
kept = lambda k, s: S / f"codes/alikeA_512_{s}_course.npz" if k == "contrastive 512" else S / f"codes/r34_{k.replace(', ', '_').replace(' ', '')}_{s}_course.npz"
ALL = [(k, s) for k in KINDS for s in SEEDS]


def codes():
    import score398 as P

    for k, s in ALL:
        if not kept(k, s).exists() and log(k, s).exists() and log(k, s).read_text().strip().endswith("DONE"):
            P.course(D / "runs" / name(k, s), kept(k, s)), print("codes of", k, s, flush=True)


def told(job):
    """(numbers, own parts) -> R2 by the usual reader, and its held-out predictions."""
    import read326
    from threadpoolctl import threadpool_limits

    os_free()
    x, own = job
    text = inspect.getsource(read326.read)
    last = "return 1 - ((y - predicted) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)"
    assert text.count(last) == 1
    space = dict(vars(read326))
    exec(text.replace(last, "return y, predicted"), space)
    with threadpool_limits(limits=1):
        x = W.guarded(x)
        y, p = space["read"](x, own, [x.shape[1]])
    return 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0), y, p


def os_free():
    import os

    os.sched_setaffinity(0, range(os.cpu_count()))


def drawn(y, p):
    """The spot's R2 in 2,000 resamples of the people, the same people for every network."""
    n = np.random.default_rng(3400).multinomial(len(y), np.full(len(y), 1 / len(y)), DRAWS).astype(float)
    return 1 - n @ (y - p) ** 2 / (n @ y**2 - (n @ y) ** 2 / len(y))


def read():
    names, own = W.truth()
    i, old = names.index("spot"), json.loads((S / "cache30.json").read_text())
    have, jobs = [q for q in ALL if kept(*q).exists()], {}
    file = S / "cache34.npz"
    cache = dict(np.load(file)) if file.exists() else {}
    for k, s in have:
        with np.load(kept(k, s)) as h:
            for q in STEPS:
                for v, t in enumerate(SCANS):
                    x = h[f"test_{q}"][v]
                    if not np.isfinite(x).all():
                        raise SystemExit("A CHECK FAILS: not finite")
                    jobs[f"{k}|{s}|{q}|{t}"] = x, own if q == 20000 else own[:, [i]]
    with np.load(C / "stage398/loud.npz") as z:   # the scans as drawn, 512 and 128 loudest patterns; turned up they are the same patterns at other sizes, and the reader standardises
        jobs |= {f"{n} loudest patterns|0|20000|{t}": (z[t][:, :n].astype(float), own) for n in (512, 128) for t in SCANS}
    todo = {k: v for k, v in jobs.items() if f"{k}|r2" not in cache}
    with ProcessPoolExecutor(5) as pool:
        for k, (r, y, p) in zip(todo, pool.map(told, todo.values())):
            j = i if len(r) == 8 else 0
            cache |= {f"{k}|r2": r, f"{k}|y": y[:, j], f"{k}|p": p[:, j]}
    np.savez(file, **cache)
    far = max((abs(float(cache[f"contrastive 512|{s}|20000|{t}|r2"][j]) - old[f"A {s} 20000 {t}"][j]) for s in SEEDS for t in SCANS for j in range(8)), default=0)
    if not far <= 1e-6:
        raise SystemExit(f"A CHECK FAILS: attempt 30's readings come back within {far}")
    spot = lambda k, s, q=20000: np.array([cache[f"{k}|{s}|{q}|{t}|r2"][i if q == 20000 else 0] for t in SCANS])
    weak = lambda k, s, q=20000: float(spot(k, s, q).min())
    cloud = lambda k, s, q=20000: np.min([drawn(cache[f"{k}|{s}|{q}|{t}|y"], cache[f"{k}|{s}|{q}|{t}|p"]) for t in SCANS], 0)
    lines, js = [f"attempt 30's readings again, largest gap {far:.1e}", "own parts at step 20,000 (R2 in 1,000 new people), T1 then FLAIR"], {}
    for k, s in [*have, *((f"{n} loudest patterns", 0) for n in (512, 128))]:
        r = [cache[f"{k}|{s}|20000|{t}|r2"] for t in SCANS]
        js[f"{k} {s}"] = {t: x.tolist() for t, x in zip(SCANS, r)}
        lines += [f"{k}{f', seed {s}' if s else ''}: {t}: " + " ".join(f"{n} {x:.2f}" for n, x in zip(names, q)) for t, q in zip(SCANS, r)]
    best = {}
    for k, s in have:
        path = [spot(k, s, q) for q in STEPS]
        best[k, s] = max(STEPS, key=lambda q: weak(k, s, q))
        js[f"{k} {s}"] |= {"by step": [x.tolist() for x in path], "best step": best[k, s]}
        lines.append(f"{k}, seed {s}, spot by step: " + " ".join(f"{q // 1000}k {x[0]:.2f}/{x[1]:.2f}" for q, x in zip(STEPS, path)) + f"; best weaker scan {weak(k, s, best[k, s]):.3f} at {best[k, s]:,}")
        if k.startswith("auto"):
            error = {int(a): float(b) for a, b in re.findall(r"^step\s+(\d+) held-out reconstruction loss ([\d.]+)", log(k, s).read_text(), re.M)}
            rise = weak(k, s) - weak(k, s, 16000)
            js[f"{k} {s}"] |= {"rebuilding error": error, "rise 16,000 to 20,000": rise}
            lines.append(f"    rebuilding error on people outside training: " + " ".join(f"{q // 1000}k {e:.4f}" for q, e in error.items()) + f"; weaker scan from 16,000 to 20,000: {rise:+.3f}{': UNDERTRAINED? a lead only as after equally long training' if rise >= .03 else ''}")
    kinds = [k for k in KINDS if k.startswith("autoencoder 512") and (k, 6) in have]
    if kinds:
        first = max(kinds, key=lambda k: weak(k, 6))
        lines.append(f"kinds of autoencoder with 512 numbers, seed 6, weaker scan: " + "; ".join(f"{k[17:]} {weak(k, 6):.3f}" for k in kinds) + f"; best so far of {len(kinds)} of 3: {first[17:]}")
        a, b = (weak(f"autoencoder 512, turned up, {q}", 6) if (f"autoencoder 512, turned up, {q}", 6) in have else None for q in ("random", "look-alikes"))
        if None not in (a, b):
            lines.append(f"batches for the autoencoder with 128 numbers (rule 9): {'random' if a - b >= .05 else 'look-alikes'} ({a:.3f} random, {b:.3f} look-alikes)")
    else:
        first = None
    rest = [j for j in range(8) if j != i]
    other = lambda k, s: float(np.mean([cache[f"{k}|{s}|20000|{t}|r2"][rest].mean() for t in SCANS]))
    for q, con, autos in (("Q512", "contrastive 512", [first] if first else []), ("Q128", "contrastive 128", [k for k in KINDS if k.startswith("autoencoder 128")])):
        for k in autos:
            seeds = [s for s in SEEDS if (con, s) in have and (k, s) in have]
            good = []
            for s in seeds:
                gap, d = weak(con, s) - weak(k, s), cloud(con, s) - cloud(k, s)
                low, high = np.percentile(d, (2.5, 97.5))
                late = weak(con, s) - weak(k, s, best[k, s])
                good.append(gap >= .15 and low > 0 and late > 0)
                cost = other(k, s) - other(con, s)
                js[f"{q} {k} {s}"] = {"lead": gap, "interval": [low, high], "lead over its best step": late, "seven other factors, autoencoder minus contrastive": cost}
                lines.append(f"{q}, seed {s}: contrastive {weak(con, s):.3f}, {k} {weak(k, s):.3f}: lead {gap:+.3f} [{low:+.3f}, {high:+.3f}], over the autoencoder's best step {late:+.3f}; seven other factors: contrastive {other(con, s):.3f}, autoencoder {other(k, s):.3f}"
                             + ("; CONTRASTIVE PAYS more than .05 there" if cost > .05 else "") + (f"; GATE (seed 6, .15): {'GOES ON' if gap >= .15 else 'STOPS: no lead'}" if s == 6 else ""))
            if len(seeds) == 3:
                lines.append(f"{q}: {'CONTRASTIVE LEADS' if all(good) else 'NO LEAD SHOWN'} ({sum(good)} of 3)")
    (S / "score34.json").write_text(json.dumps(js, indent=1))
    (S / "read34.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nREAD DONE", flush=True)


if __name__ == "__main__":
    {"codes": codes, "read": read}[sys.argv[1]]()
