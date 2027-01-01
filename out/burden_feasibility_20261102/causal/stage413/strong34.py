"""Rules 13 and 14 of attempt 34: the stronger autoencoders, seed 6, at every kept step.   py26.sh strong34.py codes | read
Contrastive counts at step 20,000, the autoencoder at its best step for the spot (weaker scan), which favours it. A lead: .15 or more there, and the 95% interval above 0."""
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import score34 as Q

WIDTHS = (512, 128)
RUN = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_quiet398_rebuild413{}_nb1999_codebatch_predict0_c{}_60k_s6"


def runs():
    for w in WIDTHS:
        for r in ("3e4moved", "3e4still", "1e3moved", "1e3still"):
            n = RUN.format(r, w)
            if (Q.D / "runs" / n).exists() and n + " " in (Q.S / "seconds34.txt").read_text():
                yield w, r, Q.D / "runs" / n


def codes():
    import score398 as P

    for w, r, run in runs():
        steps = sorted(int(p.stem[6:]) for p in run.glob("model_*.pt"))
        P.course(run, Q.S / f"codes/r34_strong{w}_{r}_6_course.npz", steps), print("codes of", w, r, len(steps), "steps", flush=True)


def read():
    names, own = Q.W.truth()
    i, file, lines = names.index("spot"), Q.S / "cache34s.npz", []
    rest = [j for j in range(8) if j != i]
    cache = dict(np.load(file)) if file.exists() else {}
    base = dict(np.load(Q.S / "cache34.npz"))
    for w, r, run in runs():
        jobs = {}
        with np.load(Q.S / f"codes/r34_strong{w}_{r}_6_course.npz") as h:
            steps = sorted(int(k[5:]) for k in h.files if k.startswith("test_"))
            for q in steps:
                for v, t in enumerate(Q.SCANS):
                    jobs[f"{w}|{r}|{q}|{t}"] = h[f"test_{q}"][v], own if q == steps[-1] else own[:, [i]]
        todo = {k: v for k, v in jobs.items() if f"{k}|r2" not in cache}
        if not all(np.isfinite(x).all() for x, _ in todo.values()):
            raise SystemExit("A CHECK FAILS: not finite")
        with ProcessPoolExecutor(3) as pool:
            for k, (a, y, p) in zip(todo, pool.map(Q.told, todo.values())):
                j = i if len(a) == 8 else 0
                cache |= {f"{k}|r2": a, f"{k}|y": y[:, j], f"{k}|p": p[:, j]}
        np.savez(file, **cache)
        spot = {q: [float(cache[f"{w}|{r}|{q}|{t}|r2"][i if q == steps[-1] else 0]) for t in Q.SCANS] for q in steps}
        best = max(steps, key=lambda q: min(spot[q]))
        log = (Q.D / "logs" / f"{run.name}.log").read_text(errors="ignore")
        error = {int(a): float(b) for a, b in re.findall(r"^step\s+(\d+) held-out reconstruction loss ([\d.]+)", log, re.M)}
        con = lambda t, what: base[f"contrastive {w}|6|20000|{t}|{what}"]
        weak = min(con(t, "r2")[i] for t in Q.SCANS)
        cloud = lambda get: np.min([Q.drawn(get(t, "y"), get(t, "p")) for t in Q.SCANS], 0)
        d = cloud(con) - cloud(lambda t, what: cache[f"{w}|{r}|{best}|{t}|{what}"])
        low, high = np.percentile(d, (2.5, 97.5))
        gap = weak - min(spot[best])
        seven = lambda get: float(np.mean([get(t, "r2")[rest].mean() for t in Q.SCANS]))
        lines += [f"stronger autoencoder {w}, {r}, seed 6, spot by step: " + " ".join(f"{q // 1000}k {a:.2f}/{b:.2f}" for q, (a, b) in spot.items()),
                  "    rebuilding error on other people, unmoved input: " + " ".join(f"{q // 1000}k {e:.4f}" for q, e in error.items()),
                  "    last step: " + "; ".join(f"{t}: " + " ".join(f"{n} {x:.2f}" for n, x in zip(names, cache[f'{w}|{r}|{steps[-1]}|{t}|r2'])) for t in Q.SCANS),
                  f"    contrastive {w} {weak:.3f} at 20,000, stronger autoencoder {min(spot[best]):.3f} at its best step {best:,}: lead {gap:+.3f} [{low:+.3f}, {high:+.3f}]: {'LEADS' if gap >= .15 and low > 0 else 'NO LEAD SHOWN'}; "
                  f"seven other factors: contrastive {seven(con):.3f}, autoencoder at its last step {seven(lambda t, what: cache[f'{w}|{r}|{steps[-1]}|{t}|{what}']):.3f}"]
    (Q.S / "strong34.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nSTRONG DONE", flush=True)


if __name__ == "__main__":
    {"codes": codes, "read": read}[sys.argv[1]]()
