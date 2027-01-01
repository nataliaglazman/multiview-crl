"""Seed 7 of the stronger autoencoder and rule 19's network that draws the other scan (128 numbers): the spot at every good step.   py26.sh strong34x.py codes|read s7|other"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import score34 as Q

KIND = sys.argv[2]
WORD, PATH, RUN = {"s7": ("stronger autoencoder 128, seed 7", "path34r_128_s7.txt", "quiet398_rebuild4131e3still_nb1999_codebatch_predict0_c128_60k_s7"),
                   "other": ("autoencoder that draws the other scan 128, seed 6", "path34o_128_s6.txt", "quiet398_rebuildother4131e3still_nb1999_codebatch_predict0_c128_40k_s6")}[KIND]
FIRST = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_" + RUN


def path():
    """[(step, error, run, the run's own step)], good steps only"""
    out, start, last = [], 0, "first"
    for k in (Q.S / PATH).read_text().splitlines():
        s, e, p = k.split()
        if p != last:
            start, last = out[-1][0], p
        out.append((int(s), float(e), FIRST if p == "first" else p, int(s) - start))
    return out


file = lambda p: Q.S / f"codes/r34x_{KIND}_{'first' if p == FIRST else p.split('413')[1].split('_')[0]}_course.npz"


def codes():
    import score398 as P

    for p in dict.fromkeys(k[2] for k in path()):
        P.course(Q.D / "runs" / p, file(p), [k[3] for k in path() if k[2] == p]), print("codes of", p[-60:], flush=True)


def read():
    names, own = Q.W.truth()
    i, steps, base = names.index("spot"), path(), dict(np.load(Q.S / "cache34.npz"))
    rest, jobs = [j for j in range(8) if j != i], {}
    for s, _, p, own_step in steps:
        with np.load(file(p)) as h:
            for v, t in enumerate(Q.SCANS):
                jobs[f"{s}|{t}"] = h[f"test_{own_step}"][v], own
    if not all(np.isfinite(x).all() for x, _ in jobs.values()):
        raise SystemExit("A CHECK FAILS: not finite")
    cache = {}
    with ProcessPoolExecutor(4) as pool:
        for k, (a, y, p) in zip(jobs, pool.map(Q.told, jobs.values())):
            cache |= {f"{k}|r2": a, f"{k}|y": y[:, i], f"{k}|p": p[:, i]}
    np.savez(Q.S / f"cache34x_{KIND}.npz", **cache)
    spot = {s: [float(cache[f"{s}|{t}|r2"][i]) for t in Q.SCANS] for s, *_ in steps}
    best = max(spot, key=lambda q: min(spot[q]))
    seven = lambda get: float(np.mean([get(t, "r2")[rest].mean() for t in Q.SCANS]))
    lines = [f"{WORD}, spot by good step (T1/FLAIR; error on others): " + "; ".join(f"{s // 1000}k {spot[s][0]:.2f}/{spot[s][1]:.2f} {e:.4f}" for s, e, *_ in steps),
             f"    best step {best:,}: " + "; ".join(f"{t}: " + " ".join(f"{n} {x:.2f}" for n, x in zip(names, cache[f'{best}|{t}|r2'])) for t in Q.SCANS)]
    auto, leads = (lambda t, what: cache[f"{best}|{t}|{what}"]), []
    for c in Q.SEEDS:
        con = lambda t, what: base[f"contrastive 128|{c}|20000|{t}|{what}"]
        cloud = lambda get: np.min([Q.drawn(get(t, "y"), get(t, "p")) for t in Q.SCANS], 0)
        gap = min(con(t, "r2")[i] for t in Q.SCANS) - min(spot[best])
        low, high = np.percentile(cloud(con) - cloud(auto), (2.5, 97.5))
        each = "; ".join("{} {:+.3f} [{:+.3f}, {:+.3f}]".format(t, con(t, "r2")[i] - auto(t, "r2")[i], *np.percentile(Q.drawn(con(t, "y"), con(t, "p")) - Q.drawn(auto(t, "y"), auto(t, "p")), (2.5, 97.5))) for t in Q.SCANS)
        leads.append(gap >= .15 and low > 0)
        lines.append(f"    contrastive 128 seed {c} against its best step {best:,}: weaker scan {gap:+.3f} [{low:+.3f}, {high:+.3f}] {'LEADS' if leads[-1] else 'NO LEAD SHOWN'}; {each}; seven others {seven(con):.3f} against {seven(auto):.3f}")
    if KIND == "other":
        lines.append("RULE 19: " + ("only contrastive keeps the spot in both scans, also against an autoencoder that must draw the other scan" if all(leads) else "a network that must draw the other scan keeps it as well: the pairing does it, not the match" if min(spot[best]) >= .40 else "the numbers, no sentence"))
    (Q.S / f"strong34x_{KIND}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nSTRONG DONE", flush=True)


if __name__ == "__main__":
    {"codes": codes, "read": read}[sys.argv[1]]()
